#include "internals/sift1m_io.h"

#include "internals/binary_encoding.hpp"
#include "internals/platform/platform.h"
#include "internals/vector_store.h"
#include "vdb/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace vdb::internals {

namespace {

constexpr std::size_t kChunkTargetBytes = std::size_t{1024} * std::size_t{1024};

std::uint32_t read_u32_le(const std::uint8_t* ptr) noexcept {
    std::uint32_t val = 0;
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

float read_f32_le(const std::uint8_t* ptr) noexcept {
    float val = 0.0F;
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

struct ConvertVecsArgs {
    const std::filesystem::path& src_path;
    const std::filesystem::path& dst_path;
    std::uint32_t expected_dim;
    bool is_float_input;
};

StatusOr<ConvertResult> convert_vecs_impl(const ConvertVecsArgs& args) {
    std::ifstream in(args.src_path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return Status(StatusCode::not_found, "Failed to open input vector file");
    }

    const std::streamoff raw_size_off = in.tellg();
    if (raw_size_off <= 0) {
        return Status(StatusCode::corrupt_data, "Input vector file is empty or unreadable");
    }
    const std::uint64_t raw_size = static_cast<std::uint64_t>(raw_size_off);
    if (raw_size < sizeof(std::uint32_t)) {
        return Status(StatusCode::corrupt_data, "Input vector file smaller than 4-byte dim prefix");
    }

    in.seekg(0, std::ios::beg);
    std::uint8_t dim_buf[4]{};
    if (!in.read(reinterpret_cast<char*>(dim_buf), sizeof(dim_buf))) {
        return Status(StatusCode::io_error, "Failed to read initial vector dimension");
    }
    in.seekg(0, std::ios::beg);

    const std::uint32_t logical_dim = read_u32_le(dim_buf);
    if (logical_dim == 0U || logical_dim > vdb::max_dimension) {
        return Status(StatusCode::corrupt_data, "Input vector dimension out of valid range");
    }
    if (args.expected_dim != 0U && logical_dim != args.expected_dim) {
        return Status(StatusCode::invalid_argument,
                      "Input vector dimension does not match expected_dim");
    }

    const std::uint64_t elem_size = args.is_float_input ? sizeof(float) : sizeof(std::uint8_t);
    const std::uint64_t src_row_bytes =
        sizeof(std::uint32_t) + static_cast<std::uint64_t>(logical_dim) * elem_size;
    if (raw_size % src_row_bytes != 0U) {
        return Status(StatusCode::corrupt_data,
                      "Input vector file size is not a multiple of row size");
    }

    const std::uint64_t total_vectors_u64 = raw_size / src_row_bytes;
    if (total_vectors_u64 > std::numeric_limits<std::uint32_t>::max()) {
        return Status(StatusCode::resource_exhausted, "Vector count exceeds uint32_t header limit");
    }
    const auto num_vectors = static_cast<std::uint32_t>(total_vectors_u64);
    const std::uint32_t padded_dim = pad_dimension(logical_dim);
    const std::uint64_t dst_file_size =
        sizeof(VecStoreHeader) + total_vectors_u64 * static_cast<std::uint64_t>(padded_dim);

    const std::filesystem::path staging_path = platform::staging_path_for(args.dst_path);
    auto out_or = platform::WritableFile::create_exclusive(staging_path);
    if (!out_or.ok()) {
        return out_or.status();
    }
    platform::WritableFile out = std::move(out_or.value());

    auto cleanup_staging = [&]() {
        (void)out.close();
        std::error_code ec;
        std::filesystem::remove(staging_path, ec);
    };

    if (Status st = out.preallocate(dst_file_size); !st.ok()) {
        cleanup_staging();
        return st;
    }

    const VecStoreHeader header =
        make_vec_store_header({num_vectors, logical_dim}, VecDType::kUInt8);
    std::array<std::uint8_t, sizeof(VecStoreHeader)> header_bytes{};
    std::memcpy(header_bytes.data(), &header, sizeof(VecStoreHeader));

    std::uint32_t running_crc = 0U;
    running_crc = vdb::binary::crc32c(std::as_bytes(std::span(header_bytes)), running_crc);
    if (Status st = out.append(header_bytes); !st.ok()) {
        cleanup_staging();
        return st;
    }

    const std::size_t rows_per_chunk =
        std::max<std::size_t>(1U, kChunkTargetBytes / static_cast<std::size_t>(src_row_bytes));
    std::vector<std::uint8_t> in_buf(rows_per_chunk * static_cast<std::size_t>(src_row_bytes));
    std::vector<std::uint8_t> out_buf(rows_per_chunk * static_cast<std::size_t>(padded_dim));

    std::uint32_t remaining = num_vectors;
    while (remaining > 0U) {
        const std::size_t batch = std::min<std::size_t>(remaining, rows_per_chunk);
        const std::size_t in_bytes = batch * static_cast<std::size_t>(src_row_bytes);
        const std::size_t out_bytes = batch * static_cast<std::size_t>(padded_dim);

        if (!in.read(reinterpret_cast<char*>(in_buf.data()),
                     static_cast<std::streamsize>(in_bytes))) {
            cleanup_staging();
            return Status(StatusCode::io_error,
                          "Unexpected read failure while streaming input file");
        }

        // Zero-fill output chunk so tail padding [logical_dim, padded_dim) is strictly 0x00.
        std::fill(out_buf.begin(), out_buf.begin() + static_cast<std::ptrdiff_t>(out_bytes),
                  std::uint8_t{0});

        for (std::size_t r = 0; r < batch; ++r) {
            const std::uint8_t* src_row =
                in_buf.data() + r * static_cast<std::size_t>(src_row_bytes);
            if (read_u32_le(src_row) != logical_dim) {
                cleanup_staging();
                return Status(StatusCode::corrupt_data,
                              "Mismatched vector dimension prefix mid-file");
            }

            std::uint8_t* dst_row = out_buf.data() + r * static_cast<std::size_t>(padded_dim);
            const std::uint8_t* src_data = src_row + sizeof(std::uint32_t);

            if (!args.is_float_input) {
                std::memcpy(dst_row, src_data, logical_dim);
            } else {
                for (std::uint32_t d = 0; d < logical_dim; ++d) {
                    const float val =
                        read_f32_le(src_data + static_cast<std::size_t>(d) * sizeof(float));
                    if (!std::isfinite(val) || val < 0.0F || val > 255.0F ||
                        std::trunc(val) != val) {
                        cleanup_staging();
                        return Status(StatusCode::corrupt_data,
                                      "fvecs component is not an exact integer in [0, 255]");
                    }
                    dst_row[d] = static_cast<std::uint8_t>(val);
                }
            }
        }

        const std::span<const std::uint8_t> out_span(out_buf.data(), out_bytes);
        running_crc = vdb::binary::crc32c(std::as_bytes(out_span), running_crc);
        if (Status st = out.append(out_span); !st.ok()) {
            cleanup_staging();
            return st;
        }

        remaining -= static_cast<std::uint32_t>(batch);
    }

    if (Status st = out.flush(); !st.ok()) {
        cleanup_staging();
        return st;
    }
    if (Status st = out.close(); !st.ok()) {
        cleanup_staging();
        return st;
    }
    if (Status st = platform::atomic_replace(staging_path, args.dst_path); !st.ok()) {
        cleanup_staging();
        return st;
    }

    const std::filesystem::path parent_dir =
        args.dst_path.has_parent_path() ? args.dst_path.parent_path() : std::filesystem::path(".");
    if (Status st = platform::sync_directory(parent_dir); !st.ok()) {
        return st;
    }

    return ConvertResult{
        .num_vectors = num_vectors,
        .logical_dim = logical_dim,
        .padded_dim = padded_dim,
        .file_size = dst_file_size,
        .whole_file_crc32c = running_crc,
    };
}

} // namespace

StatusOr<ConvertResult> convert_bvecs_to_vdbvec(const std::filesystem::path& src_bvecs,
                                                const std::filesystem::path& dst_vdbvec,
                                                std::uint32_t expected_dim) {
    return convert_vecs_impl({.src_path = src_bvecs,
                              .dst_path = dst_vdbvec,
                              .expected_dim = expected_dim,
                              .is_float_input = false});
}

StatusOr<ConvertResult> convert_fvecs_to_vdbvec(const std::filesystem::path& src_fvecs,
                                                const std::filesystem::path& dst_vdbvec,
                                                std::uint32_t expected_dim) {
    return convert_vecs_impl({.src_path = src_fvecs,
                              .dst_path = dst_vdbvec,
                              .expected_dim = expected_dim,
                              .is_float_input = true});
}

} // namespace vdb::internals
