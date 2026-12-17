#include "binary_encoding.hpp"

#include <array>
#include <bit>
#include <limits>

namespace vdb::binary {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "segment encoding requires IEEE-754 binary32 floats");

template <typename UInt> Status write_uint(std::span<std::byte> output, UInt value) {
    if (output.size() < sizeof(UInt)) {
        return {StatusCode::invalid_argument, "encoding output buffer is too short"};
    }
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        output[i] = static_cast<std::byte>((value >> (8 * i)) & UInt{0xFF});
    }
    return {};
}

template <typename UInt> StatusOr<UInt> read_uint(Blob input) {
    if (input.size() < sizeof(UInt)) {
        return Status(StatusCode::corrupt_data, "truncated encoded number");
    }
    UInt value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        value |= static_cast<UInt>(std::to_integer<unsigned char>(input[i])) << (8 * i);
    }
    return value;
}

constexpr auto make_crc_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        auto value = static_cast<std::uint32_t>(i);
        for (unsigned bit = 0; bit < 8; ++bit) {
            value = (value >> 1) ^ ((value & 1U) != 0 ? 0x82F63B78U : 0U);
        }
        table[i] = value;
    }
    return table;
}

inline constexpr auto crc_table = make_crc_table();

} // namespace

Status write_u32(std::span<std::byte> output, std::uint32_t value) {
    return write_uint(output, value);
}

Status write_u64(std::span<std::byte> output, std::uint64_t value) {
    return write_uint(output, value);
}

Status write_f32(std::span<std::byte> output, float value) {
    return write_u32(output, std::bit_cast<std::uint32_t>(value));
}

StatusOr<std::uint32_t> read_u32(Blob input) {
    return read_uint<std::uint32_t>(input);
}

StatusOr<std::uint64_t> read_u64(Blob input) {
    return read_uint<std::uint64_t>(input);
}

StatusOr<float> read_f32(Blob input) {
    auto bits = read_u32(input);
    if (!bits.ok()) {
        return bits.status();
    }
    return std::bit_cast<float>(bits.value());
}

std::uint32_t crc32c(Blob input, std::uint32_t previous) noexcept {
    auto crc = previous ^ 0xFFFFFFFFU;
    for (const auto byte : input) {
        const auto index = (crc ^ std::to_integer<std::uint8_t>(byte)) & 0xFFU;
        crc = crc_table[index] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

} // namespace vdb::binary
