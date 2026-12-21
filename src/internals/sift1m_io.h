#pragma once

#include "vdb/status.hpp"

#include <cstdint>
#include <filesystem>

namespace vdb::internals {

// Converters from SIFT1M `.bvecs` / `.fvecs` benchmark datasets into the
// ingest-only `.vdbvec` (`VDBVEC01`) intermediate file format (64-byte header
// plus 32-byte-padded uint8 rows). Sealed database segments use the canonical
// `segment_format.md` files (`base.vecs` + `base.ids`).
struct ConvertResult {
    std::uint32_t num_vectors = 0;
    std::uint32_t logical_dim = 0;
    std::uint32_t padded_dim = 0;
    std::uint64_t file_size = 0;
    std::uint32_t whole_file_crc32c = 0;
};

StatusOr<ConvertResult> convert_bvecs_to_vdbvec(const std::filesystem::path& src_bvecs,
                                                const std::filesystem::path& dst_vdbvec,
                                                std::uint32_t expected_dim = 0U);

StatusOr<ConvertResult> convert_fvecs_to_vdbvec(const std::filesystem::path& src_fvecs,
                                                const std::filesystem::path& dst_vdbvec,
                                                std::uint32_t expected_dim = 0U);

} // namespace vdb::internals
