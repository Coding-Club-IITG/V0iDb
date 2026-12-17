#pragma once

#include "vdb/status.hpp"
#include "vdb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace vdb::binary {

// Encode/decode the first 4 or 8 bytes. Short output is left unchanged;
// short input returns corrupt_data. No alignment is required.
[[nodiscard]] Status write_u32(std::span<std::byte> output, std::uint32_t value);
[[nodiscard]] Status write_u64(std::span<std::byte> output, std::uint64_t value);
[[nodiscard]] Status write_f32(std::span<std::byte> output, float value);
[[nodiscard]] StatusOr<std::uint32_t> read_u32(Blob input);
[[nodiscard]] StatusOr<std::uint64_t> read_u64(Blob input);
[[nodiscard]] StatusOr<float> read_f32(Blob input);

// CRC-32C/Castagnoli: reflected polynomial 0x82F63B78, initial register
// 0xFFFFFFFF, final XOR 0xFFFFFFFF. Empty input has checksum zero.
// Pass the previous returned checksum to continue across file chunks.
[[nodiscard]] std::uint32_t crc32c(Blob input, std::uint32_t previous = 0) noexcept;

} // namespace vdb::binary
