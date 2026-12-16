#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace vdb::internals {

namespace detail {

constexpr std::array<std::uint32_t, 256> make_crc32c_table() noexcept {
    constexpr std::uint32_t kPoly = 0x82F63B78U;
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < 256U; ++i) {
        std::uint32_t crc = i;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1U) != 0U ? ((crc >> 1U) ^ kPoly) : (crc >> 1U);
        }
        table[i] = crc;
    }
    return table;
}

inline constexpr std::array<std::uint32_t, 256> kCrc32cTable = make_crc32c_table();

} // namespace detail

inline std::uint32_t crc32c_update(std::uint32_t running_crc,
                                   std::span<const std::uint8_t> data) noexcept {
    std::uint32_t crc = running_crc;
    for (const std::uint8_t byte : data) {
        crc = detail::kCrc32cTable[(crc ^ byte) & 0xFFU] ^ (crc >> 8U);
    }
    return crc;
}

inline std::uint32_t crc32c(std::span<const std::uint8_t> data) noexcept {
    return ~crc32c_update(0xFFFFFFFFU, data);
}

} // namespace vdb::internals
