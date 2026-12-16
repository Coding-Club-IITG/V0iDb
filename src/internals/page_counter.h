#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace vdb::internals {

inline thread_local std::uint64_t tls_pages_touched_counter = 0;

inline void record_byte_touch([[maybe_unused]] std::size_t file_offset,
                              [[maybe_unused]] std::size_t byte_len) noexcept {
#ifdef VDB_PAGE_COUNTING
    if (byte_len == 0) {
        return;
    }
    const std::size_t first_page = file_offset >> 12U;
    const std::size_t last_page = (file_offset + byte_len - 1U) >> 12U;
    tls_pages_touched_counter += static_cast<std::uint64_t>((last_page - first_page) + 1U);
#endif
}

inline std::uint64_t exchange_tls_pages_touched() noexcept {
    return std::exchange(tls_pages_touched_counter, 0U);
}

} // namespace vdb::internals
