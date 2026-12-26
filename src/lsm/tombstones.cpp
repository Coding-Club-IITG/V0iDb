#include "tombstones.hpp"

#include "internals/binary_encoding.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <new>

namespace vdb::lsm {
namespace {

constexpr std::size_t header_size = 24;
constexpr std::size_t checksum_size = 4;
constexpr std::size_t minimum_record_size = header_size + checksum_size;
constexpr std::uint32_t format_version = 1;
constexpr char magic[] = "V0IDBTMB";

Status resource_error(const char* message) {
    return {StatusCode::resource_exhausted, message};
}

} // namespace

TombstoneSnapshot::TombstoneSnapshot(std::shared_ptr<const std::vector<VecId>> ids)
    : ids_(std::move(ids)) {}

bool TombstoneSnapshot::contains(VecId id) const noexcept {
    return std::binary_search(ids_->begin(), ids_->end(), id);
}

std::size_t TombstoneSnapshot::size() const noexcept {
    return ids_->size();
}

bool TombstoneSnapshot::empty() const noexcept {
    return ids_->empty();
}

StatusOr<std::vector<VecId>> TombstoneSnapshot::to_vector() const {
    try {
        return *ids_;
    } catch (const std::bad_alloc&) {
        return resource_error("unable to copy tombstone IDs");
    } catch (const std::length_error&) {
        return resource_error("tombstone ID copy is too large");
    }
}

StatusOr<std::shared_ptr<const TombstoneSnapshot>>
TombstoneSnapshot::without(std::span<const VecId> ids) const {
    try {
        std::vector<VecId> removed(ids.begin(), ids.end());
        std::sort(removed.begin(), removed.end());
        removed.erase(std::unique(removed.begin(), removed.end()), removed.end());
        std::vector<VecId> kept;
        kept.reserve(ids_->size());
        std::set_difference(ids_->begin(), ids_->end(), removed.begin(), removed.end(),
                            std::back_inserter(kept));
        auto generation = std::make_shared<const std::vector<VecId>>(std::move(kept));
        return std::shared_ptr<const TombstoneSnapshot>(
            new TombstoneSnapshot(std::move(generation)));
    } catch (const std::bad_alloc&) {
        return resource_error("unable to derive tombstone snapshot");
    } catch (const std::length_error&) {
        return resource_error("derived tombstone snapshot is too large");
    }
}

TombstoneSet::TombstoneSet() : ids_(std::make_shared<const std::vector<VecId>>()) {}

Status TombstoneSet::add(VecId id) {
    return mutate(std::span<const VecId>(&id, 1), true);
}

Status TombstoneSet::retire(VecId id) {
    return mutate(std::span<const VecId>(&id, 1), false);
}

Status TombstoneSet::add_batch(std::span<const VecId> ids) {
    return mutate(ids, true);
}

Status TombstoneSet::retire_batch(std::span<const VecId> ids) {
    return mutate(ids, false);
}

Status TombstoneSet::mutate(std::span<const VecId> ids, bool add_ids) {
    if (ids.empty()) {
        return {};
    }

    try {
        std::lock_guard writer_lock(writer_mutex_);
        std::vector<VecId> incoming(ids.begin(), ids.end());
        std::sort(incoming.begin(), incoming.end());
        incoming.erase(std::unique(incoming.begin(), incoming.end()), incoming.end());

        std::shared_ptr<const std::vector<VecId>> current;
        {
            std::lock_guard publish_lock(publish_mutex_);
            current = ids_;
        }

        std::vector<VecId> replacement;
        if (add_ids) {
            if (incoming.size() > replacement.max_size() - current->size()) {
                return resource_error("tombstone generation is too large");
            }
            replacement.reserve(current->size() + incoming.size());
            std::set_union(current->begin(), current->end(), incoming.begin(), incoming.end(),
                           std::back_inserter(replacement));
        } else {
            replacement.reserve(current->size());
            std::set_difference(current->begin(), current->end(), incoming.begin(), incoming.end(),
                                std::back_inserter(replacement));
        }
        if (replacement == *current) {
            return {};
        }

        auto next = std::make_shared<const std::vector<VecId>>(std::move(replacement));
        {
            std::lock_guard publish_lock(publish_mutex_);
            ids_ = std::move(next);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return resource_error("unable to publish tombstone generation");
    } catch (const std::length_error&) {
        return resource_error("tombstone generation is too large");
    }
}

std::size_t TombstoneSet::size() const {
    std::lock_guard publish_lock(publish_mutex_);
    return ids_->size();
}

StatusOr<std::shared_ptr<const TombstoneSnapshot>> TombstoneSet::snapshot() const {
    try {
        std::shared_ptr<const std::vector<VecId>> current;
        {
            std::lock_guard publish_lock(publish_mutex_);
            current = ids_;
        }
        return std::shared_ptr<const TombstoneSnapshot>(new TombstoneSnapshot(std::move(current)));
    } catch (const std::bad_alloc&) {
        return resource_error("unable to allocate tombstone snapshot");
    }
}

StatusOr<std::vector<std::byte>> TombstoneSet::serialize(const TombstoneSnapshot& snapshot) {
    if (snapshot.size() > (std::numeric_limits<std::size_t>::max() - minimum_record_size) / 8) {
        return resource_error("serialized tombstone set is too large");
    }
    const std::size_t payload_size = snapshot.size() * 8;
    const std::size_t data_size = header_size + payload_size;
    try {
        std::vector<std::byte> bytes(data_size + checksum_size);
        for (std::size_t i = 0; i < sizeof(magic) - 1; ++i) {
            bytes[i] = static_cast<std::byte>(magic[i]);
        }
        if (auto st = binary::write_u32(std::span<std::byte>(bytes).subspan(8, 4), format_version);
            !st.ok()) {
            return st;
        }
        if (auto st = binary::write_u32(std::span<std::byte>(bytes).subspan(12, 4),
                                        static_cast<std::uint32_t>(header_size));
            !st.ok()) {
            return st;
        }
        if (auto st = binary::write_u64(std::span<std::byte>(bytes).subspan(16, 8),
                                        static_cast<std::uint64_t>(snapshot.size()));
            !st.ok()) {
            return st;
        }
        std::size_t offset = header_size;
        Status encode_status;
        snapshot.for_each([&](VecId id) {
            if (!encode_status.ok()) {
                return;
            }
            const auto st = binary::write_u64(std::span<std::byte>(bytes).subspan(offset, 8), id);
            if (!st.ok()) {
                encode_status = st;
                return;
            }
            offset += 8;
        });
        if (!encode_status.ok()) {
            return encode_status;
        }
        const auto crc = binary::crc32c(Blob(bytes.data(), data_size));
        if (auto st = binary::write_u32(std::span<std::byte>(bytes).subspan(data_size, 4), crc);
            !st.ok()) {
            return st;
        }
        return bytes;
    } catch (const std::bad_alloc&) {
        return resource_error("unable to serialize tombstone set");
    } catch (const std::length_error&) {
        return resource_error("serialized tombstone set is too large");
    }
}

StatusOr<std::unique_ptr<TombstoneSet>> TombstoneSet::deserialize(Blob bytes) {
    if (bytes.size() < minimum_record_size) {
        return Status(StatusCode::corrupt_data, "tombstone record is truncated");
    }
    for (std::size_t i = 0; i < sizeof(magic) - 1; ++i) {
        if (std::to_integer<unsigned char>(bytes[i]) != static_cast<unsigned char>(magic[i])) {
            return Status(StatusCode::corrupt_data, "invalid tombstone magic");
        }
    }
    auto version = binary::read_u32(bytes.subspan(8, 4));
    if (!version.ok()) {
        return version.status();
    }
    if (version.value() != format_version) {
        return Status(StatusCode::failed_precondition, "unsupported tombstone format version");
    }
    auto header = binary::read_u32(bytes.subspan(12, 4));
    if (!header.ok()) {
        return header.status();
    }
    if (header.value() != header_size) {
        return Status(StatusCode::corrupt_data, "invalid tombstone header size");
    }
    auto count = binary::read_u64(bytes.subspan(16, 8));
    if (!count.ok()) {
        return count.status();
    }
    const std::size_t payload_size = bytes.size() - minimum_record_size;
    if (payload_size % 8 != 0 || count.value() != payload_size / 8) {
        return Status(StatusCode::corrupt_data, "tombstone count does not match record size");
    }
    auto stored_crc = binary::read_u32(bytes.subspan(bytes.size() - checksum_size, checksum_size));
    if (!stored_crc.ok()) {
        return stored_crc.status();
    }
    if (binary::crc32c(bytes.first(bytes.size() - checksum_size)) != stored_crc.value()) {
        return Status(StatusCode::corrupt_data, "tombstone checksum mismatch");
    }
    VecId previous = 0;
    bool has_previous = false;
    for (std::size_t offset = header_size; offset < bytes.size() - checksum_size; offset += 8) {
        auto id = binary::read_u64(bytes.subspan(offset, 8));
        if (!id.ok()) {
            return id.status();
        }
        if (has_previous && id.value() <= previous) {
            return Status(StatusCode::corrupt_data, "tombstone IDs are not strictly ascending");
        }
        previous = id.value();
        has_previous = true;
    }

    try {
        std::vector<VecId> ids;
        ids.reserve(static_cast<std::size_t>(count.value()));
        for (std::size_t offset = header_size; offset < bytes.size() - checksum_size; offset += 8) {
            ids.push_back(binary::read_u64(bytes.subspan(offset, 8)).value());
        }
        auto result = std::make_unique<TombstoneSet>();
        if (!ids.empty()) {
            std::lock_guard publish_lock(result->publish_mutex_);
            result->ids_ = std::make_shared<const std::vector<VecId>>(std::move(ids));
        }
        return result;
    } catch (const std::bad_alloc&) {
        return resource_error("unable to deserialize tombstone set");
    } catch (const std::length_error&) {
        return resource_error("tombstone record is too large");
    }
}

StatusOr<DeletionStats> deletion_stats(const Tombstones& tombstones,
                                       std::span<const VecId> collection) {
    DeletionStats stats{0, static_cast<std::uint64_t>(collection.size())};
    for (const VecId id : collection) {
        if (tombstones.contains(id)) {
            ++stats.matched;
        }
    }
    return stats;
}

StatusOr<bool> deletion_threshold_reached(const DeletionStats& stats, double threshold) {
    if (!std::isfinite(threshold) || threshold < 0.0 || threshold > 1.0) {
        return Status(StatusCode::invalid_argument,
                      "deletion threshold must be finite and in [0, 1]");
    }
    if (stats.matched > stats.total) {
        return Status(StatusCode::invalid_argument, "matched tombstones cannot exceed total IDs");
    }
    return stats.matched > 0 && stats.fraction() >= threshold;
}

} // namespace vdb::lsm
