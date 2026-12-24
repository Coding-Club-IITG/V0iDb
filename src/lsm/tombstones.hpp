#pragma once

#include "vdb/lsm.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace vdb::lsm {

// An immutable, ordered generation of tombstoned external vector IDs.
class TombstoneSnapshot final : public Tombstones {
  public:
    [[nodiscard]] bool contains(VecId id) const noexcept override;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    template <typename Fn> void for_each(Fn&& visit) const {
        for (const VecId id : *ids_) {
            visit(id);
        }
    }

    [[nodiscard]] StatusOr<std::vector<VecId>> to_vector() const;
    [[nodiscard]] StatusOr<std::shared_ptr<const TombstoneSnapshot>>
    without(std::span<const VecId> ids) const;

  private:
    friend class TombstoneSet;
    explicit TombstoneSnapshot(std::shared_ptr<const std::vector<VecId>> ids);
    std::shared_ptr<const std::vector<VecId>> ids_;
};

// Mutable owner that atomically publishes immutable sorted generations.
class TombstoneSet final {
  public:
    TombstoneSet();
    TombstoneSet(const TombstoneSet&) = delete;
    TombstoneSet& operator=(const TombstoneSet&) = delete;
    TombstoneSet(TombstoneSet&&) = delete;
    TombstoneSet& operator=(TombstoneSet&&) = delete;

    [[nodiscard]] Status add(VecId id);
    [[nodiscard]] Status retire(VecId id);
    [[nodiscard]] Status add_batch(std::span<const VecId> ids);
    [[nodiscard]] Status retire_batch(std::span<const VecId> ids);
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] StatusOr<std::shared_ptr<const TombstoneSnapshot>> snapshot() const;

    [[nodiscard]] static StatusOr<std::vector<std::byte>>
    serialize(const TombstoneSnapshot& snapshot);
    [[nodiscard]] static StatusOr<std::unique_ptr<TombstoneSet>> deserialize(Blob bytes);

  private:
    [[nodiscard]] Status mutate(std::span<const VecId> ids, bool add_ids);

    mutable std::mutex writer_mutex_;
    mutable std::mutex publish_mutex_;
    std::shared_ptr<const std::vector<VecId>> ids_;
};

struct DeletionStats {
    std::uint64_t matched = 0;
    std::uint64_t total = 0;

    [[nodiscard]] std::uint64_t live() const noexcept { return total - matched; }
    [[nodiscard]] double fraction() const noexcept {
        return total == 0 ? 0.0 : static_cast<double>(matched) / static_cast<double>(total);
    }
};

[[nodiscard]] StatusOr<DeletionStats> deletion_stats(const Tombstones& tombstones,
                                                     std::span<const VecId> collection);
[[nodiscard]] StatusOr<bool> deletion_threshold_reached(const DeletionStats& stats,
                                                        double threshold);

} // namespace vdb::lsm
