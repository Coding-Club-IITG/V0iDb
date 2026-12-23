#include "internals/segment_store.hpp"
#include "vdb/lsm.hpp"

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <memory>

namespace {

class EmptyTombstones final : public vdb::Tombstones {
  public:
    bool contains(vdb::VecId) const noexcept override { return false; }
};

TEST(LsmSegmentReadIntegrationTest, RealOpenedSegmentPinsValidReadGuardInSnapshot) {
    const std::filesystem::path fixture_dir =
        std::filesystem::path{VDB_VECTOR_STORE_FIXTURE_DIR} / "segment";

    auto seg_or = vdb::segment_io::open_segment(fixture_dir);
    ASSERT_TRUE(seg_or.ok()) << seg_or.status().message();
    std::shared_ptr<const vdb::Segment> segment = std::move(seg_or).value();

    std::unique_ptr<vdb::SegmentRead> guard;
    {
        vdb::LsmSnapshot snap;
        snap.tombstones = std::make_shared<EmptyTombstones>();
        snap.units.push_back(vdb::LiveUnit{segment, 6U, 0U, false});
        segment.reset();

        auto read_or = snap.units[0].segment->read();
        ASSERT_TRUE(read_or.ok()) << read_or.status().message();
        guard = std::move(read_or).value();
    }

    // Read guard remains valid after both original handle and LsmSnapshot are dropped.
    const vdb::VectorStore& vectors = guard->vectors();
    EXPECT_EQ(vectors.size(), 6U);
    EXPECT_EQ(vectors.dimension(), 37U);
    EXPECT_EQ(vectors.stride(), 64U);

    const std::array<vdb::VecId, 6> expected_ids{0xFFFFFFFFFFFFFFFFULL,
                                                 0x0020000000000001ULL,
                                                 0x0020000000000000ULL,
                                                 1000003ULL,
                                                 42ULL,
                                                 7ULL};
    for (vdb::RowId row = 0; row < 6U; ++row) {
        auto id_or = vectors.id(row);
        ASSERT_TRUE(id_or.ok()) << id_or.status().message();
        EXPECT_EQ(id_or.value(), expected_ids[row]);

        auto meta_or = guard->metadata().at(row);
        ASSERT_TRUE(meta_or.ok()) << meta_or.status().message();
        EXPECT_TRUE(meta_or.value().empty());
    }
}

} // namespace
