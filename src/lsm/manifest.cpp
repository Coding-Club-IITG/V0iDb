#include "manifest.hpp"

#include "internals/binary_encoding.hpp"
#include "internals/platform/platform.h"
#include "internals/segment_store.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <set>
#include <system_error>
#include <unordered_set>
#include <utility>

namespace vdb::lsm {
namespace {

constexpr std::array<char, 8> kManifestMagic = {'V', '0', 'I', 'D', 'L', 'M', 'N', 'F'};
constexpr std::uint32_t kManifestVersion = 1U;
constexpr std::uint32_t kHeaderSize = 128U;
constexpr std::size_t kChecksumSize = 4U;
constexpr std::size_t kMinimumRecordSize = kHeaderSize + kChecksumSize;
constexpr std::size_t kMaxRelativePathBytes = 4096U;
constexpr std::size_t kMaxRecentRetirements = 4096U;

class ManifestFileAccess final : public vdb::segment_io::FileAccess {
  public:
    StatusOr<std::unique_ptr<WritableFile>> create_new(const std::filesystem::path& path) override {
        return WritableFile::create_new(path);
    }
    StatusOr<std::unique_ptr<MappedFile>>
    open_readonly(const std::filesystem::path& path) override {
        return MappedFile::open_readonly(path);
    }
};

Status corrupt(const std::string& message) {
    return {StatusCode::corrupt_data, message};
}

Status invalid(const std::string& message) {
    return {StatusCode::invalid_argument, message};
}

Status validate_config_fields(const Config& c) {
    if (c.dimension == 0U || c.dimension > max_dimension) {
        return invalid("manifest config dimension out of range");
    }
    if (c.seal_threshold == 0U) {
        return invalid("manifest config seal_threshold must be positive");
    }
    if (c.durability != Durability::sync_on_write && c.durability != Durability::explicit_flush) {
        return invalid("manifest config invalid durability");
    }
    if (c.backpressure != Backpressure::block_inserts &&
        c.backpressure != Backpressure::reject_inserts) {
        return invalid("manifest config invalid backpressure");
    }
    if (c.branching_factor < 2U || c.merge_factor < 2U) {
        return invalid("manifest config factors must be >= 2");
    }
    if (c.foreground_threads == 0U || c.background_threads == 0U || c.max_pending_merges == 0U) {
        return invalid("manifest config pool/queue sizes must be positive");
    }
    return {};
}

class ByteWriter {
  public:
    void push_u8(std::uint8_t value) { buf_.push_back(static_cast<std::byte>(value)); }

    Status push_u32(std::uint32_t value) {
        const std::size_t offset = buf_.size();
        buf_.resize(offset + 4U);
        return binary::write_u32(std::span<std::byte>(buf_).subspan(offset, 4U), value);
    }

    Status push_u64(std::uint64_t value) {
        const std::size_t offset = buf_.size();
        buf_.resize(offset + 8U);
        return binary::write_u64(std::span<std::byte>(buf_).subspan(offset, 8U), value);
    }

    void push_bytes(Blob bytes) { buf_.insert(buf_.end(), bytes.begin(), bytes.end()); }

    Status push_string(std::string_view text) {
        if (text.size() > std::numeric_limits<std::uint32_t>::max()) {
            return invalid("manifest string exceeds u32 length");
        }
        if (auto st = push_u32(static_cast<std::uint32_t>(text.size())); !st.ok()) {
            return st;
        }
        for (const char ch : text) {
            buf_.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
        }
        return {};
    }

    std::vector<std::byte>& buffer() noexcept { return buf_; }
    std::vector<std::byte> take() noexcept { return std::move(buf_); }

  private:
    std::vector<std::byte> buf_;
};

class ByteReader {
  public:
    explicit ByteReader(Blob data) : data_(data) {}

    [[nodiscard]] std::size_t remaining() const noexcept { return data_.size() - pos_; }

    StatusOr<std::uint8_t> read_u8() {
        if (remaining() < 1U) {
            return corrupt("unexpected EOF reading u8");
        }
        const auto val = std::to_integer<std::uint8_t>(data_[pos_]);
        ++pos_;
        return val;
    }

    StatusOr<std::uint32_t> read_u32() {
        if (remaining() < 4U) {
            return corrupt("unexpected EOF reading u32");
        }
        auto val = binary::read_u32(data_.subspan(pos_, 4U));
        pos_ += 4U;
        return val;
    }

    StatusOr<std::uint64_t> read_u64() {
        if (remaining() < 8U) {
            return corrupt("unexpected EOF reading u64");
        }
        auto val = binary::read_u64(data_.subspan(pos_, 8U));
        pos_ += 8U;
        return val;
    }

    StatusOr<Blob> read_blob(std::size_t len) {
        if (remaining() < len) {
            return corrupt("unexpected EOF reading blob");
        }
        const Blob slice = data_.subspan(pos_, len);
        pos_ += len;
        return slice;
    }

    StatusOr<std::string> read_string() {
        auto len_or = read_u32();
        if (!len_or.ok()) {
            return len_or.status();
        }
        const std::size_t len = len_or.value();
        if (len > kMaxRelativePathBytes || remaining() < len) {
            return corrupt("manifest string length invalid or truncated");
        }
        std::string out;
        out.reserve(len);
        for (std::size_t i = 0; i < len; ++i) {
            out.push_back(static_cast<char>(std::to_integer<unsigned char>(data_[pos_ + i])));
        }
        pos_ += len;
        return out;
    }

  private:
    Blob data_;
    std::size_t pos_ = 0;
};

// Guard wrapper keeping a RetirementToken alive across the entire SegmentRead
// lifetime. Declaration order matters: token_ MUST precede inner_ so C++ destroys
// inner_ (releasing mapped files/locks) BEFORE ~RetirementToken() removes dir.
class TrackedSegmentRead final : public SegmentRead {
  public:
    TrackedSegmentRead(std::unique_ptr<SegmentRead> inner, std::shared_ptr<void> token)
        : token_(std::move(token)), inner_(std::move(inner)) {}

    const VectorStore& vectors() const noexcept override { return inner_->vectors(); }
    const MetadataStore& metadata() const noexcept override { return inner_->metadata(); }
    routing::HierarchyView hierarchy() const noexcept override { return inner_->hierarchy(); }
    std::size_t posting_count() const noexcept override { return inner_->posting_count(); }
    StatusOr<PostingView> posting(PostingId id) const override { return inner_->posting(id); }

  private:
    std::shared_ptr<void> token_;
    std::unique_ptr<SegmentRead> inner_;
};

// Lifetime wrapper delegating all Segment operations while holding a RetirementToken.
// token_ precedes inner_ so inner_ is destroyed before ~RetirementToken() deletes files.
class TrackedSegment final : public Segment {
  public:
    TrackedSegment(std::shared_ptr<const Segment> inner, std::shared_ptr<void> token)
        : token_(std::move(token)), inner_(std::move(inner)) {}

    SegmentId id() const noexcept override { return inner_->id(); }

    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        auto guard_or = inner_->read();
        if (!guard_or.ok()) {
            return guard_or.status();
        }
        return std::unique_ptr<SegmentRead>(
            new TrackedSegmentRead(std::move(guard_or).value(), token_));
    }

  private:
    std::shared_ptr<void> token_;
    std::shared_ptr<const Segment> inner_;
};

std::uint8_t encode_durability(Durability d) noexcept {
    return d == Durability::sync_on_write ? 1U : 2U;
}

std::uint8_t encode_backpressure(Backpressure b) noexcept {
    return b == Backpressure::block_inserts ? 1U : 2U;
}

Status validate_manifest_semantics(const GlobalManifest& m, bool strict_decode) {
    auto status_err = [strict_decode](const std::string& msg) {
        return strict_decode ? corrupt(msg) : invalid(msg);
    };
    if (m.format_version != kManifestVersion) {
        return {StatusCode::failed_precondition, "unsupported global manifest version"};
    }
    if (m.generation == 0U) {
        return status_err("manifest generation must be positive");
    }
    if (auto cfg_st = validate_config_fields(m.config); !cfg_st.ok()) {
        return status_err(cfg_st.message());
    }
    if (m.next_segment_id == 0U) {
        return status_err("next_segment_id must be positive");
    }
    if (m.wal_truncated_through > m.wal_checkpoint_lsn) {
        return status_err("wal_truncated_through exceeds wal_checkpoint_lsn");
    }

    std::unordered_set<SegmentId> seen_ids;
    seen_ids.reserve(m.segments.size());
    for (const auto& seg : m.segments) {
        if (seg.id == 0U || seg.id >= m.next_segment_id) {
            return status_err("segment id out of bounds relative to next_segment_id");
        }
        if (!seen_ids.insert(seg.id).second) {
            return status_err("duplicate segment id in manifest");
        }
        if (seg.live_vectors > seg.vector_count) {
            return status_err("segment live_vectors exceeds vector_count");
        }
        if (auto path_st = validate_relative_path(seg.relative_dir); !path_st.ok()) {
            return status_err(path_st.message());
        }
    }

    if (m.tombstone_blob.empty()) {
        return status_err("manifest tombstone blob must not be empty");
    }
    auto tomb_or = TombstoneSet::deserialize(m.tombstone_blob);
    if (!tomb_or.ok()) {
        return tomb_or.status();
    }

    std::unordered_set<std::uint64_t> seen_ckpts;
    for (const auto& ckpt : m.checkpoints) {
        if (ckpt.checkpoint_id == 0U || !seen_ckpts.insert(ckpt.checkpoint_id).second) {
            return status_err("invalid or duplicate checkpoint id in manifest");
        }
        if (auto path_st = validate_relative_path(ckpt.relative_path); !path_st.ok()) {
            return status_err(path_st.message());
        }
    }

    for (const auto& obs : m.pending_obsolete_dirs) {
        if (auto path_st = validate_relative_path(obs); !path_st.ok()) {
            return status_err(path_st.message());
        }
    }

    std::unordered_set<VecId> seen_reclaimed;
    seen_reclaimed.reserve(m.reclaimed_watermarks.size());
    for (const auto& wm : m.reclaimed_watermarks) {
        if (wm.wal_lsn == 0U) {
            return status_err("reclaimed watermark wal_lsn must be positive");
        }
        if (!seen_reclaimed.insert(wm.id).second) {
            return status_err("duplicate reclaimed watermark id in manifest");
        }
    }

    return {};
}

} // namespace

Status validate_relative_path(std::string_view rel) {
    if (rel.empty() || rel.size() > kMaxRelativePathBytes) {
        return invalid("relative path is empty or too long");
    }
    if (rel.front() == '/' || rel.find('\\') != std::string_view::npos ||
        rel.find('\0') != std::string_view::npos) {
        return invalid("relative path contains disallowed characters");
    }
    if (rel.size() >= 2U && rel[1] == ':') {
        return invalid("relative path must not contain drive prefix");
    }
    std::size_t start = 0;
    while (start <= rel.size()) {
        const std::size_t slash = rel.find('/', start);
        const std::size_t end = slash == std::string_view::npos ? rel.size() : slash;
        const std::string_view part = rel.substr(start, end - start);
        if (part.empty() || part == "." || part == "..") {
            return invalid("relative path contains empty or traversal segment");
        }
        if (slash == std::string_view::npos) {
            break;
        }
        start = slash + 1U;
    }
    return {};
}

Status validate_lsm_config(const Config& config) {
    return validate_config_fields(config);
}

StatusOr<std::uint32_t> lsm_padded_dimension(std::uint32_t dimension) {
    if (dimension == 0U || dimension > max_dimension) {
        return invalid("dimension must be in [1, 33024]");
    }
    return ((dimension + dimension_multiple - 1U) / dimension_multiple) * dimension_multiple;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Status validate_persistent_config(const Config& expected, const Config& loaded) {
    if (expected.dimension != loaded.dimension) {
        return invalid("index dimension mismatch against existing manifest");
    }
    if (expected.seal_threshold != loaded.seal_threshold) {
        return invalid("index seal_threshold mismatch against existing manifest");
    }
    if (expected.branching_factor != loaded.branching_factor) {
        return invalid("index branching_factor mismatch against existing manifest");
    }
    if (expected.merge_factor != loaded.merge_factor) {
        return invalid("index merge_factor mismatch against existing manifest");
    }
    if (expected.metadata_size_cap != loaded.metadata_size_cap) {
        return invalid("index metadata_size_cap mismatch against existing manifest");
    }
    if (expected.seed != loaded.seed) {
        return invalid("index seed mismatch against existing manifest");
    }
    return {};
}

StatusOr<std::vector<std::byte>> encode_global_manifest(const GlobalManifest& manifest) {
    if (auto st = validate_manifest_semantics(manifest, /*strict_decode=*/false); !st.ok()) {
        return st;
    }
    if (manifest.segments.size() > std::numeric_limits<std::uint32_t>::max() ||
        manifest.tombstone_blob.size() > std::numeric_limits<std::uint32_t>::max() ||
        manifest.checkpoints.size() > std::numeric_limits<std::uint32_t>::max() ||
        manifest.pending_obsolete_dirs.size() > std::numeric_limits<std::uint32_t>::max() ||
        manifest.reclaimed_watermarks.size() > std::numeric_limits<std::uint32_t>::max()) {
        return invalid("manifest section count exceeds u32");
    }

    try {
        ByteWriter w;
        for (const char ch : kManifestMagic) {
            w.push_u8(static_cast<std::uint8_t>(ch));
        }
        if (auto st = w.push_u32(manifest.format_version); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(kHeaderSize); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(manifest.generation); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(manifest.config.dimension); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(manifest.config.seal_threshold); !st.ok()) {
            return st;
        }
        w.push_u8(encode_durability(manifest.config.durability));
        w.push_u8(encode_backpressure(manifest.config.backpressure));
        w.push_u8(0U);
        w.push_u8(0U);
        if (auto st = w.push_u32(manifest.config.branching_factor); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(manifest.config.merge_factor); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(manifest.config.foreground_threads); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(manifest.config.background_threads); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(manifest.config.max_pending_merges); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(0U); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(static_cast<std::uint64_t>(manifest.config.metadata_size_cap));
            !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(manifest.config.seed); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(manifest.next_segment_id); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(manifest.wal_checkpoint_lsn); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u64(manifest.wal_truncated_through); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(static_cast<std::uint32_t>(manifest.segments.size())); !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(static_cast<std::uint32_t>(manifest.tombstone_blob.size()));
            !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(static_cast<std::uint32_t>(manifest.checkpoints.size()));
            !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(static_cast<std::uint32_t>(manifest.pending_obsolete_dirs.size()));
            !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(static_cast<std::uint32_t>(manifest.reclaimed_watermarks.size()));
            !st.ok()) {
            return st;
        }
        if (auto st = w.push_u32(0U); !st.ok()) {
            return st;
        }

        // Canonicalize segment order by id for deterministic manifest output.
        std::vector<GlobalSegmentEntry> sorted_segments = manifest.segments;
        std::sort(
            sorted_segments.begin(), sorted_segments.end(),
            [](const GlobalSegmentEntry& a, const GlobalSegmentEntry& b) { return a.id < b.id; });
        for (const auto& seg : sorted_segments) {
            if (auto st = w.push_u64(seg.id); !st.ok()) {
                return st;
            }
            if (auto st = w.push_u32(seg.level); !st.ok()) {
                return st;
            }
            if (auto st = w.push_u64(seg.vector_count); !st.ok()) {
                return st;
            }
            if (auto st = w.push_u64(seg.live_vectors); !st.ok()) {
                return st;
            }
            if (auto st = w.push_string(seg.relative_dir); !st.ok()) {
                return st;
            }
        }

        w.push_bytes(manifest.tombstone_blob);

        for (const auto& ckpt : manifest.checkpoints) {
            if (auto st = w.push_u64(ckpt.checkpoint_id); !st.ok()) {
                return st;
            }
            if (auto st = w.push_u64(ckpt.manifest_generation); !st.ok()) {
                return st;
            }
            if (auto st = w.push_u64(ckpt.wal_lsn); !st.ok()) {
                return st;
            }
            if (auto st = w.push_string(ckpt.relative_path); !st.ok()) {
                return st;
            }
        }

        for (const auto& obs : manifest.pending_obsolete_dirs) {
            if (auto st = w.push_string(obs); !st.ok()) {
                return st;
            }
        }

        std::vector<ReclaimedWatermark> sorted_reclaimed = manifest.reclaimed_watermarks;
        std::sort(
            sorted_reclaimed.begin(), sorted_reclaimed.end(),
            [](const ReclaimedWatermark& a, const ReclaimedWatermark& b) { return a.id < b.id; });
        for (const auto& wm : sorted_reclaimed) {
            if (auto st = w.push_u64(wm.id); !st.ok()) {
                return st;
            }
            if (auto st = w.push_u64(wm.wal_lsn); !st.ok()) {
                return st;
            }
        }

        const std::uint32_t crc = binary::crc32c(w.buffer());
        if (auto st = w.push_u32(crc); !st.ok()) {
            return st;
        }
        return w.take();
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "unable to encode global manifest"};
    }
}

StatusOr<GlobalManifest> decode_global_manifest(Blob bytes) {
    if (bytes.size() < kMinimumRecordSize) {
        return corrupt("global manifest record is truncated");
    }
    for (std::size_t i = 0; i < kManifestMagic.size(); ++i) {
        if (std::to_integer<char>(bytes[i]) != kManifestMagic[i]) {
            return corrupt("invalid global manifest magic");
        }
    }

    const std::size_t stored_crc_pos = bytes.size() - kChecksumSize;
    auto stored_crc_or = binary::read_u32(bytes.subspan(stored_crc_pos, kChecksumSize));
    if (!stored_crc_or.ok()) {
        return stored_crc_or.status();
    }
    if (binary::crc32c(bytes.first(stored_crc_pos)) != stored_crc_or.value()) {
        return corrupt("global manifest checksum mismatch");
    }

    ByteReader r(bytes.first(stored_crc_pos));
    if (auto magic_skip = r.read_blob(kManifestMagic.size()); !magic_skip.ok()) {
        return magic_skip.status();
    }
    auto ver_or = r.read_u32();
    if (!ver_or.ok()) {
        return ver_or.status();
    }
    if (ver_or.value() != kManifestVersion) {
        return Status{StatusCode::failed_precondition, "unsupported global manifest version"};
    }
    auto hdr_or = r.read_u32();
    if (!hdr_or.ok()) {
        return hdr_or.status();
    }
    if (hdr_or.value() != kHeaderSize) {
        return corrupt("invalid global manifest header size");
    }

    try {
        GlobalManifest m;
        m.format_version = ver_or.value();

        auto gen_or = r.read_u64();
        auto dim_or = r.read_u32();
        auto seal_or = r.read_u64();
        auto dur_or = r.read_u8();
        auto bp_or = r.read_u8();
        auto f0_or = r.read_u8();
        auto f1_or = r.read_u8();
        auto branch_or = r.read_u32();
        auto merge_or = r.read_u32();
        auto fg_or = r.read_u32();
        auto bg_or = r.read_u32();
        auto pending_or = r.read_u32();
        auto pad_or = r.read_u32();
        auto cap_or = r.read_u64();
        auto seed_or = r.read_u64();
        auto next_id_or = r.read_u64();
        auto ckpt_lsn_or = r.read_u64();
        auto trunc_lsn_or = r.read_u64();
        auto seg_cnt_or = r.read_u32();
        auto tomb_len_or = r.read_u32();
        auto ckpt_cnt_or = r.read_u32();
        auto obs_cnt_or = r.read_u32();
        auto reclaim_cnt_or = r.read_u32();
        auto hdr_pad_or = r.read_u32();

        if (!gen_or.ok() || !dim_or.ok() || !seal_or.ok() || !dur_or.ok() || !bp_or.ok() ||
            !f0_or.ok() || !f1_or.ok() || !branch_or.ok() || !merge_or.ok() || !fg_or.ok() ||
            !bg_or.ok() || !pending_or.ok() || !pad_or.ok() || !cap_or.ok() || !seed_or.ok() ||
            !next_id_or.ok() || !ckpt_lsn_or.ok() || !trunc_lsn_or.ok() || !seg_cnt_or.ok() ||
            !tomb_len_or.ok() || !ckpt_cnt_or.ok() || !obs_cnt_or.ok() || !reclaim_cnt_or.ok() ||
            !hdr_pad_or.ok()) {
            return corrupt("truncated global manifest header");
        }
        if (f0_or.value() != 0U || f1_or.value() != 0U || pad_or.value() != 0U ||
            hdr_pad_or.value() != 0U) {
            return corrupt("non-zero reserved manifest header field");
        }

        m.generation = gen_or.value();
        m.config.dimension = dim_or.value();
        m.config.seal_threshold = seal_or.value();
        if (dur_or.value() == 1U) {
            m.config.durability = Durability::sync_on_write;
        } else if (dur_or.value() == 2U) {
            m.config.durability = Durability::explicit_flush;
        } else {
            return corrupt("invalid durability value in manifest");
        }
        if (bp_or.value() == 1U) {
            m.config.backpressure = Backpressure::block_inserts;
        } else if (bp_or.value() == 2U) {
            m.config.backpressure = Backpressure::reject_inserts;
        } else {
            return corrupt("invalid backpressure value in manifest");
        }
        m.config.branching_factor = branch_or.value();
        m.config.merge_factor = merge_or.value();
        m.config.foreground_threads = fg_or.value();
        m.config.background_threads = bg_or.value();
        m.config.max_pending_merges = pending_or.value();
        if (cap_or.value() > std::numeric_limits<std::size_t>::max()) {
            return corrupt("metadata_size_cap exceeds platform size_t");
        }
        m.config.metadata_size_cap = static_cast<std::size_t>(cap_or.value());
        m.config.seed = seed_or.value();
        m.next_segment_id = next_id_or.value();
        m.wal_checkpoint_lsn = ckpt_lsn_or.value();
        m.wal_truncated_through = trunc_lsn_or.value();

        const std::size_t seg_count = seg_cnt_or.value();
        if (seg_count > r.remaining() / 28U) {
            return corrupt("segment count exceeds remaining manifest bytes");
        }
        m.segments.reserve(seg_count);
        for (std::size_t i = 0; i < seg_count; ++i) {
            auto id_or = r.read_u64();
            auto lvl_or = r.read_u32();
            auto vecs_or = r.read_u64();
            auto live_or = r.read_u64();
            auto dir_or = r.read_string();
            if (!id_or.ok() || !lvl_or.ok() || !vecs_or.ok() || !live_or.ok() || !dir_or.ok()) {
                return corrupt("truncated segment entry in global manifest");
            }
            m.segments.push_back(GlobalSegmentEntry{
                .id = id_or.value(),
                .level = lvl_or.value(),
                .vector_count = vecs_or.value(),
                .live_vectors = live_or.value(),
                .relative_dir = std::move(dir_or).value(),
            });
        }

        auto tomb_blob_or = r.read_blob(tomb_len_or.value());
        if (!tomb_blob_or.ok()) {
            return tomb_blob_or.status();
        }
        m.tombstone_blob.assign(tomb_blob_or.value().begin(), tomb_blob_or.value().end());

        const std::size_t ckpt_count = ckpt_cnt_or.value();
        if (ckpt_count > r.remaining() / 28U) {
            return corrupt("checkpoint count exceeds remaining manifest bytes");
        }
        m.checkpoints.reserve(ckpt_count);
        for (std::size_t i = 0; i < ckpt_count; ++i) {
            auto cid_or = r.read_u64();
            auto mgen_or = r.read_u64();
            auto lsn_or = r.read_u64();
            auto path_or = r.read_string();
            if (!cid_or.ok() || !mgen_or.ok() || !lsn_or.ok() || !path_or.ok()) {
                return corrupt("truncated checkpoint entry in global manifest");
            }
            m.checkpoints.push_back(CheckpointEntry{
                .checkpoint_id = cid_or.value(),
                .manifest_generation = mgen_or.value(),
                .wal_lsn = lsn_or.value(),
                .relative_path = std::move(path_or).value(),
            });
        }

        const std::size_t obs_count = obs_cnt_or.value();
        if (obs_count > r.remaining() / 4U) {
            return corrupt("obsolete directory count exceeds remaining manifest bytes");
        }
        m.pending_obsolete_dirs.reserve(obs_count);
        for (std::size_t i = 0; i < obs_count; ++i) {
            auto obs_or = r.read_string();
            if (!obs_or.ok()) {
                return obs_or.status();
            }
            m.pending_obsolete_dirs.push_back(std::move(obs_or).value());
        }

        const std::size_t reclaim_count = reclaim_cnt_or.value();
        if (reclaim_count > r.remaining() / 16U) {
            return corrupt("reclaimed watermark count exceeds remaining manifest bytes");
        }
        m.reclaimed_watermarks.reserve(reclaim_count);
        for (std::size_t i = 0; i < reclaim_count; ++i) {
            auto id_or = r.read_u64();
            auto lsn_or = r.read_u64();
            if (!id_or.ok() || !lsn_or.ok()) {
                return corrupt("truncated reclaimed watermark in global manifest");
            }
            m.reclaimed_watermarks.push_back(ReclaimedWatermark{
                .id = id_or.value(),
                .wal_lsn = lsn_or.value(),
            });
        }

        if (r.remaining() != 0U) {
            return corrupt("unexpected trailing bytes in global manifest");
        }

        if (auto st = validate_manifest_semantics(m, /*strict_decode=*/true); !st.ok()) {
            return st;
        }
        return m;
    } catch (const std::bad_alloc&) {
        return Status{StatusCode::resource_exhausted, "unable to decode global manifest"};
    }
}

DurableWriteResult write_file_atomic_durable_with_outcome(const std::filesystem::path& target,
                                                          Blob bytes,
                                                          const ManifestFaultHook& fault_hook) {
    namespace platform = vdb::internals::platform;
    if (fault_hook) {
        if (auto st = fault_hook("before_write"); !st.ok()) {
            return {st, DurableWritePhase::not_started_or_before_replace};
        }
    }

    const std::filesystem::path parent = target.parent_path();
    std::error_code ec;
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return {Status{StatusCode::io_error,
                           "failed to create manifest directory: " + ec.message()},
                    DurableWritePhase::not_started_or_before_replace};
        }
    }

    const std::filesystem::path tmp = platform::staging_path_for(target);
    auto wf_or = platform::WritableFile::create_exclusive(tmp);
    if (!wf_or.ok()) {
        return {wf_or.status(), DurableWritePhase::not_started_or_before_replace};
    }
    auto cleanup_tmp = [&tmp]() {
        std::error_code remove_ec;
        std::filesystem::remove(tmp, remove_ec);
    };

    platform::WritableFile wf = std::move(wf_or).value();
    const std::span<const std::uint8_t> raw(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                                            bytes.size());
    if (auto st = wf.append(raw); !st.ok()) {
        (void)wf.close();
        cleanup_tmp();
        return {st, DurableWritePhase::not_started_or_before_replace};
    }
    if (auto st = wf.flush(); !st.ok()) {
        (void)wf.close();
        cleanup_tmp();
        return {st, DurableWritePhase::not_started_or_before_replace};
    }
    if (auto st = wf.close(); !st.ok()) {
        cleanup_tmp();
        return {st, DurableWritePhase::not_started_or_before_replace};
    }

    if (fault_hook) {
        if (auto st = fault_hook("before_replace"); !st.ok()) {
            cleanup_tmp();
            return {st, DurableWritePhase::not_started_or_before_replace};
        }
    }

    if (auto st = platform::atomic_replace(tmp, target); !st.ok()) {
        cleanup_tmp();
        return {st, DurableWritePhase::not_started_or_before_replace};
    }

    if (!parent.empty()) {
        if (auto st = platform::sync_directory(parent); !st.ok()) {
            return {st, DurableWritePhase::replaced_on_disk};
        }
    }

    if (fault_hook) {
        if (auto st = fault_hook("after_replace"); !st.ok()) {
            return {st, DurableWritePhase::replaced_on_disk};
        }
    }
    return {Status{}, DurableWritePhase::replaced_on_disk};
}

Status write_file_atomic_durable(const std::filesystem::path& target, Blob bytes,
                                 const ManifestFaultHook& fault_hook) {
    return write_file_atomic_durable_with_outcome(target, bytes, fault_hook).status;
}

StatusOr<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return Status{StatusCode::not_found, "file not found: " + path.string()};
    }
    const std::ifstream::pos_type end_pos = in.tellg();
    if (end_pos < 0) {
        return Status{StatusCode::io_error, "failed to size file: " + path.string()};
    }
    const auto size = static_cast<std::size_t>(end_pos);
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> buf(size);
    if (size > 0U) {
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(size));
        if (!in.good()) {
            return Status{StatusCode::io_error, "failed to read file: " + path.string()};
        }
    }
    return buf;
}

PersistenceCoordinator::RetirementToken::~RetirementToken() {
    if (armed.load(std::memory_order_acquire) && !dir.empty()) {
        try {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        } catch (...) { // NOLINT(bugprone-empty-catch)
            // Destructor cleanup must not throw.
        }
    }
}

PersistenceCoordinator::PersistenceCoordinator(
    std::filesystem::path index_dir, GlobalManifest manifest,
    std::unique_ptr<TombstoneSet> tombstones, std::size_t max_retained_checkpoints,
    bool require_on_disk_segments,
    std::unordered_map<std::uint64_t, std::vector<std::string>> checkpoint_segment_dirs)
    : index_dir_(std::move(index_dir)), max_retained_checkpoints_(max_retained_checkpoints),
      require_on_disk_segments_(require_on_disk_segments), manifest_(std::move(manifest)),
      durable_tombstones_(std::move(tombstones)),
      checkpoint_segment_dirs_(std::move(checkpoint_segment_dirs)) {
    std::uint64_t max_ckpt = 0;
    for (const auto& c : manifest_.checkpoints) {
        max_ckpt = std::max(max_ckpt, c.checkpoint_id);
    }
    next_checkpoint_id_ = max_ckpt + 1U;
}

StatusOr<std::shared_ptr<PersistenceCoordinator>>
PersistenceCoordinator::create(PersistenceCoordinatorOptions options) {
    if (options.index_dir.empty()) {
        return invalid("index_dir must not be empty");
    }
    if (auto st = validate_config_fields(options.config); !st.ok()) {
        return st;
    }

    std::error_code ec;
    std::filesystem::create_directories(options.index_dir, ec);
    if (ec) {
        return Status{StatusCode::io_error, "failed to create index directory: " + ec.message()};
    }
    std::filesystem::create_directories(options.index_dir / "segments", ec);
    if (ec) {
        return Status{StatusCode::io_error, "failed to create segments directory: " + ec.message()};
    }
    std::filesystem::create_directories(options.index_dir / "staging", ec);
    if (ec) {
        return Status{StatusCode::io_error, "failed to create staging directory: " + ec.message()};
    }

    GlobalManifest manifest;
    std::unique_ptr<TombstoneSet> tombstones;
    bool need_initial_write = false;

    const std::filesystem::path manifest_file = options.index_dir / "MANIFEST";
    if (options.initial_manifest.has_value()) {
        manifest = *options.initial_manifest;
        if (auto st = validate_persistent_config(options.config, manifest.config); !st.ok()) {
            return st;
        }
        auto tomb_or = TombstoneSet::deserialize(manifest.tombstone_blob);
        if (!tomb_or.ok()) {
            return tomb_or.status();
        }
        tombstones = std::move(tomb_or).value();
        manifest.config = options.config;
    } else if (std::filesystem::exists(manifest_file, ec)) {
        auto bytes_or = read_file_bytes(manifest_file);
        if (!bytes_or.ok()) {
            return bytes_or.status();
        }
        auto decoded_or = decode_global_manifest(bytes_or.value());
        if (!decoded_or.ok()) {
            return decoded_or.status();
        }
        manifest = std::move(decoded_or).value();
        if (auto st = validate_persistent_config(options.config, manifest.config); !st.ok()) {
            return st;
        }
        auto tomb_or = TombstoneSet::deserialize(manifest.tombstone_blob);
        if (!tomb_or.ok()) {
            return tomb_or.status();
        }
        tombstones = std::move(tomb_or).value();
        manifest.config = options.config;
    } else {
        tombstones = std::make_unique<TombstoneSet>();
        auto snap_or = tombstones->snapshot();
        if (!snap_or.ok()) {
            return snap_or.status();
        }
        auto blob_or = TombstoneSet::serialize(*snap_or.value());
        if (!blob_or.ok()) {
            return blob_or.status();
        }
        manifest.format_version = kManifestVersion;
        manifest.generation = 1U;
        manifest.config = options.config;
        manifest.next_segment_id = 1U;
        manifest.wal_checkpoint_lsn = 0U;
        manifest.wal_truncated_through = 0U;
        manifest.tombstone_blob = std::move(blob_or).value();
        need_initial_write = true;
    }

    std::unordered_map<std::uint64_t, std::vector<std::string>> ckpt_dirs;
    for (const auto& ckpt : manifest.checkpoints) {
        auto ckpt_bytes_or = read_file_bytes(options.index_dir / ckpt.relative_path);
        if (!ckpt_bytes_or.ok()) {
            continue;
        }
        auto ckpt_decoded_or = decode_global_manifest(ckpt_bytes_or.value());
        if (!ckpt_decoded_or.ok()) {
            continue;
        }
        std::vector<std::string> dirs;
        dirs.reserve(ckpt_decoded_or.value().segments.size());
        for (const auto& s : ckpt_decoded_or.value().segments) {
            dirs.push_back(s.relative_dir);
        }
        ckpt_dirs.emplace(ckpt.checkpoint_id, std::move(dirs));
    }

    auto coordinator = std::shared_ptr<PersistenceCoordinator>(new PersistenceCoordinator(
        std::move(options.index_dir), std::move(manifest), std::move(tombstones),
        std::max<std::size_t>(1U, options.max_retained_checkpoints),
        options.require_on_disk_segments, std::move(ckpt_dirs)));

    if (need_initial_write) {
        auto bytes_or = encode_global_manifest(coordinator->manifest_);
        if (!bytes_or.ok()) {
            return bytes_or.status();
        }
        if (auto st = write_file_atomic_durable(coordinator->manifest_path(), bytes_or.value());
            !st.ok()) {
            return st;
        }
    }

    return coordinator;
}

std::filesystem::path PersistenceCoordinator::index_dir() const {
    return index_dir_;
}

std::filesystem::path PersistenceCoordinator::manifest_path() const {
    return index_dir_ / "MANIFEST";
}

std::filesystem::path PersistenceCoordinator::segment_path(SegmentId id) const {
    return index_dir_ / segment_relative_dir(id);
}

std::string PersistenceCoordinator::segment_relative_dir(SegmentId id) const {
    return "segments/seg_" + std::to_string(id);
}

bool PersistenceCoordinator::require_on_disk_segments() const noexcept {
    return require_on_disk_segments_;
}

bool PersistenceCoordinator::is_poisoned() const {
    std::lock_guard<std::mutex> lock(mu_);
    return persistence_poisoned_;
}

SealToken PersistenceCoordinator::begin_seal() const {
    std::lock_guard<std::mutex> lock(mu_);
    return SealToken{retirement_fence_epoch_};
}

Status PersistenceCoordinator::commit_seal(const SealCommit& commit, std::string relative_dir,
                                           std::optional<SealToken> token) {
    if (commit.segment_id == 0U) {
        return invalid("seal segment_id must be positive");
    }
    if (auto st = validate_relative_path(relative_dir); !st.ok()) {
        return st;
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (persistence_poisoned_) {
        return persistence_poison_status_;
    }

    if (require_on_disk_segments_) {
        if (!commit.segment || commit.segment->id() != commit.segment_id) {
            return invalid("production commit_seal requires non-null matching segment handle");
        }
        const std::filesystem::path seg_dir = index_dir_ / relative_dir;
        std::error_code ec;
        if (!std::filesystem::exists(seg_dir / "manifest.json", ec)) {
            return {StatusCode::not_found,
                    "sealed segment directory missing on-disk manifest before publication"};
        }
        ManifestFileAccess files;
        if (auto st = vdb::segment_io::verify_segment_files(seg_dir, files); !st.ok()) {
            return st;
        }
        if (auto st = vdb::internals::platform::sync_directory(seg_dir); !st.ok()) {
            return st;
        }
    }

    const std::uint64_t seal_baseline_epoch =
        token.has_value() ? token->generation_at_start : retirement_fence_epoch_;
    if (seal_baseline_epoch < min_retained_fence_epoch_) {
        return {StatusCode::failed_precondition,
                "seal token predates evicted merge retirement history; retry seal"};
    }

    // Filter out IDs already retired by either:
    // 1. Committed merges still awaiting CoreLsmIndex::apply_merge_result publication, or
    // 2. Previously published merges whose publication epoch exceeded seal's baseline epoch.
    std::unordered_set<VecId> retired_filter;
    for (const auto& [job_id, ids] : pending_publication_retirements_) {
        (void)job_id;
        retired_filter.insert(ids.begin(), ids.end());
    }
    for (const auto& rec : recent_retirements_) {
        if (rec.fence_epoch > seal_baseline_epoch) {
            retired_filter.insert(rec.reclaimed_ids.begin(), rec.reclaimed_ids.end());
        }
    }

    std::unique_ptr<TombstoneSet> candidate_tombstones;
    std::vector<std::byte> next_tombstone_blob = manifest_.tombstone_blob;
    if (commit.tombstones) {
        std::vector<VecId> to_add;
        if (const auto* snap = dynamic_cast<const TombstoneSnapshot*>(commit.tombstones.get())) {
            auto vec_or = snap->to_vector();
            if (!vec_or.ok()) {
                return vec_or.status();
            }
            for (const VecId id : vec_or.value()) {
                if (!retired_filter.contains(id)) {
                    to_add.push_back(id);
                }
            }
        }
        if (!to_add.empty()) {
            auto copy_or = TombstoneSet::deserialize(manifest_.tombstone_blob);
            if (!copy_or.ok()) {
                return copy_or.status();
            }
            candidate_tombstones = std::move(copy_or).value();
            if (auto st = candidate_tombstones->add_batch(to_add); !st.ok()) {
                return st;
            }
            auto tomb_snap_or = candidate_tombstones->snapshot();
            if (!tomb_snap_or.ok()) {
                return tomb_snap_or.status();
            }
            auto tomb_blob_or = TombstoneSet::serialize(*tomb_snap_or.value());
            if (!tomb_blob_or.ok()) {
                return tomb_blob_or.status();
            }
            next_tombstone_blob = std::move(tomb_blob_or).value();
        }
    }

    GlobalManifest next = manifest_;
    next.generation = manifest_.generation + 1U;
    next.next_segment_id = std::max(next.next_segment_id, commit.segment_id + 1U);
    next.wal_checkpoint_lsn = std::max(next.wal_checkpoint_lsn, commit.sealed_through_lsn);
    next.tombstone_blob = std::move(next_tombstone_blob);
    std::erase_if(next.reclaimed_watermarks, [&](const ReclaimedWatermark& wm) {
        return wm.wal_lsn <= next.wal_checkpoint_lsn;
    });
    prune_deleted_obsolete_dirs_locked(next);

    const std::uint64_t total_vecs = commit.segment ? [&]() -> std::uint64_t {
        auto r = commit.segment->read();
        return r.ok() ? r.value()->vectors().size() : commit.live_vectors;
    }()
        : commit.live_vectors;

    auto existing =
        std::find_if(next.segments.begin(), next.segments.end(),
                     [&](const GlobalSegmentEntry& e) { return e.id == commit.segment_id; });
    if (existing != next.segments.end()) {
        return {StatusCode::already_exists, "segment already present in manifest"};
    }
    next.segments.push_back(GlobalSegmentEntry{
        .id = commit.segment_id,
        .level = 0U,
        .vector_count = std::max(total_vecs, commit.live_vectors),
        .live_vectors = commit.live_vectors,
        .relative_dir = std::move(relative_dir),
    });

    const DurableWriteResult write_res = persist_manifest_locked(next, fault_hook_);
    if (!write_res.status.ok()) {
        if (write_res.replaced_on_disk()) {
            latch_post_replace_poison_locked(write_res.status, next);
        }
        return write_res.status;
    }
    if (candidate_tombstones) {
        durable_tombstones_ = std::move(candidate_tombstones);
    }
    manifest_ = std::move(next);
    return {};
}

MergeCommitResult
PersistenceCoordinator::commit_merge_with_outcome(const MergePublishRequest& request) {
    if (request.retired_input_ids.empty()) {
        return {invalid("merge publish requires at least one retired input segment"),
                MergeOutcomeState::failed_before_commit};
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (persistence_poisoned_) {
        return {persistence_poison_status_, MergeOutcomeState::failed_before_commit};
    }

    if (require_on_disk_segments_ && request.replacement.has_value()) {
        const std::filesystem::path rep_dir = index_dir_ / request.replacement->relative_dir;
        std::error_code ec;
        if (!std::filesystem::exists(rep_dir / "manifest.json", ec)) {
            return {Status{StatusCode::not_found,
                           "replacement segment directory missing on-disk manifest before commit"},
                    MergeOutcomeState::failed_before_commit};
        }
        ManifestFileAccess files;
        if (auto st = vdb::segment_io::verify_segment_files(rep_dir, files); !st.ok()) {
            return {st, MergeOutcomeState::failed_before_commit};
        }
    }

    GlobalManifest next = manifest_;
    next.generation = manifest_.generation + 1U;
    prune_deleted_obsolete_dirs_locked(next);

    std::unordered_set<SegmentId> retired_set(request.retired_input_ids.begin(),
                                              request.retired_input_ids.end());
    std::vector<SegmentId> matched_ids;
    std::vector<SegmentId> unreferenced_arm_ids;
    std::vector<std::pair<SegmentId, std::string>> checkpoint_protected_retired;
    std::vector<GlobalSegmentEntry> retained;
    retained.reserve(next.segments.size() + 1U);
    for (auto& seg : next.segments) {
        if (retired_set.contains(seg.id)) {
            matched_ids.push_back(seg.id);
            if (is_protected_by_checkpoint_locked(seg.relative_dir)) {
                checkpoint_protected_retired.emplace_back(seg.id, seg.relative_dir);
            } else {
                unreferenced_arm_ids.push_back(seg.id);
                next.pending_obsolete_dirs.push_back(seg.relative_dir);
            }
        } else {
            retained.push_back(std::move(seg));
        }
    }
    if (matched_ids.size() != retired_set.size()) {
        return {Status{StatusCode::not_found, "merge retired input segment missing from manifest"},
                MergeOutcomeState::failed_before_commit};
    }

    if (request.replacement.has_value()) {
        if (auto st = validate_relative_path(request.replacement->relative_dir); !st.ok()) {
            return {st, MergeOutcomeState::failed_before_commit};
        }
        if (retired_set.contains(request.replacement->id) ||
            std::any_of(retained.begin(), retained.end(), [&](const GlobalSegmentEntry& e) {
                return e.id == request.replacement->id;
            })) {
            return {
                Status{StatusCode::already_exists, "replacement segment id collides in manifest"},
                MergeOutcomeState::failed_before_commit};
        }
        next.next_segment_id = std::max(next.next_segment_id, request.replacement->id + 1U);
        retained.push_back(*request.replacement);
    }
    if (request.next_segment_id_hint > next.next_segment_id) {
        next.next_segment_id = request.next_segment_id_hint;
    }
    next.segments = std::move(retained);

    auto prev_tomb_or = durable_tombstones_->snapshot();
    if (!prev_tomb_or.ok()) {
        return {prev_tomb_or.status(), MergeOutcomeState::failed_before_commit};
    }
    std::unique_ptr<TombstoneSet> candidate_tombstones;
    if (!request.reclaimed_ids.empty()) {
        auto copy_or = TombstoneSet::deserialize(manifest_.tombstone_blob);
        if (!copy_or.ok()) {
            return {copy_or.status(), MergeOutcomeState::failed_before_commit};
        }
        candidate_tombstones = std::move(copy_or).value();
        if (auto st = candidate_tombstones->retire_batch(request.reclaimed_ids); !st.ok()) {
            return {st, MergeOutcomeState::failed_before_commit};
        }
        auto next_snap_or = candidate_tombstones->snapshot();
        if (!next_snap_or.ok()) {
            return {next_snap_or.status(), MergeOutcomeState::failed_before_commit};
        }
        auto blob_or = TombstoneSet::serialize(*next_snap_or.value());
        if (!blob_or.ok()) {
            return {blob_or.status(), MergeOutcomeState::failed_before_commit};
        }
        next.tombstone_blob = std::move(blob_or).value();

        if (request.reclaimed_through_lsn > next.wal_checkpoint_lsn) {
            std::unordered_map<VecId, Lsn> wm_map;
            wm_map.reserve(next.reclaimed_watermarks.size() + request.reclaimed_ids.size());
            for (const auto& existing_wm : next.reclaimed_watermarks) {
                wm_map[existing_wm.id] = existing_wm.wal_lsn;
            }
            for (const VecId rec_id : request.reclaimed_ids) {
                auto& entry_lsn = wm_map[rec_id];
                entry_lsn = std::max(entry_lsn, request.reclaimed_through_lsn);
            }
            next.reclaimed_watermarks.clear();
            next.reclaimed_watermarks.reserve(wm_map.size());
            for (const auto& [wm_id, wm_lsn] : wm_map) {
                if (wm_lsn > next.wal_checkpoint_lsn) {
                    next.reclaimed_watermarks.push_back(ReclaimedWatermark{wm_id, wm_lsn});
                }
            }
        }
    }

    // Pre-allocate post-commit bookkeeping structures before replacing MANIFEST on disk so
    // allocation failures do not occur after durable replacement succeeds.
    std::unordered_map<MergeJobId, std::vector<VecId>> staged_pending_entry;
    MergeRetirementRecord staged_recent_record;
    bool have_staged_pending_node = false;
    bool have_staged_recent_record = false;
    try {
        if (candidate_tombstones) {
            if (request.job_id != 0U) {
                const auto existing_it = pending_publication_retirements_.find(request.job_id);
                if (existing_it != pending_publication_retirements_.end()) {
                    existing_it->second.reserve(existing_it->second.size() +
                                                request.reclaimed_ids.size());
                } else {
                    pending_publication_retirements_.reserve(
                        pending_publication_retirements_.size() + 1U);
                    staged_pending_entry.emplace(request.job_id, request.reclaimed_ids);
                    have_staged_pending_node = true;
                }
            } else {
                staged_recent_record.fence_epoch = retirement_fence_epoch_ + 1U;
                staged_recent_record.reclaimed_ids = request.reclaimed_ids;
                have_staged_recent_record = true;
            }
        }
        if (!checkpoint_protected_retired.empty()) {
            checkpoint_held_tokens_.reserve(checkpoint_held_tokens_.size() +
                                            checkpoint_protected_retired.size());
        }
    } catch (const std::bad_alloc&) {
        return {Status{StatusCode::resource_exhausted, "merge bookkeeping oom"},
                MergeOutcomeState::failed_before_commit};
    }

    const DurableWriteResult write_res = persist_manifest_locked(next, fault_hook_);
    if (!write_res.status.ok()) {
        if (write_res.replaced_on_disk()) {
            latch_post_replace_poison_locked(write_res.status, next);
            return {write_res.status, MergeOutcomeState::failed_after_commit};
        }
        return {write_res.status, MergeOutcomeState::failed_before_commit};
    }

    // Post-replace bookkeeping: latch post-replace poison if any unexpected throw occurs.
    try {
        if (candidate_tombstones) {
            durable_tombstones_ = std::move(candidate_tombstones);
            if (request.job_id != 0U) {
                if (have_staged_pending_node) {
                    auto node = staged_pending_entry.extract(staged_pending_entry.begin());
                    pending_publication_retirements_.insert(std::move(node));
                } else if (const auto existing_it =
                               pending_publication_retirements_.find(request.job_id);
                           existing_it != pending_publication_retirements_.end()) {
                    existing_it->second.insert(existing_it->second.end(),
                                               request.reclaimed_ids.begin(),
                                               request.reclaimed_ids.end());
                }
            } else if (have_staged_recent_record) {
                ++retirement_fence_epoch_;
                staged_recent_record.fence_epoch = retirement_fence_epoch_;
                recent_retirements_.push_back(std::move(staged_recent_record));
                while (recent_retirements_.size() > kMaxRecentRetirements) {
                    min_retained_fence_epoch_ = std::max(min_retained_fence_epoch_,
                                                         recent_retirements_.front().fence_epoch);
                    recent_retirements_.pop_front();
                }
            }
        }

        for (const auto& [seg_id, rel_dir] : checkpoint_protected_retired) {
            const auto it = tracked_segments_.find(seg_id);
            if (it != tracked_segments_.end()) {
                checkpoint_held_tokens_.insert_or_assign(rel_dir, it->second);
                tracked_segments_.erase(it);
            }
        }

        // Arm retirement tokens ONLY after manifest replacement is durable and unreferenced
        // by any retained checkpoint.
        for (const SegmentId obs_id : unreferenced_arm_ids) {
            const auto it = tracked_segments_.find(obs_id);
            if (it != tracked_segments_.end()) {
                if (auto tok = it->second.lock()) {
                    tok->armed.store(true, std::memory_order_release);
                }
                tracked_segments_.erase(it);
            }
        }

        manifest_ = std::move(next);
        return {{}, MergeOutcomeState::succeeded_committed};
    } catch (const std::bad_alloc&) {
        const Status err{StatusCode::resource_exhausted, "merge post-commit oom"};
        latch_post_replace_poison_locked(err, next);
        return {err, MergeOutcomeState::failed_after_commit};
    } catch (...) {
        const Status err{StatusCode::internal, "merge post-commit threw"};
        latch_post_replace_poison_locked(err, next);
        return {err, MergeOutcomeState::failed_after_commit};
    }
}

Status PersistenceCoordinator::commit_merge(const MergePublishRequest& request) {
    return commit_merge_with_outcome(request).status;
}

void PersistenceCoordinator::acknowledge_merge_published(MergeJobId job_id) {
    if (job_id == 0U) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    ++retirement_fence_epoch_;
    const auto it = pending_publication_retirements_.find(job_id);
    if (it != pending_publication_retirements_.end()) {
        recent_retirements_.push_back(
            MergeRetirementRecord{retirement_fence_epoch_, std::move(it->second)});
        pending_publication_retirements_.erase(it);
        while (recent_retirements_.size() > kMaxRecentRetirements) {
            min_retained_fence_epoch_ =
                std::max(min_retained_fence_epoch_, recent_retirements_.front().fence_epoch);
            recent_retirements_.pop_front();
        }
    }
}

StatusOr<CheckpointEntry> PersistenceCoordinator::create_checkpoint() {
    Lsn durable_lsn = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        durable_lsn = manifest_.wal_checkpoint_lsn;
    }
    return create_checkpoint(durable_lsn);
}

StatusOr<CheckpointEntry> PersistenceCoordinator::create_checkpoint(Lsn wal_lsn) {
    std::lock_guard<std::mutex> lock(mu_);
    if (persistence_poisoned_) {
        return persistence_poison_status_;
    }
    if (wal_lsn > manifest_.wal_checkpoint_lsn) {
        return Status{StatusCode::failed_precondition,
                      "cannot advance checkpoint past durable manifest wal_checkpoint_lsn"};
    }

    GlobalManifest next = manifest_;
    next.generation = manifest_.generation + 1U;
    prune_deleted_obsolete_dirs_locked(next);

    const std::uint64_t ckpt_id = next_checkpoint_id_;
    const std::string rel = "checkpoints/ckpt_" + std::to_string(ckpt_id) + "_" +
                            std::to_string(next.generation) + ".vdbm";
    CheckpointEntry entry{
        .checkpoint_id = ckpt_id,
        .manifest_generation = next.generation,
        .wal_lsn = next.wal_checkpoint_lsn,
        .relative_path = rel,
    };

    GlobalManifest snapshot_manifest = next;
    snapshot_manifest.checkpoints.push_back(entry);
    auto snap_bytes_or = encode_global_manifest(snapshot_manifest);
    if (!snap_bytes_or.ok()) {
        return snap_bytes_or.status();
    }
    if (auto st = write_file_atomic_durable(index_dir_ / rel, snap_bytes_or.value()); !st.ok()) {
        return st;
    }

    next.checkpoints.push_back(entry);
    std::vector<CheckpointEntry> pruned_entries;
    while (next.checkpoints.size() > max_retained_checkpoints_) {
        pruned_entries.push_back(std::move(next.checkpoints.front()));
        next.checkpoints.erase(next.checkpoints.begin());
    }

    std::unordered_set<std::string> live_or_retained;
    for (const auto& s : next.segments) {
        live_or_retained.insert(s.relative_dir);
    }
    for (const auto& retained_ckpt : next.checkpoints) {
        if (const auto it = checkpoint_segment_dirs_.find(retained_ckpt.checkpoint_id);
            it != checkpoint_segment_dirs_.end()) {
            live_or_retained.insert(it->second.begin(), it->second.end());
        }
    }

    std::vector<std::string> newly_unprotected_dirs;
    for (const auto& pruned : pruned_entries) {
        const auto it = checkpoint_segment_dirs_.find(pruned.checkpoint_id);
        if (it == checkpoint_segment_dirs_.end()) {
            continue;
        }
        for (const auto& dir : it->second) {
            if (!live_or_retained.contains(dir)) {
                newly_unprotected_dirs.push_back(dir);
                if (std::find(next.pending_obsolete_dirs.begin(), next.pending_obsolete_dirs.end(),
                              dir) == next.pending_obsolete_dirs.end()) {
                    next.pending_obsolete_dirs.push_back(dir);
                }
            }
        }
    }

    const DurableWriteResult write_res = persist_manifest_locked(next, fault_hook_);
    if (!write_res.status.ok()) {
        if (write_res.replaced_on_disk()) {
            latch_post_replace_poison_locked(write_res.status, next);
        } else {
            std::error_code rm_ec;
            std::filesystem::remove(index_dir_ / rel, rm_ec);
        }
        return write_res.status;
    }

    next_checkpoint_id_ = ckpt_id + 1U;
    std::vector<std::string> new_ckpt_dirs;
    new_ckpt_dirs.reserve(next.segments.size());
    for (const auto& s : next.segments) {
        new_ckpt_dirs.push_back(s.relative_dir);
    }
    checkpoint_segment_dirs_[ckpt_id] = std::move(new_ckpt_dirs);
    for (const auto& pruned : pruned_entries) {
        checkpoint_segment_dirs_.erase(pruned.checkpoint_id);
        std::error_code ec;
        std::filesystem::remove(index_dir_ / pruned.relative_path, ec);
    }

    for (const auto& obs_dir : newly_unprotected_dirs) {
        const auto held_it = checkpoint_held_tokens_.find(obs_dir);
        if (held_it != checkpoint_held_tokens_.end()) {
            if (auto tok = held_it->second.lock()) {
                tok->armed.store(true, std::memory_order_release);
                checkpoint_held_tokens_.erase(held_it);
                continue;
            }
            checkpoint_held_tokens_.erase(held_it);
        }
        std::error_code ec;
        std::filesystem::remove_all(index_dir_ / obs_dir, ec);
    }

    manifest_ = std::move(next);
    return entry;
}

Status PersistenceCoordinator::mark_wal_truncated(Lsn through) {
    std::lock_guard<std::mutex> lock(mu_);
    if (persistence_poisoned_) {
        return persistence_poison_status_;
    }
    if (through <= manifest_.wal_truncated_through) {
        return {};
    }
    if (through > manifest_.wal_checkpoint_lsn) {
        return {StatusCode::failed_precondition,
                "cannot record WAL truncation past durable wal_checkpoint_lsn"};
    }
    GlobalManifest next = manifest_;
    next.generation = manifest_.generation + 1U;
    next.wal_truncated_through = through;
    prune_deleted_obsolete_dirs_locked(next);
    const DurableWriteResult write_res = persist_manifest_locked(next, fault_hook_);
    if (!write_res.status.ok()) {
        if (write_res.replaced_on_disk()) {
            latch_post_replace_poison_locked(write_res.status, next);
        }
        return write_res.status;
    }
    manifest_ = std::move(next);
    return {};
}

std::shared_ptr<const Segment>
PersistenceCoordinator::track_segment_lifetime(std::shared_ptr<const Segment> segment,
                                               const std::filesystem::path& segment_dir) {
    if (!segment) {
        return nullptr;
    }
    auto token = std::make_shared<RetirementToken>();
    token->dir = segment_dir;

    {
        std::lock_guard<std::mutex> lock(mu_);
        tracked_segments_[segment->id()] = token;
    }
    return std::make_shared<TrackedSegment>(std::move(segment), std::move(token));
}

GlobalManifest PersistenceCoordinator::manifest_snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    return manifest_;
}

std::vector<std::string> PersistenceCoordinator::protected_checkpoint_segment_dirs() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::unordered_set<std::string> unique_dirs;
    for (const auto& [ckpt_id, dirs] : checkpoint_segment_dirs_) {
        (void)ckpt_id;
        unique_dirs.insert(dirs.begin(), dirs.end());
    }
    return std::vector<std::string>(unique_dirs.begin(), unique_dirs.end());
}

StatusOr<std::shared_ptr<const TombstoneSnapshot>>
PersistenceCoordinator::tombstone_snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    return durable_tombstones_->snapshot();
}

void PersistenceCoordinator::set_fault_hook(ManifestFaultHook hook) {
    std::lock_guard<std::mutex> lock(mu_);
    fault_hook_ = std::move(hook);
}

DurableWriteResult
PersistenceCoordinator::persist_manifest_locked(const GlobalManifest& next_manifest,
                                                const ManifestFaultHook& hook) {
    auto encoded_or = encode_global_manifest(next_manifest);
    if (!encoded_or.ok()) {
        return {encoded_or.status(), DurableWritePhase::not_started_or_before_replace};
    }
    return write_file_atomic_durable_with_outcome(manifest_path(), encoded_or.value(), hook);
}

void PersistenceCoordinator::latch_post_replace_poison_locked(
    const Status& status, const GlobalManifest& committed_manifest) {
    persistence_poisoned_ = true;
    persistence_poison_status_ = status.ok() ? Status{StatusCode::failed_precondition,
                                                      "manifest persistence diverged after replace"}
                                             : status;
    // Keep in-memory generation/state at least as recent as what replaced MANIFEST on disk
    // while poisoning subsequent mutations so stale state can never overwrite disk.
    manifest_ = committed_manifest;
}

void PersistenceCoordinator::prune_deleted_obsolete_dirs_locked(GlobalManifest& manifest) const {
    std::erase_if(manifest.pending_obsolete_dirs, [this](const std::string& rel) {
        std::error_code ec;
        return !std::filesystem::exists(index_dir_ / rel, ec);
    });
}

bool PersistenceCoordinator::is_protected_by_checkpoint_locked(std::string_view relative_dir,
                                                               std::uint64_t ignore_ckpt_id) const {
    for (const auto& ckpt : manifest_.checkpoints) {
        if (ckpt.checkpoint_id == ignore_ckpt_id) {
            continue;
        }
        const auto it = checkpoint_segment_dirs_.find(ckpt.checkpoint_id);
        if (it == checkpoint_segment_dirs_.end()) {
            continue;
        }
        if (std::find(it->second.begin(), it->second.end(), relative_dir) != it->second.end()) {
            return true;
        }
    }
    return false;
}

} // namespace vdb::lsm
