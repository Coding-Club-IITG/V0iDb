#include "segment_store.hpp"
#include "binary_encoding.hpp"
#include "page_counter.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace vdb::segment_io {
namespace {

Status corrupt(const char* message) {
    return {StatusCode::corrupt_data, message};
}

template <typename T> StatusOr<std::span<const T>> mapped_span(Blob bytes) {
    // Platform mappings must support typed access to their implicit-lifetime
    // scalar storage. No arrays are decoded/copied at open.
    if constexpr (std::endian::native != std::endian::little ||
                  !std::numeric_limits<float>::is_iec559 || sizeof(float) != 4) {
        return Status{StatusCode::unimplemented,
                      "zero-copy segment reads require little-endian IEEE-754"};
    }
    if (bytes.size() % sizeof(T) != 0 ||
        (!bytes.empty() && reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(T) != 0)) {
        return corrupt("misaligned or incorrectly sized mapped section");
    }
    if (bytes.empty()) {
        return std::span<const T>{};
    }
    return std::span<const T>(reinterpret_cast<const T*>(bytes.data()), bytes.size() / sizeof(T));
}

class Vectors final : public VectorStore {
  public:
    VectorBlock data;
    std::span<const VecId> ids;
    std::uint64_t size() const noexcept override { return data.rows; }
    std::uint32_t dimension() const noexcept override { return data.dimension; }
    std::uint32_t stride() const noexcept override { return data.stride; }
    StatusOr<VectorView> at(RowId row) const override {
        if (row >= data.rows) {
            return Status{StatusCode::not_found, "vector row out of range"};
        }
        const auto rel_offset = static_cast<std::size_t>(row) * data.stride;
        internals::record_byte_touch(std::size_t{64} + rel_offset, data.stride);
        return data.data.subspan(rel_offset, data.stride);
    }
    StatusOr<VectorBlock> block(RowId first, std::size_t count) const override {
        if (first > data.rows || count > data.rows - first) {
            return Status{StatusCode::not_found, "vector block out of range"};
        }
        const auto rel_offset = static_cast<std::size_t>(first) * data.stride;
        const auto byte_len = count * data.stride;
        internals::record_byte_touch(std::size_t{64} + rel_offset, byte_len);
        return VectorBlock{data.data.subspan(rel_offset, byte_len), count, data.dimension,
                           data.stride};
    }
    StatusOr<VecId> id(RowId row) const override {
        if (row >= ids.size()) {
            return Status{StatusCode::not_found, "ID row out of range"};
        }
        return ids[row];
    }
};

class Metadata final : public MetadataStore {
  public:
    std::uint64_t count = 0;
    MetadataEncoding mode = MetadataEncoding::none;
    Blob bytes;
    std::span<const std::uint64_t> offsets;
    std::span<const RowId> rows;
    MetadataEncoding encoding() const noexcept override { return mode; }
    StatusOr<Blob> at(RowId row) const override {
        if (row >= count) {
            return Status{StatusCode::not_found, "metadata row out of range"};
        }
        if (mode == MetadataEncoding::none) {
            return Blob{};
        }
        auto index = static_cast<std::size_t>(row);
        if (mode == MetadataEncoding::sparse) {
            const auto found = std::lower_bound(rows.begin(), rows.end(), row);
            if (found == rows.end() || *found != row) {
                return Blob{};
            }
            index = static_cast<std::size_t>(found - rows.begin());
        }
        return bytes.subspan(static_cast<std::size_t>(offsets[index]),
                             static_cast<std::size_t>(offsets[index + 1] - offsets[index]));
    }
};

struct State {
    SegmentManifest manifest;
    std::vector<std::unique_ptr<MappedFile>> mappings;
    Vectors vectors;
    Metadata metadata;
    CentroidBlock centroids;
    std::span<const float> radii;
    CsrView<RowId> owned;
    CsrView<RowId> overlap;
    std::span<const float> distances;
    std::vector<routing::HierarchyLevelView> levels;
};

class ReadGuard final : public SegmentRead {
    std::shared_ptr<const State> state_;

  public:
    explicit ReadGuard(std::shared_ptr<const State> state) : state_(std::move(state)) {}
    const VectorStore& vectors() const noexcept override { return state_->vectors; }
    const MetadataStore& metadata() const noexcept override { return state_->metadata; }
    routing::HierarchyView hierarchy() const noexcept override { return {state_->levels}; }
    std::size_t posting_count() const noexcept override { return state_->centroids.rows; }
    StatusOr<PostingView> posting(PostingId id) const override {
        if (id >= posting_count()) {
            return Status{StatusCode::not_found, "posting out of range"};
        }
        const auto slice = [id](const auto& csr) {
            return csr.entries.subspan(
                static_cast<std::size_t>(csr.offsets[id]),
                static_cast<std::size_t>(csr.offsets[id + 1] - csr.offsets[id]));
        };
        const auto overlap_start = static_cast<std::size_t>(state_->overlap.offsets[id]);
        const auto overlap_size =
            static_cast<std::size_t>(state_->overlap.offsets[id + 1] - state_->overlap.offsets[id]);
        return PostingView{
            id,
            state_->centroids.data.subspan(static_cast<std::size_t>(id) * state_->centroids.stride,
                                           state_->centroids.stride),
            slice(state_->owned),
            slice(state_->overlap),
            state_->distances.subspan(overlap_start, overlap_size),
            state_->radii[id]};
    }
};

class SealedSegment final : public Segment {
    std::shared_ptr<const State> state_;

  public:
    explicit SealedSegment(std::shared_ptr<const State> state) : state_(std::move(state)) {}
    SegmentId id() const noexcept override { return state_->manifest.id; }
    StatusOr<std::unique_ptr<SegmentRead>> read() const override {
        return std::unique_ptr<SegmentRead>(new ReadGuard(state_));
    }
};

StatusOr<SegmentManifest> load_manifest(const std::filesystem::path& dir, FileAccess& access) {
    auto mapping = access.open_readonly(dir / "manifest.json");
    if (!mapping.ok()) {
        return mapping.status();
    }
    if (!mapping.value()) {
        return Status{StatusCode::internal, "null manifest mapping"};
    }
    const auto bytes = mapping.value()->bytes();
    if (bytes.empty()) {
        return corrupt("empty segment manifest");
    }
    return decode_manifest(
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
}

Status write_text(WritableFile& file, std::string_view text) {
    auto status = file.append(std::as_bytes(std::span(text.data(), text.size())));
    if (status.ok()) {
        status = file.sync();
    }
    const auto closed = file.close();
    return status.ok() ? closed : status;
}

} // namespace

Status write_segment(const std::filesystem::path& directory, const SegmentWriteInput& input,
                     const SegmentWriteOptions& options, FileAccess& access) {
    auto status = validate_postings(input.postings);
    if (!status.ok()) {
        return status;
    }
    auto hierarchy = encode_hierarchy(input.hierarchy, input.postings.centroids);
    if (!hierarchy.ok()) {
        return hierarchy.status();
    }
    auto metadata = encode_metadata(input.postings.vectors.rows, input.metadata,
                                    options.config.metadata_size_cap);
    if (!metadata.ok()) {
        return metadata.status();
    }
    std::unordered_set<VecId> external_ids;
    for (const auto id : input.postings.ids) {
        if (!external_ids.insert(id).second) {
            return {StatusCode::invalid_argument, "duplicate external vector ID"};
        }
    }
    SegmentManifest manifest;
    manifest.id = options.id;
    manifest.level = options.level;
    manifest.config = options.config;
    manifest.shape = {input.postings.vectors.rows, input.postings.centroids.rows,
                      input.postings.vectors.dimension, input.postings.vectors.stride};
    manifest.rows_clustered = input.postings.rows_clustered;
    manifest.metadata_mode = metadata.value().mode;
    manifest.metadata_populated = metadata.value().populated;
    for (const auto& level : input.hierarchy.levels) {
        manifest.hierarchy_nodes.push_back(level.centroids.rows);
    }
    // Check all manifest constraints before the first file creation.
    const auto last = manifest.metadata_mode == MetadataEncoding::none    ? 7u
                      : manifest.metadata_mode == MetadataEncoding::dense ? 9u
                                                                          : 10u;
    for (unsigned kind = 1; kind <= last; ++kind) {
        manifest.files.push_back({static_cast<FileKind>(kind), {64, 0}});
    }
    auto preliminary = encode_manifest(manifest);
    if (!preliminary.ok()) {
        return preliminary.status();
    }
    manifest.files.clear();

    const auto persist = [&](const EncodedCoreFile& encoded) -> Status {
        const auto path = directory / file_name(encoded.info.kind);
        auto output = access.create_new(path);
        if (!output.ok()) {
            return output.status();
        }
        if (!output.value()) {
            return {StatusCode::internal, "null writable file"};
        }
        const Blob payload(encoded.payload);
        auto written =
            write_binary_file(*output.value(), encoded.info, std::span<const Blob>(&payload, 1));
        if (!written.ok()) {
            return written.status();
        }
        auto mapped = access.open_readonly(path);
        if (!mapped.ok()) {
            return mapped.status();
        }
        if (!mapped.value()) {
            return {StatusCode::internal, "null verification mapping"};
        }
        if (mapped.value()->bytes().size() != written.value().size) {
            return corrupt("written file size mismatch");
        }
        auto verified = verify_file_crc(*mapped.value(), written.value().crc32c);
        if (!verified.ok()) {
            return verified;
        }
        manifest.files.push_back({encoded.info.kind, written.value()});
        return {};
    };
    for (unsigned kind = 1; kind <= 6; ++kind) {
        auto encoded = encode_core_file(input.postings, static_cast<FileKind>(kind));
        if (!encoded.ok()) {
            return encoded.status();
        }
        status = persist(encoded.value());
        if (!status.ok()) {
            return status;
        }
    }
    status = persist(hierarchy.value());
    if (!status.ok()) {
        return status;
    }
    for (const auto& file : metadata.value().files) {
        status = persist(file);
        if (!status.ok()) {
            return status;
        }
    }
    auto json = encode_manifest(manifest);
    if (!json.ok()) {
        return json.status();
    }
    auto output = access.create_new(directory / "manifest.json");
    if (!output.ok()) {
        return output.status();
    }
    if (!output.value()) {
        return {StatusCode::internal, "null manifest output"};
    }
    return write_text(*output.value(), json.value());
}

StatusOr<std::shared_ptr<const Segment>> open_segment(const std::filesystem::path& directory,
                                                      FileAccess& access) {
    auto manifest = load_manifest(directory, access);
    if (!manifest.ok()) {
        return manifest.status();
    }
    auto state = std::make_shared<State>();
    state->manifest = std::move(manifest).value();
    const auto& m = state->manifest;
    std::array<BinaryFileView, 11> files{};
    for (const auto& record : m.files) {
        auto mapping = access.open_readonly(directory / file_name(record.kind));
        if (!mapping.ok()) {
            return mapping.status();
        }
        if (!mapping.value()) {
            return Status{StatusCode::internal, "null file mapping"};
        }
        if (mapping.value()->bytes().size() != record.integrity.size) {
            return corrupt("manifest file size mismatch");
        }
        const auto bytes = mapping.value()->bytes();
        if (!bytes.empty() &&
            reinterpret_cast<std::uintptr_t>(bytes.data()) % block_alignment != 0) {
            return corrupt("file mapping must be 64-byte aligned");
        }
        auto file = read_binary_file(*mapping.value(), record.kind);
        if (!file.ok()) {
            return file.status();
        }
        files[static_cast<unsigned>(record.kind)] = file.value();
        state->mappings.push_back(std::move(mapping).value());
    }
    std::array<CoreFileSections, 7> core{};
    for (unsigned kind = 1; kind <= 6; ++kind) {
        auto sections = read_core_sections(files[kind], m.shape);
        if (!sections.ok()) {
            return sections.status();
        }
        core[kind] = sections.value();
    }
    const auto bind = []<typename T>(Blob bytes, std::span<const T>& destination) -> Status {
        auto view = mapped_span<T>(bytes);
        if (!view.ok()) {
            return view.status();
        }
        destination = view.value();
        return {};
    };
    auto status = bind(core[1].primary, state->vectors.data.data);
    if (!status.ok()) {
        return status;
    }
    state->vectors.data.rows = static_cast<std::size_t>(m.shape.rows);
    state->vectors.data.dimension = m.shape.dimension;
    state->vectors.data.stride = m.shape.padded_dimension;
    status = bind(core[2].primary, state->vectors.ids);
    if (!status.ok()) {
        return status;
    }
    status = bind(core[3].primary, state->owned.offsets);
    if (!status.ok()) {
        return status;
    }
    status = bind(core[4].primary, state->owned.entries);
    if (!status.ok()) {
        return status;
    }
    status = bind(core[5].primary, state->overlap.offsets);
    if (!status.ok()) {
        return status;
    }
    status = bind(core[5].secondary, state->overlap.entries);
    if (!status.ok()) {
        return status;
    }
    status = bind(core[5].tertiary, state->distances);
    if (!status.ok()) {
        return status;
    }
    status = bind(core[6].primary, state->centroids.data);
    if (!status.ok()) {
        return status;
    }
    state->centroids.rows = static_cast<std::size_t>(m.shape.postings);
    state->centroids.dimension = m.shape.dimension;
    state->centroids.stride = m.shape.padded_dimension;
    status = bind(core[6].secondary, state->radii);
    if (!status.ok()) {
        return status;
    }

    auto hierarchy = read_hierarchy_sections(files[7], m.shape, m.hierarchy_nodes);
    if (!hierarchy.ok()) {
        return hierarchy.status();
    }
    state->levels.push_back({state->centroids, {}, {}});
    for (std::size_t i = 1; i < hierarchy.value().size(); ++i) {
        const auto& sections = hierarchy.value()[i];
        routing::HierarchyLevelView level;
        level.centroids = {{},
                           static_cast<std::size_t>(sections.nodes),
                           m.shape.dimension,
                           m.shape.padded_dimension};
        status = bind(sections.centroids, level.centroids.data);
        if (!status.ok()) {
            return status;
        }
        status = bind(sections.owned_offsets, level.owned_children.offsets);
        if (!status.ok()) {
            return status;
        }
        status = bind(sections.owned_rows, level.owned_children.entries);
        if (!status.ok()) {
            return status;
        }
        status = bind(sections.overlap_offsets, level.overlap_children.offsets);
        if (!status.ok()) {
            return status;
        }
        status = bind(sections.overlap_rows, level.overlap_children.entries);
        if (!status.ok()) {
            return status;
        }
        state->levels.push_back(level);
    }
    auto& meta = state->metadata;
    meta.count = m.shape.rows;
    meta.mode = m.metadata_mode;
    if (meta.mode != MetadataEncoding::none) {
        if (files[8].info.count != m.shape.rows ||
            files[8].info.auxiliary_count != m.metadata_populated ||
            files[9].info.count !=
                (meta.mode == MetadataEncoding::dense ? m.shape.rows : m.metadata_populated) ||
            files[9].info.auxiliary_count != files[8].payload.size() ||
            (meta.mode == MetadataEncoding::sparse &&
             (files[10].info.count != m.metadata_populated ||
              files[10].info.auxiliary_count != m.shape.rows))) {
            return corrupt("metadata header does not match manifest");
        }
        meta.bytes = files[8].payload;
        const Blob row_bytes = meta.mode == MetadataEncoding::sparse ? files[10].payload : Blob{};
        status =
            validate_metadata_sections(meta.mode, meta.count, m.metadata_populated, meta.bytes,
                                       files[9].payload, row_bytes, m.config.metadata_size_cap);
        if (!status.ok()) {
            return status;
        }
        status = bind(files[9].payload, meta.offsets);
        if (!status.ok()) {
            return status;
        }
        status = bind(row_bytes, meta.rows);
        if (!status.ok()) {
            return status;
        }
    }
    return std::shared_ptr<const Segment>(new SealedSegment(std::move(state)));
}

Status verify_segment_files(const std::filesystem::path& directory, FileAccess& access) {
    auto manifest = load_manifest(directory, access);
    if (!manifest.ok()) {
        return manifest.status();
    }
    for (const auto& record : manifest.value().files) {
        auto mapping = access.open_readonly(directory / file_name(record.kind));
        if (!mapping.ok()) {
            return mapping.status();
        }
        if (!mapping.value()) {
            return {StatusCode::internal, "null audit mapping"};
        }
        if (mapping.value()->bytes().size() != record.integrity.size) {
            return corrupt("audit file size mismatch");
        }
        const auto status = verify_file_crc(*mapping.value(), record.integrity.crc32c);
        if (!status.ok()) {
            return status;
        }
    }
    return {};
}

} // namespace vdb::segment_io
