#include "segment_manifest.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace vdb::segment_io {
namespace {

constexpr std::string_view names[]{"",
                                   "base.vecs",
                                   "base.ids",
                                   "postings.offsets",
                                   "postings.owned",
                                   "postings.overlap",
                                   "centroids.bin",
                                   "hierarchy.bin",
                                   "metadata.bin",
                                   "metadata.offsets",
                                   "metadata.rows"};

struct Json {
    enum class Kind { object, array, string, number, boolean } kind;
    std::string scalar;
    std::map<std::string, Json> object;
    std::vector<Json> array;
};

// Small bounded JSON reader: no dependency added, no conversion of IDs to doubles.
class Parser {
    std::string_view input_;
    std::size_t pos_ = 0;
    [[noreturn]] void fail() const { throw std::runtime_error("invalid manifest JSON"); }
    void space() {
        while (pos_ < input_.size() && (input_[pos_] == ' ' || input_[pos_] == '\n' ||
                                        input_[pos_] == '\r' || input_[pos_] == '\t')) {
            ++pos_;
        }
    }
    bool consume(char c) {
        space();
        if (pos_ < input_.size() && input_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }
    std::string string() {
        if (!consume('"')) {
            fail();
        }
        std::string out;
        while (pos_ < input_.size()) {
            const auto c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') {
                return out;
            }
            if (c < 32 || c >= 128) {
                fail();
            } // Schema strings are ASCII.
            if (c != '\\') {
                out += static_cast<char>(c);
                continue;
            }
            if (pos_ == input_.size()) {
                fail();
            }
            const auto escaped = input_[pos_++];
            switch (escaped) {
            case '"':
            case '\\':
            case '/':
                out += escaped;
                break;
            case 'b':
                out += '\b';
                break;
            case 'f':
                out += '\f';
                break;
            case 'n':
                out += '\n';
                break;
            case 'r':
                out += '\r';
                break;
            case 't':
                out += '\t';
                break;
            case 'u': {
                unsigned value = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    if (pos_ == input_.size()) {
                        fail();
                    }
                    const char digit = input_[pos_++];
                    const int hex = digit >= '0' && digit <= '9'   ? digit - '0'
                                    : digit >= 'a' && digit <= 'f' ? digit - 'a' + 10
                                    : digit >= 'A' && digit <= 'F' ? digit - 'A' + 10
                                                                   : -1;
                    if (hex < 0) {
                        fail();
                    }
                    value = value * 16 + static_cast<unsigned>(hex);
                }
                if (value >= 128) {
                    fail();
                }
                out += static_cast<char>(value);
                break;
            }
            default:
                fail();
            }
        }
        fail();
    }
    Json value(unsigned depth) {
        if (depth > 12) {
            fail();
        }
        space();
        if (pos_ == input_.size()) {
            fail();
        }
        if (consume('{')) {
            Json out{Json::Kind::object, {}, {}, {}};
            if (consume('}')) {
                return out;
            }
            do {
                const auto key = string();
                if (!consume(':')) {
                    fail();
                }
                if (!out.object.emplace(key, value(depth + 1)).second) {
                    fail();
                }
            } while (consume(','));
            if (!consume('}')) {
                fail();
            }
            return out;
        }
        if (consume('[')) {
            Json out{Json::Kind::array, {}, {}, {}};
            if (consume(']')) {
                return out;
            }
            do {
                out.array.push_back(value(depth + 1));
            } while (consume(','));
            if (!consume(']')) {
                fail();
            }
            return out;
        }
        if (input_[pos_] == '"') {
            return {Json::Kind::string, string(), {}, {}};
        }
        for (const auto literal : {std::string_view{"true"}, std::string_view{"false"}}) {
            if (input_.substr(pos_, literal.size()) == literal) {
                pos_ += literal.size();
                return {Json::Kind::boolean, std::string(literal), {}, {}};
            }
        }
        const auto begin = pos_;
        if (input_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ == input_.size()) {
            fail();
        }
        if (input_[pos_] == '0') {
            ++pos_;
        } else {
            if (input_[pos_] < '1' || input_[pos_] > '9') {
                fail();
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < input_.size() && input_[pos_] == '.') {
            ++pos_;
            const auto digits = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
            if (pos_ == digits) {
                fail();
            }
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
                ++pos_;
            }
            const auto digits = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
            if (pos_ == digits) {
                fail();
            }
        }
        return {Json::Kind::number, std::string(input_.substr(begin, pos_ - begin)), {}, {}};
    }

  public:
    explicit Parser(std::string_view input) : input_(input) {}
    Json parse() {
        auto out = value(0);
        space();
        if (pos_ != input_.size()) {
            fail();
        }
        return out;
    }
};

const Json& field(const Json& object, const char* name, Json::Kind kind) {
    if (object.kind != Json::Kind::object) {
        throw std::runtime_error("expected JSON object");
    }
    const auto found = object.object.find(name);
    if (found == object.object.end() || found->second.kind != kind) {
        throw std::runtime_error("missing or invalid manifest field");
    }
    return found->second;
}

template <typename UInt> UInt uint_value(const Json& value) {
    UInt out = 0;
    const auto& text = value.scalar;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), out);
    if (value.kind != Json::Kind::number || parsed.ec != std::errc{} ||
        parsed.ptr != text.data() + text.size()) {
        throw std::runtime_error("invalid manifest integer");
    }
    return out;
}
template <typename UInt> UInt number(const Json& object, const char* name) {
    return uint_value<UInt>(field(object, name, Json::Kind::number));
}
float real(const Json& object, const char* name) {
    const auto& text = field(object, name, Json::Kind::number).scalar;
    float out = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), out);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        !std::isfinite(out)) {
        throw std::runtime_error("invalid manifest float");
    }
    return out;
}
std::string float_text(float value) {
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    return std::string(buffer, result.ptr);
}

Status validate_manifest(const SegmentManifest& m) {
    const auto invalid = [](const char* message) {
        return Status{StatusCode::invalid_argument, message};
    };
    // Validate persistent parameters locally: Internals must not link upwards to API.
    const auto& c = m.config;
    if (c.dimension == 0 || c.dimension > max_dimension || c.seal_threshold == 0 ||
        c.branching_factor < 2 || c.merge_factor < 2 || c.foreground_threads == 0 ||
        c.background_threads == 0 || c.max_pending_merges == 0 ||
        (c.durability != Durability::sync_on_write && c.durability != Durability::explicit_flush) ||
        (c.backpressure != Backpressure::block_inserts &&
         c.backpressure != Backpressure::reject_inserts)) {
        return invalid("invalid persistent configuration");
    }
    if (m.shape.rows == 0 || m.shape.rows > std::numeric_limits<RowId>::max() ||
        m.shape.postings == 0 || m.shape.postings > m.shape.rows ||
        m.config.dimension != m.shape.dimension ||
        m.shape.padded_dimension != (m.shape.dimension + 31) / 32 * 32 ||
        m.hierarchy_nodes.empty() || m.hierarchy_nodes.front() != m.shape.postings ||
        m.hierarchy_nodes.back() != 1 || m.metadata_populated > m.shape.rows ||
        m.rows_clustered != (m.level != 0)) {
        return invalid("invalid manifest shape, level, or hierarchy");
    }
    for (std::size_t i = 1; i < m.hierarchy_nodes.size(); ++i) {
        if (m.hierarchy_nodes[i] == 0 || m.hierarchy_nodes[i] > m.hierarchy_nodes[i - 1]) {
            return invalid("invalid manifest hierarchy node counts");
        }
    }
    const auto expected_mode = m.metadata_populated == 0 ? MetadataEncoding::none
                               : m.metadata_populated >= m.shape.rows - m.metadata_populated
                                   ? MetadataEncoding::dense
                                   : MetadataEncoding::sparse;
    if (m.metadata_mode != expected_mode) {
        return invalid("invalid manifest metadata mode");
    }
    std::unordered_set<unsigned> kinds;
    for (const auto& file : m.files) {
        const auto kind = static_cast<unsigned>(file.kind);
        if (file_name(file.kind).empty() || file.integrity.size < 64 ||
            !kinds.insert(kind).second) {
            return invalid("invalid or duplicate manifest file");
        }
    }
    const auto last = m.metadata_mode == MetadataEncoding::none    ? 7u
                      : m.metadata_mode == MetadataEncoding::dense ? 9u
                                                                   : 10u;
    if (kinds.size() != last) {
        return invalid("manifest file set is incomplete");
    }
    for (unsigned kind = 1; kind <= last; ++kind) {
        if (!kinds.contains(kind)) {
            return invalid("required manifest file is missing");
        }
    }
    return {};
}

} // namespace

std::string_view file_name(FileKind kind) noexcept {
    const auto value = static_cast<unsigned>(kind);
    return value < std::size(names) ? names[value] : std::string_view{};
}

StatusOr<std::string> encode_manifest(const SegmentManifest& m) {
    const auto status = validate_manifest(m);
    if (!status.ok()) {
        return status;
    }
    std::string out = "{";
    const auto integer = [&](const char* key, auto value) {
        out += "\"";
        out += key;
        out += "\":";
        out += std::to_string(value);
        out += ',';
    };
    integer("format_version", 1);
    integer("segment_id", m.id);
    integer("level", m.level);
    integer("n", m.shape.rows);
    integer("K", m.shape.postings);
    integer("dim", m.shape.dimension);
    integer("padded_dim", m.shape.padded_dimension);
    integer("seal_threshold", m.config.seal_threshold);
    integer("seed", m.config.seed);
    integer("branching_factor", m.config.branching_factor);
    integer("T", m.config.merge_factor);
    integer("foreground_threads", m.config.foreground_threads);
    integer("background_threads", m.config.background_threads);
    integer("max_pending_merges", m.config.max_pending_merges);
    integer("metadata_size_cap", m.config.metadata_size_cap);
    integer("metadata_populated", m.metadata_populated);
    integer("L", Baseline::target_posting_size);
    out += "\"delta\":" + float_text(Baseline::overlap_tolerance) + ',';
    out += "\"lambda\":" + float_text(Baseline::capacity_weight) + ',';
    out += "\"alpha_cap\":1.5,\"distance\":\"squared_l2\",";
    out += std::string("\"rows_clustered\":") + (m.rows_clustered ? "true," : "false,");
    out += std::string("\"metadata_mode\":\"") +
           (m.metadata_mode == MetadataEncoding::none     ? "NONE"
            : m.metadata_mode == MetadataEncoding::sparse ? "SPARSE"
                                                          : "DENSE") +
           "\",";
    out += std::string("\"durability\":\"") +
           (m.config.durability == Durability::sync_on_write ? "sync_on_write" : "explicit_flush") +
           "\",";
    out += std::string("\"backpressure\":\"") +
           (m.config.backpressure == Backpressure::block_inserts ? "block_inserts"
                                                                 : "reject_inserts") +
           "\",";
    out += "\"hierarchy_nodes\":[";
    for (std::size_t i = 0; i < m.hierarchy_nodes.size(); ++i) {
        if (i != 0) {
            out += ',';
        }
        out += std::to_string(m.hierarchy_nodes[i]);
    }
    out += "],\"files\":[";
    // Canonical file order regardless of caller insertion order.
    for (unsigned kind = 1; kind <= m.files.size(); ++kind) {
        const auto found = std::find_if(m.files.begin(), m.files.end(), [kind](const auto& file) {
            return static_cast<unsigned>(file.kind) == kind;
        });
        if (kind != 1) {
            out += ',';
        }
        out += "{\"name\":\"" + std::string(file_name(found->kind)) +
               "\",\"size\":" + std::to_string(found->integrity.size) +
               ",\"crc32c\":" + std::to_string(found->integrity.crc32c) + '}';
    }
    out += "]}\n";
    return out;
}

StatusOr<SegmentManifest> decode_manifest(std::string_view json) {
    if (json.size() > std::size_t{1024} * 1024) {
        return Status{StatusCode::corrupt_data, "manifest exceeds size limit"};
    }
    try {
        const auto root = Parser(json).parse();
        if (number<unsigned>(root, "format_version") != 1) {
            return Status{StatusCode::failed_precondition, "unsupported manifest version"};
        }
        SegmentManifest m;
        m.id = number<SegmentId>(root, "segment_id");
        m.level = number<std::uint32_t>(root, "level");
        m.shape = {number<std::uint64_t>(root, "n"), number<std::uint64_t>(root, "K"),
                   number<std::uint32_t>(root, "dim"), number<std::uint32_t>(root, "padded_dim")};
        m.config.dimension = m.shape.dimension;
        m.config.seal_threshold = number<std::uint64_t>(root, "seal_threshold");
        m.config.seed = number<std::uint64_t>(root, "seed");
        m.config.branching_factor = number<std::uint32_t>(root, "branching_factor");
        m.config.merge_factor = number<std::uint32_t>(root, "T");
        m.config.foreground_threads = number<std::uint32_t>(root, "foreground_threads");
        m.config.background_threads = number<std::uint32_t>(root, "background_threads");
        m.config.max_pending_merges = number<std::uint32_t>(root, "max_pending_merges");
        m.config.metadata_size_cap = number<std::size_t>(root, "metadata_size_cap");
        m.metadata_populated = number<std::uint64_t>(root, "metadata_populated");
        if (number<unsigned>(root, "L") != Baseline::target_posting_size ||
            real(root, "delta") != Baseline::overlap_tolerance ||
            real(root, "lambda") != Baseline::capacity_weight || real(root, "alpha_cap") != 1.5F ||
            field(root, "distance", Json::Kind::string).scalar != "squared_l2") {
            throw std::runtime_error("unsupported manifest parameters");
        }
        m.rows_clustered = field(root, "rows_clustered", Json::Kind::boolean).scalar == "true";
        const auto& mode = field(root, "metadata_mode", Json::Kind::string).scalar;
        if (mode == "NONE") {
            m.metadata_mode = MetadataEncoding::none;
        } else if (mode == "SPARSE") {
            m.metadata_mode = MetadataEncoding::sparse;
        } else if (mode == "DENSE") {
            m.metadata_mode = MetadataEncoding::dense;
        } else {
            throw std::runtime_error("unknown metadata mode");
        }
        const auto& durability = field(root, "durability", Json::Kind::string).scalar;
        if (durability == "sync_on_write") {
            m.config.durability = Durability::sync_on_write;
        } else if (durability == "explicit_flush") {
            m.config.durability = Durability::explicit_flush;
        } else {
            throw std::runtime_error("unknown durability policy");
        }
        const auto& pressure = field(root, "backpressure", Json::Kind::string).scalar;
        if (pressure == "block_inserts") {
            m.config.backpressure = Backpressure::block_inserts;
        } else if (pressure == "reject_inserts") {
            m.config.backpressure = Backpressure::reject_inserts;
        } else {
            throw std::runtime_error("unknown backpressure policy");
        }
        for (const auto& value : field(root, "hierarchy_nodes", Json::Kind::array).array) {
            m.hierarchy_nodes.push_back(uint_value<std::uint64_t>(value));
        }
        for (const auto& value : field(root, "files", Json::Kind::array).array) {
            const auto& name = field(value, "name", Json::Kind::string).scalar;
            unsigned kind = 1;
            while (kind < std::size(names) && names[kind] != name) {
                ++kind;
            }
            if (kind == std::size(names)) {
                throw std::runtime_error("unknown manifest file name");
            }
            m.files.push_back(
                {static_cast<FileKind>(kind),
                 {number<std::uint64_t>(value, "size"), number<std::uint32_t>(value, "crc32c")}});
        }
        const auto valid = validate_manifest(m);
        if (!valid.ok()) {
            return Status{StatusCode::corrupt_data, valid.message()};
        }
        return m;
    } catch (const std::runtime_error& error) {
        return Status{StatusCode::corrupt_data, error.what()};
    }
}

} // namespace vdb::segment_io
