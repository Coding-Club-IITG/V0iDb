#include "inplace_support.hpp"

#include "centroid_distance.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <sstream>
#include <thread>

namespace vdb::inplace::test {
namespace {

bool same_bits(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

std::string fmt_overlap(const std::vector<VecOverlap>& v) {
    std::ostringstream o;
    o << "[";
    for (const auto& e : v) {
        o << " (" << e.posting << "," << e.distance << ")";
    }
    o << " ]";
    return o.str();
}

} // namespace

// ---- shadow ------------------------------------------------------------------------------------

Expected full_recompute(const ActiveState& st) {
    const std::size_t n = st.row_count();
    const std::size_t k = st.posting_count();
    const float f = st.overlap_factor();
    Expected e;
    e.rows.resize(n);
    e.owned.resize(k);
    e.posting_overlap.resize(k);
    e.nearest_of.resize(k);
    e.radius_sq.assign(k, 0.0F);
    std::vector<float> d(k);
    for (RowId r = 0; r < n; ++r) {
        const std::uint8_t* x = st.row(r);
        const PostingId owner = st.rows[r].owner;
        PostingId best = invalid_posting;
        float bd = 0;
        for (std::size_t p = 0; p < k; ++p) {
            d[p] = l2sq_u8_f32(x, st.postings[p].centroid.data(), st.stride());
            if (best == invalid_posting || closer(d[p], static_cast<PostingId>(p), bd, best)) {
                best = static_cast<PostingId>(p);
                bd = d[p];
            }
        }
        VectorState& v = e.rows[r];
        v.owner = owner;
        v.nearest = best;
        v.d1 = bd;
        for (std::size_t p = 0; p < k; ++p) {
            if (p != owner && within_overlap(d[p], bd, f)) {
                v.overlap.push_back({static_cast<PostingId>(p), d[p]});
                e.posting_overlap[p].push_back({r, d[p]});
            }
        }
        if (owner < k) {
            e.owned[owner].push_back(r);
            e.radius_sq[owner] = std::max(e.radius_sq[owner], d[owner]);
        }
        if (best != invalid_posting) {
            e.nearest_of[best].push_back(r);
        }
    }
    return e;
}

std::string compare_full(const ActiveState& st) {
    const Expected e = full_recompute(st);
    std::ostringstream o;
    for (std::size_t p = 0; p < st.posting_count(); ++p) {
        const Posting& post = st.postings[p];
        if (post.owned != e.owned[p]) {
            o << "owned list of posting " << p << " differs (" << post.owned.size() << " vs "
              << e.owned[p].size() << ")";
            return o.str();
        }
    }
    for (RowId r = 0; r < st.row_count(); ++r) {
        const VectorState& a = st.rows[r];
        const VectorState& b = e.rows[r];
        bool same =
            a.nearest == b.nearest && same_bits(a.d1, b.d1) && a.overlap.size() == b.overlap.size();
        for (std::size_t i = 0; same && i < a.overlap.size(); ++i) {
            same = a.overlap[i].posting == b.overlap[i].posting &&
                   same_bits(a.overlap[i].distance, b.overlap[i].distance);
        }
        if (!same) {
            o << "row " << r << " owner " << a.owner << ": have nearest " << a.nearest << " d1 "
              << a.d1 << " overlap " << fmt_overlap(a.overlap) << " | want nearest " << b.nearest
              << " d1 " << b.d1 << " overlap " << fmt_overlap(b.overlap);
            return o.str();
        }
    }
    for (std::size_t p = 0; p < st.posting_count(); ++p) {
        const Posting& post = st.postings[p];
        const auto& want = e.posting_overlap[p];
        bool same = post.overlap_rows.size() == post.overlap_distances.size() &&
                    post.overlap_rows.size() == want.size();
        for (std::size_t i = 0; same && i < want.size(); ++i) {
            same = post.overlap_rows[i] == want[i].row &&
                   same_bits(post.overlap_distances[i], want[i].distance);
        }
        if (!same) {
            o << "posting-side overlap list of " << p << " differs (" << post.overlap_rows.size()
              << " vs " << want.size() << ")";
            return o.str();
        }
        if (post.nearest_of != e.nearest_of[p]) {
            o << "reverse index R[" << p << "] differs (" << post.nearest_of.size() << " vs "
              << e.nearest_of[p].size() << ")";
            return o.str();
        }
        if (!same_bits(post.radius_sq, e.radius_sq[p])) {
            o << "radius of " << p << " is " << post.radius_sq << ", exact " << e.radius_sq[p];
            return o.str();
        }
    }
    return {};
}

std::string check_consistency(const ActiveState& st) {
    std::ostringstream o;
    const std::size_t n = st.row_count();
    const std::size_t k = st.posting_count();
    const float f = st.overlap_factor();
    const std::size_t stride = st.stride();
    std::vector<std::vector<RowId>> owned(k);
    std::vector<std::vector<OverlapEntry>> pov(k);
    std::vector<std::vector<RowId>> rev(k);
    std::vector<CentroidDistance> rad(k, 0.0F);
    for (RowId r = 0; r < n; ++r) {
        const VectorState& v = st.rows[r];
        const std::uint8_t* x = st.row(r);
        if (v.owner >= k || v.nearest >= k) {
            o << "row " << r << " has invalid owner/nearest";
            return o.str();
        }
        const float dn = l2sq_u8_f32(x, st.postings[v.nearest].centroid.data(), stride);
        const float dow = l2sq_u8_f32(x, st.postings[v.owner].centroid.data(), stride);
        if (!same_bits(dn, v.d1)) {
            o << "row " << r << " stored d1 " << v.d1 << " != recomputed " << dn;
            return o.str();
        }
        if (!(v.d1 <= dow)) {
            o << "row " << r << " d1 " << v.d1 << " exceeds distance to owner " << dow;
            return o.str();
        }
        bool nearest_listed = v.nearest == v.owner;
        for (std::size_t i = 0; i < v.overlap.size(); ++i) {
            const VecOverlap& e = v.overlap[i];
            if (e.posting >= k || e.posting == v.owner ||
                (i > 0 && !(v.overlap[i - 1].posting < e.posting))) {
                o << "row " << r << " overlap list malformed";
                return o.str();
            }
            const float d = l2sq_u8_f32(x, st.postings[e.posting].centroid.data(), stride);
            if (!same_bits(d, e.distance)) {
                o << "row " << r << " stale stored distance to " << e.posting << ": " << e.distance
                  << " vs " << d;
                return o.str();
            }
            if (!within_overlap(d, v.d1, f) || d < v.d1) {
                o << "row " << r << " overlap entry " << e.posting << " violates the threshold";
                return o.str();
            }
            nearest_listed = nearest_listed || e.posting == v.nearest;
            pov[e.posting].push_back({r, e.distance});
        }
        if (!nearest_listed) {
            o << "row " << r << " displaced but its nearest is not in its overlap";
            return o.str();
        }
        owned[v.owner].push_back(r);
        rev[v.nearest].push_back(r);
        rad[v.owner] = std::max(rad[v.owner], dow);
    }
    for (std::size_t p = 0; p < k; ++p) {
        const Posting& post = st.postings[p];
        if (post.owned != owned[p]) {
            o << "owned list of " << p << " does not mirror row owners";
            return o.str();
        }
        if (post.nearest_of != rev[p]) {
            o << "R[" << p << "] does not mirror row nearest";
            return o.str();
        }
        bool same = post.overlap_rows.size() == post.overlap_distances.size() &&
                    post.overlap_rows.size() == pov[p].size();
        for (std::size_t i = 0; same && i < pov[p].size(); ++i) {
            same = post.overlap_rows[i] == pov[p][i].row &&
                   same_bits(post.overlap_distances[i], pov[p][i].distance);
        }
        if (!same) {
            o << "posting-side overlap of " << p << " does not mirror rows";
            return o.str();
        }
        if (!same_bits(post.radius_sq, rad[p])) {
            o << "radius of " << p << " " << post.radius_sq << " != exact " << rad[p];
            return o.str();
        }
    }
    return {};
}

std::uint64_t state_hash(const ActiveState& st) {
    std::uint64_t h = 1469598103934665603ULL;
    auto mix = [&](std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFU;
            h *= 1099511628211ULL;
        }
    };
    auto mixf = [&](float v) { mix(std::bit_cast<std::uint32_t>(v)); };
    mix(st.row_count());
    for (const VectorState& v : st.rows) {
        mix(v.owner);
        mix(v.nearest);
        mixf(v.d1);
        mix(v.overlap.size());
        for (const auto& e : v.overlap) {
            mix(e.posting);
            mixf(e.distance);
        }
    }
    mix(st.posting_count());
    for (const Posting& p : st.postings) {
        for (float c : p.centroid) {
            mixf(c);
        }
        for (RowId r : p.owned) {
            mix(r);
        }
        for (std::size_t i = 0; i < p.overlap_rows.size(); ++i) {
            mix(p.overlap_rows[i]);
            mixf(p.overlap_distances[i]);
        }
        for (RowId r : p.nearest_of) {
            mix(r);
        }
        mixf(p.radius_sq);
        mix(p.generation);
    }
    mix(st.hierarchy.root);
    for (const HierarchyNode& nd : st.hierarchy.nodes) {
        mix(nd.level);
        mix(nd.posting);
        for (float c : nd.centroid) {
            mixf(c);
        }
        for (NodeId c : nd.children) {
            mix(c);
        }
        for (NodeId q : nd.parents) {
            mix(q);
        }
    }
    return h;
}

// ---- insert stub -------------------------------------------------------------------------------

Status stub_insert(ActiveState& st, std::span<const std::uint8_t> vector, VecId id,
                   const InsertOptions& opt, SplitReport& report, Counters& counters) {
    if (vector.size() != st.params().dimension) {
        return {StatusCode::invalid_argument, "insert: wrong dimension"};
    }
    const RowId r = st.append_vector(vector, id);
    const std::uint8_t* x = st.row(r);
    if (st.posting_count() == 0) {
        const PostingId p = st.add_posting(std::vector<float>(x, x + st.stride()));
        st.postings[p].owned.push_back(r);
        st.postings[p].nearest_of.push_back(r);
        // The centroid is the vector itself, so the radius stays 0. The distance is still
        // computed through the kernel so that d1 has the same bits a recomputation gives.
        const float d0 = l2sq_u8_f32(x, st.postings[p].centroid.data(), st.stride());
        st.postings[p].radius_sq = d0;
        st.rows[r] = VectorState{p, p, d0, {}};
        hierarchy_init(st, p);
        return {};
    }
    std::vector<Scored> cands;
    route(st, x, opt.routing, cands, counters);
    const Scored nearest = cands.front();

    const float lambda = st.params().capacity_weight;
    const auto target = static_cast<float>(st.params().target_size);
    PostingId owner = invalid_posting;
    float best_score = 0;
    float owner_d = 0;
    for (const Scored& c : cands) {
        const auto count = static_cast<float>(st.postings[c.posting].owned.size());
        const float score = c.distance + lambda * (count - target) / target;
        if (owner == invalid_posting || closer(score, c.posting, best_score, owner)) {
            owner = c.posting;
            best_score = score;
            owner_d = c.distance;
        }
    }
    if (owner != nearest.posting) {
        counters.displaced_vectors += 1;
    }
    VectorState v;
    v.owner = owner;
    v.nearest = nearest.posting;
    v.d1 = nearest.distance;
    for (const Scored& c : cands) {
        if (c.posting != owner && within_overlap(c.distance, v.d1, st.overlap_factor())) {
            v.overlap.push_back({c.posting, c.distance});
        }
    }
    std::sort(v.overlap.begin(), v.overlap.end(),
              [](const VecOverlap& a, const VecOverlap& b) { return a.posting < b.posting; });
    for (const VecOverlap& e : v.overlap) {
        st.postings[e.posting].append_overlap({r, e.distance}); // r is the largest row
    }
    st.postings[v.nearest].nearest_of.push_back(r);
    Posting& own = st.postings[owner];
    own.owned.push_back(r);
    own.radius_sq = std::max(own.radius_sq, owner_d); // Option A: centroid stays frozen
    st.rows[r] = std::move(v);
    if (needs_split(st, owner)) {
        return split_and_repair(st, owner, opt.split, report, counters);
    }
    return {};
}

void bulk_load(ActiveState& st, const std::vector<std::vector<std::uint8_t>>& vectors,
               const std::vector<std::vector<float>>& centroids,
               const std::vector<PostingId>& owners) {
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        (void)st.append_vector(vectors[i], i);
    }
    for (const auto& c : centroids) {
        (void)st.add_posting(c);
    }
    for (RowId r = 0; r < vectors.size(); ++r) {
        st.rows[r].owner = owners[r];
    }
    Expected e = full_recompute(st);
    for (RowId r = 0; r < vectors.size(); ++r) {
        st.rows[r] = std::move(e.rows[r]);
    }
    for (std::size_t p = 0; p < centroids.size(); ++p) {
        st.postings[p].owned = std::move(e.owned[p]);
        for (const auto& entry : e.posting_overlap[p]) {
            st.postings[p].append_overlap(entry);
        }
        st.postings[p].nearest_of = std::move(e.nearest_of[p]);
        st.postings[p].radius_sq = e.radius_sq[p];
    }
    Counters c;
    hierarchy_rebuild(st, c);
}

// ---- thread pool -------------------------------------------------------------------------------

Status TestPool::parallel_for(std::size_t count, std::size_t grain, const ChunkTask& task) {
    if (grain == 0) {
        return {StatusCode::invalid_argument, "grain must be positive"};
    }
    const std::size_t chunks = (count + grain - 1) / grain;
    std::vector<Status> results(chunks);
    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        for (;;) {
            const std::size_t c = next.fetch_add(1);
            if (c >= chunks) {
                return;
            }
            results[c] = task(c * grain, std::min(count, (c + 1) * grain), c);
        }
    };
    std::vector<std::thread> threads;
    const std::size_t extra = std::min(threads_, chunks) > 0 ? std::min(threads_, chunks) - 1 : 0;
    threads.reserve(extra);
    for (std::size_t i = 0; i < extra; ++i) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto& t : threads) {
        t.join();
    }
    for (Status& s : results) { // lowest-index failure
        if (!s.ok()) {
            return s;
        }
    }
    return {};
}

StatusOr<std::future<Status>> TestPool::submit(Task task) {
    std::promise<Status> promise;
    std::future<Status> fut = promise.get_future();
    promise.set_value(task());
    return fut;
}

// ---- data --------------------------------------------------------------------------------------

std::uint64_t Rng::next() noexcept {
    std::uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

const char* name(DataKind kind) {
    switch (kind) {
    case DataKind::blobs:
        return "blobs";
    case DataKind::uniform:
        return "uniform";
    case DataKind::low_entropy:
        return "low_entropy";
    case DataKind::duplicates:
        return "duplicates";
    case DataKind::sift_like:
        return "sift_like";
    }
    return "?";
}

std::vector<std::uint8_t> make_data(DataKind kind, DataShape shape, std::uint64_t seed) {
    const auto [n, dim] = shape;
    Rng rng(seed);
    std::vector<std::uint8_t> out(n * dim);
    auto clamp = [](std::int64_t v) {
        return static_cast<std::uint8_t>(std::clamp<std::int64_t>(v, 0, 255));
    };
    // Approximate normal noise from a sum of four uniforms (integer only), spread ~ +-2*width.
    auto noise = [&](std::int64_t width) {
        std::int64_t s = 0;
        for (int i = 0; i < 4; ++i) {
            s += static_cast<std::int64_t>(rng.below(static_cast<std::uint64_t>(2 * width + 1)));
        }
        return s - 4 * width;
    };
    switch (kind) {
    case DataKind::blobs: {
        const std::size_t centers = 8 + rng.below(24);
        std::vector<std::int64_t> c(centers * dim);
        for (auto& v : c) {
            v = 30 + static_cast<std::int64_t>(rng.below(196));
        }
        const std::int64_t width = 3 + static_cast<std::int64_t>(rng.below(10));
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t k = rng.below(centers);
            for (std::uint32_t j = 0; j < dim; ++j) {
                out[i * dim + j] = clamp(c[k * dim + j] + noise(width));
            }
        }
        break;
    }
    case DataKind::uniform:
        for (auto& v : out) {
            v = static_cast<std::uint8_t>(rng.below(256));
        }
        break;
    case DataKind::low_entropy: // values 0..3: many exact distance ties
        for (auto& v : out) {
            v = static_cast<std::uint8_t>(rng.below(4));
        }
        break;
    case DataKind::duplicates: { // a small pool of distinct vectors, heavily repeated
        const std::size_t pool = 3 + rng.below(20);
        std::vector<std::uint8_t> base(pool * dim);
        for (auto& v : base) {
            v = static_cast<std::uint8_t>(rng.below(256));
        }
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t k = rng.below(pool);
            std::copy_n(base.begin() + static_cast<std::ptrdiff_t>(k * dim), dim,
                        out.begin() + static_cast<std::ptrdiff_t>(i * dim));
        }
        break;
    }
    case DataKind::sift_like: { // skewed toward small values around a few modes
        const std::size_t centers = 40;
        std::vector<std::int64_t> c(centers * dim);
        for (auto& v : c) {
            const std::uint64_t u = rng.below(100);
            v = u < 55 ? static_cast<std::int64_t>(rng.below(8))
                       : static_cast<std::int64_t>(rng.below(u < 90 ? 60 : 140));
        }
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t k = rng.below(centers);
            for (std::uint32_t j = 0; j < dim; ++j) {
                out[i * dim + j] = clamp(c[k * dim + j] + noise(6));
            }
        }
        break;
    }
    }
    return out;
}

float typical_sq_distance(std::span<const std::uint8_t> data, std::uint32_t dim) {
    const auto n = data.size() / dim;
    Rng rng(12345);
    double total = 0;
    const int samples = 200;
    for (int s = 0; s < samples; ++s) {
        const std::size_t a = rng.below(n);
        const std::size_t b = rng.below(n);
        double d = 0;
        for (std::uint32_t j = 0; j < dim; ++j) {
            const double t = static_cast<double>(data[a * dim + j]) - data[b * dim + j];
            d += t * t;
        }
        total += d;
    }
    return static_cast<float>(total / samples);
}

} // namespace vdb::inplace::test
