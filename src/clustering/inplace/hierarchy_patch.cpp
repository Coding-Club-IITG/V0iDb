#include "hierarchy_patch.hpp"

#include "centroid_distance.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace vdb::inplace {
namespace {

void insert_sorted(std::vector<NodeId>& v, NodeId x) {
    auto it = std::lower_bound(v.begin(), v.end(), x);
    if (it == v.end() || *it != x) {
        v.insert(it, x);
    }
}

void erase_sorted(std::vector<NodeId>& v, NodeId x) {
    auto it = std::lower_bound(v.begin(), v.end(), x);
    if (it != v.end() && *it == x) {
        v.erase(it);
    }
}

NodeId new_node(Hierarchy& h, std::uint32_t level, std::vector<float> centroid, PostingId posting) {
    HierarchyNode n;
    n.centroid = std::move(centroid);
    n.level = level;
    n.posting = posting;
    h.nodes.push_back(std::move(n));
    return static_cast<NodeId>(h.nodes.size() - 1);
}

void detach(Hierarchy& h, NodeId n) {
    for (NodeId q : h.nodes[n].parents) {
        erase_sorted(h.nodes[q].children, n);
    }
    h.nodes[n].parents.clear();
    h.nodes[n].primary = invalid_node;
}

// Lists n under its nearest node at parent_level, plus the second nearest when it is within
// the overlap tolerance (routing overlap). Ties broken by node id.
void attach(ActiveState& s, NodeId n, std::uint32_t parent_level, Counters& counters) {
    Hierarchy& h = s.hierarchy;
    const float* c = h.nodes[n].centroid.data();
    NodeId best = invalid_node;
    NodeId second = invalid_node;
    float bd = 0;
    float sd = 0;
    for (std::size_t q = 0; q < h.nodes.size(); ++q) {
        if (h.nodes[q].level != parent_level || q == n) {
            continue;
        }
        const float d = l2sq_f32_f32(c, h.nodes[q].centroid.data(), s.stride());
        counters.centroid_distances += 1;
        const auto qid = static_cast<NodeId>(q);
        if (best == invalid_node || closer(d, qid, bd, best)) {
            second = best;
            sd = bd;
            best = qid;
            bd = d;
        } else if (second == invalid_node || closer(d, qid, sd, second)) {
            second = qid;
            sd = d;
        }
    }
    if (best == invalid_node) {
        return; // caller guarantees a node exists at parent_level
    }
    insert_sorted(h.nodes[best].children, n);
    insert_sorted(h.nodes[n].parents, best);
    h.nodes[n].primary = best;
    if (second != invalid_node && within_overlap(sd, bd, s.overlap_factor())) {
        insert_sorted(h.nodes[second].children, n);
        insert_sorted(h.nodes[n].parents, second);
    }
}

std::vector<float> mean_of(const Hierarchy& h, const std::vector<NodeId>& members,
                           std::size_t stride) {
    std::vector<double> sum(stride, 0.0);
    for (NodeId m : members) { // fixed (sorted) order
        const auto& c = h.nodes[m].centroid;
        for (std::size_t i = 0; i < stride; ++i) {
            sum[i] += static_cast<double>(c[i]);
        }
    }
    std::vector<float> out(stride, 0.0F);
    for (std::size_t i = 0; i < stride; ++i) {
        out[i] = static_cast<float>(sum[i] / static_cast<double>(members.size()));
    }
    return out;
}

// Two-means over the children of internal node m. Returns false when they cannot be separated.
bool split_node(ActiveState& s, NodeId m, std::vector<NodeId>& worklist, Counters& counters) {
    Hierarchy& h = s.hierarchy;
    const std::size_t stride = s.stride();
    const std::vector<NodeId> kids = h.nodes[m].children;
    if (kids.size() < 2) {
        return false;
    }
    // Seeds: first child, then the child farthest from it (ties to the lower id).
    const NodeId seed0 = kids.front();
    NodeId seed1 = invalid_node;
    float far = -1.0F;
    for (NodeId k : kids) {
        const float d =
            l2sq_f32_f32(h.nodes[k].centroid.data(), h.nodes[seed0].centroid.data(), stride);
        counters.centroid_distances += 1;
        if (d > far) {
            far = d;
            seed1 = k;
        }
    }
    if (!(far > 0.0F)) {
        return false;
    }
    std::vector<float> c0 = h.nodes[seed0].centroid;
    std::vector<float> c1 = h.nodes[seed1].centroid;
    std::vector<std::uint8_t> side(kids.size(), 0);
    std::vector<NodeId> g0;
    std::vector<NodeId> g1;
    for (std::uint32_t it = 0; it < s.params().two_means_iterations; ++it) {
        bool changed = it == 0;
        std::vector<NodeId> n0;
        std::vector<NodeId> n1;
        std::vector<std::uint8_t> nside(kids.size(), 0);
        for (std::size_t i = 0; i < kids.size(); ++i) {
            const float* c = h.nodes[kids[i]].centroid.data();
            const float d0 = l2sq_f32_f32(c, c0.data(), stride);
            const float d1 = l2sq_f32_f32(c, c1.data(), stride);
            counters.centroid_distances += 2;
            nside[i] = d1 < d0 ? 1 : 0;
            (nside[i] != 0 ? n1 : n0).push_back(kids[i]);
            changed = changed || nside[i] != side[i];
        }
        if (n0.empty() || n1.empty()) {
            break; // keep the previous partition
        }
        side.swap(nside);
        g0.swap(n0);
        g1.swap(n1);
        if (!changed) {
            break;
        }
        c0 = mean_of(h, g0, stride);
        c1 = mean_of(h, g1, stride);
    }
    if (g0.empty() || g1.empty()) {
        return false;
    }
    c0 = mean_of(h, g0, stride);
    c1 = mean_of(h, g1, stride);

    const std::uint32_t level = h.nodes[m].level;
    const NodeId m2 = new_node(h, level, std::move(c1), invalid_posting);
    h.nodes[m].centroid = std::move(c0);
    h.nodes[m].children = g0;
    h.nodes[m2].children = g1;
    for (NodeId k : g1) {
        erase_sorted(h.nodes[k].parents, m);
        insert_sorted(h.nodes[k].parents, m2);
        if (h.nodes[k].primary == m) {
            h.nodes[k].primary = m2;
        }
    }
    if (m == h.root) {
        std::vector<NodeId> both{m, m2};
        const NodeId r = new_node(h, level + 1, mean_of(h, both, stride), invalid_posting);
        h.nodes[r].children = both; // m < m2
        h.nodes[m].parents = {r};
        h.nodes[m2].parents = {r};
        h.nodes[m].primary = h.nodes[m2].primary = r;
        h.root = r;
        return true;
    }
    detach(h, m);
    attach(s, m, level + 1, counters);
    attach(s, m2, level + 1, counters);
    for (NodeId q : h.nodes[m].parents) {
        worklist.push_back(q);
    }
    for (NodeId q : h.nodes[m2].parents) {
        worklist.push_back(q);
    }
    return true;
}

// Retain exactly the primary paths from leaves to the root. An overlap edge
// cannot keep an otherwise empty parent alive. Prune ancestors in the same pass
// and compact in old ID order so sorted edges and deterministic ties survive.
void prune_empty_nodes(Hierarchy& h) {
    // Preserve routing edges where possible. A secondary child can change
    // primary only when its current parent will still own at least one child.
    std::vector<std::size_t> count(h.nodes.size());
    for (const auto& node : h.nodes) {
        if (node.primary != invalid_node) {
            ++count[node.primary];
        }
    }
    for (std::size_t i = 0; i < h.nodes.size(); ++i) {
        if (h.nodes[i].level == 0 || count[i] != 0) {
            continue;
        }
        for (NodeId child : h.nodes[i].children) {
            auto& owner = h.nodes[child].primary;
            if (count[owner] > 1) {
                --count[owner];
                owner = static_cast<NodeId>(i);
                ++count[i];
                break;
            }
        }
    }
    std::vector<NodeId> remap(h.nodes.size(), invalid_node);
    std::size_t live = 0;
    for (NodeId leaf : h.leaf_of) {
        NodeId id = leaf;
        while (id != invalid_node && remap[id] == invalid_node) {
            remap[id] = id;
            ++live;
            id = h.nodes[id].primary;
        }
    }
    if (live == h.nodes.size()) {
        return;
    }
    NodeId next = 0;
    for (auto& id : remap) {
        if (id != invalid_node) {
            id = next++;
        }
    }
    const auto update_edges = [&](std::vector<NodeId>& edges) {
        for (auto& id : edges) {
            id = remap[id];
        }
        std::erase(edges, invalid_node);
    };
    for (std::size_t i = 0; i < h.nodes.size(); ++i) {
        if (remap[i] == invalid_node) {
            continue;
        }
        auto& node = h.nodes[i];
        update_edges(node.parents);
        update_edges(node.children);
        if (node.primary != invalid_node) {
            node.primary = remap[node.primary];
        }
        if (remap[i] != i) {
            h.nodes[remap[i]] = std::move(node);
        }
    }
    h.nodes.resize(live);
    h.root = remap[h.root];
    for (auto& leaf : h.leaf_of) {
        if (leaf != invalid_node) {
            leaf = remap[leaf];
        }
    }
}

void rebalance(ActiveState& s, std::vector<NodeId> worklist, Counters& counters) {
    Hierarchy& h = s.hierarchy;
    const std::size_t cap = std::size_t{2} * s.params().branching;
    std::vector<NodeId> done;
    while (!worklist.empty()) {
        const NodeId q = worklist.back();
        worklist.pop_back();
        if (h.nodes[q].children.size() <= cap ||
            std::find(done.begin(), done.end(), q) != done.end()) {
            continue;
        }
        done.push_back(q);
        (void)split_node(s, q, worklist, counters); // soft cap if inseparable
    }
}

} // namespace

void hierarchy_init(ActiveState& s, PostingId first) {
    Hierarchy& h = s.hierarchy;
    h.nodes.clear();
    h.leaf_of.assign(s.posting_count(), invalid_node);
    const NodeId leaf = new_node(h, 0, s.postings[first].centroid, first);
    const NodeId root = new_node(h, 1, s.postings[first].centroid, invalid_posting);
    h.nodes[root].children = {leaf};
    h.nodes[leaf].parents = {root};
    h.nodes[leaf].primary = root;
    h.root = root;
    h.leaf_of[first] = leaf;
    hierarchy_export(s);
}

void hierarchy_on_split(ActiveState& s, PostingId a, PostingId b, Counters& counters) {
    hierarchy_on_split(s, a, b, s.postings[a].centroid, s.postings[b].centroid, s.posting_count(),
                       counters);
}

void hierarchy_on_split(ActiveState& s, PostingId a, PostingId b,
                        const std::vector<float>& center_a, const std::vector<float>& center_b,
                        std::size_t count, Counters& counters) {
    Hierarchy& h = s.hierarchy;
    if (h.leaf_of.size() < count) {
        h.leaf_of.resize(count, invalid_node);
    }
    const NodeId la = h.leaf_of[a];
    h.nodes[la].centroid = center_a;
    const NodeId lb = new_node(h, 0, center_b, b);
    h.leaf_of[b] = lb;

    detach(h, la);
    attach(s, la, 1, counters);
    attach(s, lb, 1, counters);
    std::vector<NodeId> worklist = h.nodes[la].parents;
    worklist.insert(worklist.end(), h.nodes[lb].parents.begin(), h.nodes[lb].parents.end());
    rebalance(s, std::move(worklist), counters);
    prune_empty_nodes(h);
    hierarchy_export(s);
}

void hierarchy_rebuild(ActiveState& s, Counters& counters) {
    Hierarchy& h = s.hierarchy;
    h = Hierarchy{};
    if (s.posting_count() == 0) {
        hierarchy_export(s);
        return;
    }
    hierarchy_init(s, 0);
    for (std::size_t p = 1; p < s.posting_count(); ++p) {
        const NodeId leaf = new_node(h, 0, s.postings[p].centroid, static_cast<PostingId>(p));
        h.leaf_of[p] = leaf;
        attach(s, leaf, 1, counters);
        rebalance(s, h.nodes[leaf].parents, counters);
    }
    prune_empty_nodes(h);
    hierarchy_export(s);
}

void hierarchy_export(ActiveState& s) {
    Hierarchy& h = s.hierarchy;
    const std::size_t stride = s.stride();
    if (h.nodes.empty()) {
        h.snapshot.reset();
        return;
    }
    auto snap = std::make_shared<Hierarchy::Snapshot>();
    const std::size_t count = std::size_t{h.nodes[h.root].level} + 1;
    snap->data.resize(count);
    std::vector<std::vector<NodeId>> ids(count);
    // During a rebuild, later postings do not have leaves yet.
    for (NodeId leaf : h.leaf_of) {
        if (leaf != invalid_node) {
            ids[0].push_back(leaf);
        }
    }
    std::vector<NodeId> local(h.nodes.size());
    for (NodeId i = 0; i < h.nodes.size(); ++i) {
        const auto& node = h.nodes[i];
        if (node.level == 0) {
            local[i] = node.posting;
        } else {
            auto& level = ids[node.level];
            local[i] = static_cast<NodeId>(level.size());
            level.push_back(i);
        }
    }
    for (std::size_t l = 0; l < count; ++l) {
        auto& data = snap->data[l];
        data.centers.reserve(ids[l].size() * stride);
        for (NodeId id : ids[l]) {
            const auto& node = h.nodes[id];
            data.centers.insert(data.centers.end(), node.centroid.begin(), node.centroid.end());
            for (NodeId child : node.children) {
                auto& dst = h.nodes[child].primary == id ? data.owned : data.overlap;
                dst.push_back(local[child]);
            }
            data.owned_offsets.push_back(data.owned.size());
            data.overlap_offsets.push_back(data.overlap.size());
        }
        snap->views.push_back({{data.centers, ids[l].size(), s.params().dimension, s.stride()},
                               {data.owned_offsets, data.owned},
                               {data.overlap_offsets, data.overlap}});
    }
    h.snapshot = std::move(snap);
}

Status hierarchy_check(const ActiveState& s) {
    const Hierarchy& h = s.hierarchy;
    auto fail = [](const std::string& m) {
        return Status{StatusCode::internal, "hierarchy: " + m};
    };
    if (s.posting_count() == 0) {
        return h.root == invalid_node ? Status{} : fail("root without postings");
    }
    if (h.root >= h.nodes.size() || !h.nodes[h.root].parents.empty()) {
        return fail("bad root");
    }
    for (std::size_t i = 0; i < h.nodes.size(); ++i) {
        const auto& n = h.nodes[i];
        const auto id = static_cast<NodeId>(i);
        if (!std::is_sorted(n.children.begin(), n.children.end()) ||
            std::adjacent_find(n.children.begin(), n.children.end()) != n.children.end()) {
            return fail("children not sorted/unique at " + std::to_string(i));
        }
        bool has_owned_child = false;
        for (NodeId c : n.children) {
            if (c >= h.nodes.size()) {
                return fail("invalid child ID");
            }
            has_owned_child = has_owned_child || h.nodes[c].primary == id;
            const auto& cp = h.nodes[c].parents;
            if (h.nodes[c].level + 1 != n.level || !std::binary_search(cp.begin(), cp.end(), id)) {
                return fail("child mirror/level at " + std::to_string(i));
            }
        }
        if (n.level > 0 && !has_owned_child) {
            return fail("empty owned child list at " + std::to_string(i));
        }
        if (id != h.root &&
            std::find(n.parents.begin(), n.parents.end(), n.primary) == n.parents.end()) {
            return fail("missing primary parent");
        }
        if (id != h.root && (n.parents.empty() || n.parents.size() > 2)) {
            return fail("node with 0 or >2 parents " + std::to_string(i));
        }
        for (NodeId q : n.parents) {
            if (q >= h.nodes.size()) {
                return fail("invalid parent ID");
            }
            const auto& qc = h.nodes[q].children;
            if (!std::binary_search(qc.begin(), qc.end(), id)) {
                return fail("parent mirror at " + std::to_string(i));
            }
        }
        if (n.level == 0) {
            if (n.posting >= s.posting_count() || h.leaf_of[n.posting] != id) {
                return fail("leaf posting map at " + std::to_string(i));
            }
            if (n.centroid != s.postings[n.posting].centroid) {
                return fail("leaf centroid differs from posting " + std::to_string(n.posting));
            }
        }
    }
    // Reachability of every posting from the root.
    std::vector<std::uint8_t> seen(h.nodes.size(), 0);
    std::vector<NodeId> stack{h.root};
    std::size_t leaves = 0;
    while (!stack.empty()) {
        const NodeId q = stack.back();
        stack.pop_back();
        if (seen[q] != 0) {
            continue;
        }
        seen[q] = 1;
        if (h.nodes[q].level == 0) {
            ++leaves;
        }
        for (NodeId c : h.nodes[q].children) {
            stack.push_back(c);
        }
    }
    if (leaves != s.posting_count()) {
        return fail("reachable leaves " + std::to_string(leaves) + " != postings " +
                    std::to_string(s.posting_count()));
    }
    const auto levels = h.view().levels;
    if (levels.size() != std::size_t{h.nodes[h.root].level} + 1 ||
        levels.front().centroids.rows != s.posting_count() || levels.back().centroids.rows != 1) {
        return fail("invalid hierarchy export");
    }
    for (std::size_t l = 1; l < levels.size(); ++l) {
        const auto offsets = levels[l].owned_children.offsets;
        if (offsets.size() != levels[l].centroids.rows + 1 || offsets.front() != 0 ||
            offsets.back() != levels[l].owned_children.entries.size()) {
            return fail("invalid owned child offsets");
        }
        for (std::size_t i = 1; i < offsets.size(); ++i) {
            if (offsets[i] <= offsets[i - 1]) {
                return fail("empty or reversed owned child list in export");
            }
        }
        std::vector<unsigned> owners(levels[l - 1].centroids.rows);
        for (NodeId id : levels[l].owned_children.entries) {
            if (id >= owners.size() || ++owners[id] != 1) {
                return fail("invalid primary child");
            }
        }
        if (std::find(owners.begin(), owners.end(), 0U) != owners.end()) {
            return fail("unowned child");
        }
        for (NodeId id : levels[l].overlap_children.entries) {
            if (id >= owners.size()) {
                return fail("invalid overlap child");
            }
        }
    }
    return {};
}

} // namespace vdb::inplace
