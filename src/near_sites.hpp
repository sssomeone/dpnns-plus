// Included inside the implementation namespace in dpnn.cpp.
struct SiteBounds {
    double lo[3], hi[3];
    template<class Nodes>
    static SiteBounds of(const Nodes& nodes) {
        constexpr double inf = std::numeric_limits<double>::infinity();
        const SiteBounds empty{{inf, inf, inf}, {-inf, -inf, -inf}};
        return tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>(0, nodes.size(), 16384), empty,
            [&](const auto& r, SiteBounds b) {
                for (std::size_t i = r.begin(); i != r.end(); ++i) {
                    const double c[3] = {nodes[i].x, nodes[i].y, nodes[i].z};
                    for (int d = 0; d < 3; ++d) {
                        b.lo[d] = std::min(b.lo[d], c[d]);
                        b.hi[d] = std::max(b.hi[d], c[d]);
                    }
                }
                return b;
            },
            [](SiteBounds a, const SiteBounds& b) {
                for (int d = 0; d < 3; ++d) {
                    a.lo[d] = std::min(a.lo[d], b.lo[d]);
                    a.hi[d] = std::max(a.hi[d], b.hi[d]);
                }
                return a;
            });
    }
};

// Two different sites a and b may have indistinguishable squared distances
// in double. If the walk stays at a, it can miss a much closer successor
// reachable only through b. For nearly coincident Delaunay neighbors, let
// either site see the later branches of both. No coordinate, ID or rank is
// changed. The radius selects extra edges only, never equal distances.
struct NearSites {
    using Id = std::uint32_t;
    struct Saved { Id site, first, end; };
    std::vector<Saved> saved;
    bool empty() const { return saved.empty(); }

    // The unaugmented lists are still present for exporting the original DAG.
    template<class Node>
    Node original(Id site, Node node) const {
        if (!saved.empty()) {
            const auto it = std::lower_bound(saved.begin(), saved.end(), site,
                [](const Saved& s, Id i) { return s.site < i; });
            if (it != saved.end() && it->site == site) {
                node.firstChild = it->first;
                node.endChild = it->end;
            }
        }
        return node;
    }

    template<class Nodes, class Edges>
    void protect(Nodes& nodes, Edges& children, const std::vector<Id>& rank, const SiteBounds& box) {
        if (nodes.size() < 3) return;
        double span = 0;
        for (int d = 0; d < 3; ++d) span = std::max(span, box.hi[d] - box.lo[d]);
        const double radius = (128 * std::numeric_limits<double>::epsilon()) *
                              std::min(span, std::numeric_limits<double>::max());
        using Links = std::vector<std::pair<Id,Id>>;
        tbb::enumerable_thread_specific<Links> links;
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, nodes.size(), 2048), [&](const auto& r) {
            for (std::size_t i = r.begin(); i != r.end(); ++i) {
                const auto& a = nodes[i];
                for (Id e = a.firstChild; e != a.endChild; ++e) {
                    const Id j = children[e];
                    const auto& b = nodes[j];
                    if (std::abs(a.x - b.x) <= radius && std::abs(a.y - b.y) <= radius &&
                        std::abs(a.z - b.z) <= radius)
                        links.local().emplace_back(Id(i), j);
                }
            }
        });
        if (links.empty()) return;

        // Union only sites that participated in a short edge.
        const Id none = std::numeric_limits<Id>::max();
        std::vector<Id> parent(nodes.size(), none), members;
        auto find = [&](Id u) {
            if (parent[u] == none) {
                parent[u] = u;
                members.push_back(u);
            }
            while (parent[u] != u) {
                parent[u] = parent[parent[u]];
                u = parent[u];
            }
            return u;
        };
        for (const auto& local : links) {
            for (auto [a,b] : local) {
                a = find(a);
                b = find(b);
                if (a != b) parent[std::max(a,b)] = std::min(a,b);
            }
        }
        for (Id i : members) parent[i] = find(i);
        auto earlier = [&](Id a, Id b) { return rank.empty() ? a < b : rank[a] < rank[b]; };
        std::sort(members.begin(), members.end(), [&](Id a, Id b) {
            return parent[a] != parent[b] ? parent[a] < parent[b] : earlier(a,b);
        });
        // Append one unique sorted union per component, not one per member.
        // A node can only see the suffix strictly later than its commit.
        std::vector<Id> extra, list;
        for (std::size_t first = 0; first < members.size();) {
            std::size_t end = first;
            list.clear();
            do {
                const Id i = members[end++];
                const auto& a = nodes[i];
                list.push_back(i);
                list.insert(list.end(), children.begin() + a.firstChild, children.begin() + a.endChild);
            } while (end < members.size() && parent[members[end]] == parent[members[first]]);
            std::sort(list.begin(), list.end(), earlier);
            list.erase(std::unique(list.begin(), list.end()), list.end());
            // Leave room for the increment of a full 32-lane scan.
            const std::size_t base = children.size() + extra.size();
            if (base + list.size() - 1 > none - 32u)
                throw std::length_error("dpnn branch list exceeds 32-bit offsets");
            extra.insert(extra.end(), list.begin() + 1, list.end());
            std::size_t pos = 0;
            for (; first < end; ++first) {
                const Id i = members[first];
                while (list[pos] != i) ++pos;
                auto& a = nodes[i];
                saved.push_back({i, a.firstChild, a.endChild});
                a.firstChild = Id(base + pos);
                a.endChild = Id(base + list.size() - 1);
            }
        }
        std::sort(saved.begin(), saved.end(), [](Saved a, Saved b) { return a.site < b.site; });
        children.reserve(children.size() + extra.size());
        children.insert(children.end(), extra.begin(), extra.end());
    }
};
