// Included inside dpnn.cpp's anonymous namespace, with its kernel and TDS.
// The construction-only triangulation. CGAL provides both the initial
// triangulation (including lower-dimensional prefixes) and the geometrical
// predicates, including its symbolic perturbation on cospherical data.
// A full cell uses four site indices and four (neighbor, opposite face)
// references. Cavity replacement needs neither a reverse adjacency search
// nor an allocation for every replacement cell.
class CompactTriangulation : private Delaunay {
    using Id = std::uint32_t;
    static constexpr Id conflictFlag = Id(1) << 30;
    static constexpr Id outsideFlag = Id(1) << 31;
    static constexpr Id refMask = conflictFlag - 1;
    static constexpr Id slabBits = 14;
    static constexpr Id slabSize = Id(1) << slabBits;
    static constexpr Id maxSlabs = (conflictFlag >> 2) / slabSize;
    static constexpr Id noSite = std::numeric_limits<Id>::max();

    struct alignas(32) Site {
        Point_3 p;
        Id cell, owner;
    };
    struct alignas(32) Tet {
        Id v[4], adj[4];

        int infinity() const {
            if (((v[0] | v[1]) | (v[2] | v[3])) != noSite) return -1;
            if (v[0] == noSite) return 0;
            if (v[1] == noSite) return 1;
            if (v[2] == noSite) return 2;
            if (v[3] == noSite) return 3;
            return -1;
        }
    };
    std::unique_ptr<Site[]> sites;
    std::unique_ptr<std::unique_ptr<Tet[]>[]> slabs;
    std::atomic<Id> nextSlab{0};
    Tet& cell(Id id) const { return slabs[id >> slabBits][id & (slabSize - 1)]; }

    // The incident cell assigned after replacing a cavity.
    struct Parent {
        Id site, incident;
    };
    struct Worker {
        Id cursor = 0, end = 0, last = 0;
        std::vector<Id> held, removed, boundary, freeCells;
        std::vector<Parent> parents;
        RawVector<uint64_t> packets;
        std::vector<std::size_t> cuts;
        std::vector<Id> retry;
        Id across[64][64];
        struct Triangle {
            Tet* cell;
            Id x, y, z;
        };
        Triangle local[122];
        std::vector<std::pair<uint64_t, Id>> pairs;
        Id owner = 0;

        Worker() {
            held.reserve(64);
            removed.reserve(64);
            boundary.reserve(64);
            parents.reserve(64);
        }
    };

    struct TooManyCells {};
    Id allocate(Worker& w) {
        if (!w.freeCells.empty()) {
            const Id id = w.freeCells.back();
            w.freeCells.pop_back();
            return id;
        }
        if (w.cursor == w.end) {
            const Id slab = nextSlab.fetch_add(1, std::memory_order_relaxed);
            if (slab >= maxSlabs) throw TooManyCells{};
            slabs[slab].reset(new Tet[slabSize]);
            w.cursor = slab << slabBits;
            w.end = w.cursor + slabSize;
        }
        return w.cursor++;
    }

    // Coordinates are translated by q. The sign of this determinant is
    // the oriented in-sphere sign. Expanded, it has 72 signed products of
    // five differences, each of magnitude <= m^5, m the maximum norm of
    // the four vectors. Fewer than 24 roundings occur on each monomial's
    // path to f. With 53-bit arithmetic 72*gamma(24) < 2e-13, leaving
    // margin in 1e-12*m^5 for rounding the bound itself. Compare squares
    // to avoid sqrt. Outside this scale range or near zero, defer to CGAL.
#if defined(_MSC_VER)
#define DPNN_DT_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define DPNN_DT_INLINE inline __attribute__((always_inline))
#else
#define DPNN_DT_INLINE inline
#endif
    static DPNN_DT_INLINE int sphereFilter(const Point_3& a, const Point_3& b, const Point_3& c,
                                           const Point_3& d, const Point_3& q) {
        const double ax = a.x() - q.x(), ay = a.y() - q.y(), az = a.z() - q.z();
        const double bx = b.x() - q.x(), by = b.y() - q.y(), bz = b.z() - q.z();
        const double cx = c.x() - q.x(), cy = c.y() - q.y(), cz = c.z() - q.z();
        const double dx = d.x() - q.x(), dy = d.y() - q.y(), dz = d.z() - q.z();
        const double aa = ax * ax + ay * ay + az * az, bb = bx * bx + by * by + bz * bz;
        const double cc = cx * cx + cy * cy + cz * cz, dd = dx * dx + dy * dy + dz * dz;
        const double m2 = std::max(std::max(aa, bb), std::max(cc, dd));
        if (!(m2 > 1.e-45 && m2 < 1.e45)) return 0;
        const double m4 = m2 * m2;
        const double ab = ax * by - ay * bx, ac = ax * cy - ay * cx, ad = ax * dy - ay * dx;
        const double bc = bx * cy - by * cx, bd = bx * dy - by * dx, cd = cx * dy - cy * dx;
        // Expand into six products of complementary 2-by-2 minors.
        const double azb = aa * bz - az * bb, azc = aa * cz - az * cc, azd = aa * dz - az * dd;
        const double bzc = bb * cz - bz * cc, bzd = bb * dz - bz * dd, czd = cc * dz - cz * dd;
        const double f = (ab * czd + cd * azb) - (ac * bzd + bd * azc) + (ad * bzc + bc * azd);
        if (f * f > (m4 * m4) * (1.e-24 * m2)) return f > 0 ? 1 : -1;
        return 0;
    }

    DPNN_DT_INLINE bool conflict(const Tet& t, const Point_3& q) const {
        const int inf = t.infinity();
        if (inf >= 0) {
            const Point_3& a = sites[t.v[vertex_triple_index(inf, 0)]].p;
            const Point_3& b = sites[t.v[vertex_triple_index(inf, 1)]].p;
            const Point_3& c = sites[t.v[vertex_triple_index(inf, 2)]].p;
            const auto o = orientation(a, b, c, q);
            return o == CGAL::POSITIVE ||
                   (o == CGAL::COPLANAR &&
                    coplanar_side_of_bounded_circle(a, b, c, q, true) == CGAL::ON_BOUNDED_SIDE);
        }
        const auto& a = sites[t.v[0]].p;
        const auto& b = sites[t.v[1]].p;
        const auto& c = sites[t.v[2]].p;
        const auto& d = sites[t.v[3]].p;
        const int sign = sphereFilter(a, b, c, d, q);
        if (sign != 0) return sign > 0;
        return side_of_oriented_sphere(a, b, c, d, q, true) == CGAL::ON_POSITIVE_SIDE;
    }

#undef DPNN_DT_INLINE

    // All mutable data for a vertex is protected until its owner's release.
    // Holding one vertex protects a cell's four vertex IDs. Holding the three
    // vertices of a facet also protects the neighbor across that facet.
    // The infinite vertex has no state and needs no global hull lock.
    bool lockVertex(Worker& w, Id u) {
        if (u == noSite) return true;
        std::atomic_ref<Id> owner(sites[u].owner);
        Id other = owner.load(std::memory_order_relaxed);
        if (other == w.owner) return true;
        if (other != 0 || !owner.compare_exchange_strong(other, w.owner, std::memory_order_acquire,
                                                         std::memory_order_relaxed))
            return false;
        w.held.push_back(u);
        return true;
    }

    void unlock(Worker& w) {
        for (const Id i : w.held) std::atomic_ref<Id>(sites[i].owner).store(0, std::memory_order_release);
        w.held.clear();
    }

    // An arbitrary tetrahedron whose circumsphere contains q suffices as a
    // flood-fill seed. A visibility walk finds one even for a remote hint.
    bool locateConflict(Worker& w, Id hint, const Point_3& q, Id& id) {
        if (!lockVertex(w, hint)) return false;
        id = sites[hint].cell;
        for (const Id u : cell(id).v)
            if (!lockVertex(w, u)) return false;
        int previous = -1;
        for (;;) {
            const Tet& t = cell(id);
            if (conflict(t, q)) return true;
            int side = t.infinity();
            if (side < 0) {
                for (int i = 0; i < 4; ++i) {
                    if (i == previous) continue;
                    const Point_3& a = sites[t.v[vertex_triple_index(i, 0)]].p;
                    const Point_3& b = sites[t.v[vertex_triple_index(i, 1)]].p;
                    const Point_3& c = sites[t.v[vertex_triple_index(i, 2)]].p;
                    if (orientation(a, b, c, q) == CGAL::NEGATIVE) {
                        side = i;
                        break;
                    }
                }
                if (side < 0) throw std::logic_error("Delaunay conflict seed is missing");
            }
            const Id face = t.adj[side];
            id = face >> 2;
            previous = int(face & 3u);
            if (!lockVertex(w, cell(id).v[previous])) return false;
        }
    }

    // For each cavity cell, all four vertices are already locked. Each
    // neighbor shares a facet with this cell. When it also conflicts we
    // only need to acquire its fourth vertex.
    bool cavity(Worker& w, Id seed, const Point_3& q) {
        w.removed.clear();
        w.boundary.clear();
        w.removed.push_back(seed);
        cell(seed).adj[0] |= conflictFlag;
        for (std::size_t i = 0; i < w.removed.size(); ++i) {
            const Tet& t = cell(w.removed[i]);
            // Every facet of the next queued cell is already locked.
            // Start fetching its adjacent cells while processing this one.
            if (i + 1 < w.removed.size()) {
                const Tet& next = cell(w.removed[i + 1]);
                for (const Id r : next.adj) {
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(&cell((r & refMask) >> 2));
#elif defined(_M_X64) || defined(_M_IX86)
                    _mm_prefetch(reinterpret_cast<const char*>(&cell((r & refMask) >> 2)), _MM_HINT_T0);
#endif
                }
            }
            for (const Id ref : t.adj) {
                const Id face = ref & refMask;
                const Id id = face >> 2;
                Tet& n = cell(id);
                const Id tag = n.adj[0] & ~refMask;
                if (tag == conflictFlag) continue;
                if (tag == 0) {
                    if (conflict(n, q)) {
                        if (!lockVertex(w, n.v[face & 3])) {
                            for (const Id r : w.removed) cell(r).adj[0] &= refMask;
                            for (const Id b : w.boundary) cell(b >> 2).adj[0] &= refMask;
                            return false;
                        }
                        n.adj[0] |= conflictFlag;
                        w.removed.push_back(id);
                        continue;
                    }
                    n.adj[0] |= outsideFlag;
                }
                w.boundary.push_back(face);
            }
        }
        return true;
    }

    // While replacing the cavity all of its old vertices are locked. The
    // incident-cell field can temporarily hold a local vertex index. Every
    // old vertex of an unweighted cavity lies on its boundary.
    Id slot(Worker& w, Id u, Id incident) {
        if (u == noSite) return 0;
        Id& index = sites[u].cell;
        if ((index & outsideFlag) == 0) {
            w.parents.push_back({u, incident});
            index = outsideFlag | Id(w.parents.size());
        }
        return index & ~outsideFlag;
    }

    template <bool tiny> void cone(Worker& w, Id q) {
        const Id nf = Id(w.boundary.size());
        w.parents.clear();
        if constexpr (!tiny) w.pairs.clear();
        if (w.removed.size() > nf) {
            w.freeCells.insert(w.freeCells.end(), w.removed.begin() + nf, w.removed.end());
            w.removed.resize(nf);
        }
        while (w.removed.size() < nf) w.removed.push_back(allocate(w));
        auto attach = [&](Id a, Id b, Id face) {
            if constexpr (tiny)
                w.across[a][b] = face;
            else
                w.pairs.emplace_back((uint64_t(std::min(a, b)) << 32) | std::max(a, b), face);
        };
        for (Id i = 0; i < nf; ++i) {
            const Id ext = w.boundary[i];
            Tet& outer = cell(ext >> 2);
            const Id opp = ext & 3;
            const Id id = w.removed[i];
            Tet& t = cell(id);
            const Id a = outer.v[vertex_triple_index(opp, 1)];
            const Id b = outer.v[vertex_triple_index(opp, 0)];
            const Id c = outer.v[vertex_triple_index(opp, 2)];
            t.v[0] = a;
            t.v[1] = b;
            t.v[2] = c;
            t.v[3] = q;
            t.adj[3] = ext;
            outer.adj[0] &= refMask;
            outer.adj[opp] = id * 4 + 3;
            const Id x = slot(w, a, id), y = slot(w, b, id), z = slot(w, c, id);
            if constexpr (tiny) w.local[i] = {&t, x, y, z};
            attach(y, z, id * 4);
            attach(z, x, id * 4 + 1);
            attach(x, y, id * 4 + 2);
        }
        if constexpr (tiny) {
            for (Id i = 0; i < nf; ++i) {
                const auto& a = w.local[i];
                a.cell->adj[0] = w.across[a.z][a.y];
                a.cell->adj[1] = w.across[a.x][a.z];
                a.cell->adj[2] = w.across[a.y][a.x];
            }
        } else {
            std::sort(w.pairs.begin(), w.pairs.end());
            for (std::size_t i = 0; i < w.pairs.size(); i += 2) {
                if (i + 1 == w.pairs.size() || w.pairs[i].first != w.pairs[i + 1].first)
                    throw std::logic_error("Delaunay cavity boundary is open");
                const Id a = w.pairs[i].second, b = w.pairs[i + 1].second;
                cell(a >> 2).adj[a & 3] = b;
                cell(b >> 2).adj[b & 3] = a;
            }
        }
        for (const auto& v : w.parents) sites[v.site].cell = v.incident;
        sites[q].cell = w.removed.back();
    }

    tbb::enumerable_thread_specific<Worker> workers;
    std::vector<Id> degree;
    std::atomic<Id> ownerId{0};
    alignas(64) std::atomic<Id> commits{0};

    Worker& worker(std::size_t reserve, Id initial) {
        Worker& w = workers.local();
        if (!w.owner) {
            w.owner = ownerId.fetch_add(1, std::memory_order_relaxed) + 1;
            w.last = initial;
            w.packets.reserve(reserve);
        }
        return w;
    }

    // At commit time each finite parent is exclusively locked. Numbering
    // its children here gives precisely their commit order, so no atomic
    // degree pass or child sort is needed. A packet holds a child and its
    // list of (parent, position in that parent's list) pairs.
    void record(Worker& w, Id child, std::vector<Id>& rank) {
        rank[child] = commits.fetch_add(1, std::memory_order_relaxed);
        const auto begin = w.packets.size();
        if (w.cuts.empty() || begin - w.cuts.back() >= 8192) w.cuts.push_back(begin);
        w.packets.resize(begin + 1 + w.parents.size());
        auto* out = w.packets.data() + begin;
        *out++ = (uint64_t(child) << 32) | Id(w.parents.size());
        for (const Parent& p : w.parents) *out++ = (uint64_t(p.site) << 32) | degree[p.site]++;
    }

    bool seed(const std::vector<Vec3>& pts, std::size_t& count, Worker& w, std::vector<Id>& rank) {
        Vertex_handle hint;
        std::vector<Vertex_handle> adjacent;
        for (Id i = 0; i < count; ++i) {
            const auto& p = pts[i];
            hint = Delaunay::insert(Point_3(p.x(), p.y(), p.z()), hint);
            hint->info() = i;
            adjacent.clear();
            finite_adjacent_vertices(hint, std::back_inserter(adjacent));
            w.parents.clear();
            for (auto v : adjacent) w.parents.push_back({Id(v->info()), 0});
            record(w, i, rank);
            // Keep the original 128-site coverage for a degenerate prefix.
            if (i + 1 == count && dimension() < 3) count = std::min<std::size_t>(128, pts.size());
        }
        if (dimension() != 3) return false;
        sites.reset(new Site[pts.size()]);
        slabs.reset(new std::unique_ptr<Tet[]>[maxSlabs]);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, pts.size(), 4096),
                          [&](const tbb::blocked_range<std::size_t>& r) {
                              for (std::size_t i = r.begin(); i < r.end(); ++i) {
                                  const auto& p = pts[i];
                                  sites[i].p = Point_3(p.x(), p.y(), p.z());
                                  sites[i].owner = 0;
                                  sites[i].cell = noSite;
                              }
                          });
        // The CGAL seed was inserted strictly in input (sigma) order.
        std::unordered_map<const void*, Id> table;
        for (auto c = all_cells_begin(); c != all_cells_end(); ++c) table.emplace(&*c, allocate(w));
        for (auto c = all_cells_begin(); c != all_cells_end(); ++c) {
            const Id id = table.at(&*c);
            Tet& t = cell(id);
            for (int j = 0; j < 4; ++j) {
                const auto v = c->vertex(j);
                const auto n = c->neighbor(j);
                const Id u = is_infinite(v) ? noSite : Id(v->info());
                if (u != noSite) sites[u].cell = id;
                t.v[j] = u;
                t.adj[j] = table.at(&*n) * 4 + Id(n->index(c));
            }
        }
        return true;
    }

    bool attempt(Worker& w, Id q, Id hint, std::vector<Id>& rank) {
        // Both starts are committed. Only immutable positions are needed
        // before taking the first lock. A rounded tie changes only the walk.
        const auto& p = sites[q].p;
        auto distance = [&](const Point_3& a) {
            const double x = p.x() - a.x(), y = p.y() - a.y(), z = p.z() - a.z();
            return x * x + y * y + z * z;
        };
        if (distance(sites[w.last].p) < distance(sites[hint].p)) hint = w.last;
        Id first;
        if (!locateConflict(w, hint, p, first) || !cavity(w, first, p)) {
            unlock(w);
            return false;
        }
        // The boundary is a triangulated sphere. V = F/2+2, and local
        // index zero is reserved for the infinite vertex.
        if (w.boundary.size() <= 122)
            cone<true>(w, q);
        else
            cone<false>(w, q);
        record(w, q, rank);
        unlock(w);
        w.last = q;
        return true;
    }

    void level(const std::vector<Vec3>& pts, std::size_t first, std::size_t last, int threads,
               unsigned depth, std::size_t reserve, std::vector<Id>& rank) {
        // Each group of four Hilbert-ordered samples sends one site to
        // the previous level. Its three siblings are contiguous here.
        // Follow that site's sampling path to its committed index. For a
        // partial final group use the last complete group's representative.
        auto hint = [&](std::size_t i) {
            if (last < 64) return Id(0);
            const Id previous = Id(last / 4);
            const Id group = std::min(previous - 1, (Id(i) - previous) / 3);
            return stratifiedPosition(group, previous, depth + 1);
        };

        const std::size_t wave = std::clamp<std::size_t>(pts.size() / 16, 65536, 1048576);
        const std::size_t block = std::max<std::size_t>(32, std::min(wave, last - first) / (8 * threads));
        const std::size_t blocks = (last - first + block - 1) / block;
        const std::size_t lanes = std::min(
            blocks, std::clamp<std::size_t>(std::size_t(.4 * std::sqrt(double(first))), 1, threads));
        const std::size_t span = blocks / lanes, extra = blocks % lanes;
        std::atomic<std::size_t> next{0};
        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, lanes, 1),
            [&](const auto&) {
                Worker& w = worker(reserve, Id(first - 1));
                auto retry = [&] {
                    std::size_t count = 0;
                    for (const Id i : w.retry)
                        if (!attempt(w, i, hint(i), rank)) w.retry[count++] = i;
                    w.retry.resize(count);
                };
                for (;;) {
                    const std::size_t n = next.fetch_add(1, std::memory_order_relaxed);
                    if (n >= blocks) break;
                    // Interleave widely separated runs, preserving locality
                    // within each block and the fence between BRIO levels.
                    const std::size_t b = (n % lanes) * span + std::min(n % lanes, extra) + n / lanes;
                    const auto begin = first + b * block, end = std::min(last, begin + block);
                    for (std::size_t i = begin; i < end; ++i)
                        if (!attempt(w, Id(i), hint(i), rank)) w.retry.push_back(Id(i));
                    if (!w.retry.empty()) retry();
                }
                if (!w.retry.empty()) retry();
            },
            tbb::simple_partitioner());
        // Finish stragglers without contention. No thread waits for a lock.
        for (auto& w : workers) {
            for (const Id i : w.retry)
                if (!attempt(w, i, hint(i), rank))
                    throw std::logic_error("compact Delaunay retained a vertex lock");
            w.retry.clear();
        }
    }

    void assemble(RawVector<Id>& children, InsertionStars& stars) {
        std::vector<std::pair<const uint64_t*, const uint64_t*>> spans;
        std::size_t edges = 0;
        for (const Worker& w : workers) {
            edges += w.packets.size();
            for (std::size_t i = 0; i < w.cuts.size(); ++i) {
                const auto end = i + 1 == w.cuts.size() ? w.packets.size() : w.cuts[i + 1];
                spans.emplace_back(w.packets.data() + w.cuts[i], w.packets.data() + end);
            }
        }
        const std::size_t n = degree.size() - 1;
        if (commits.load(std::memory_order_relaxed) != n)
            throw std::logic_error("compact Delaunay left points uncommitted");
        edges -= n;
        if (edges > std::numeric_limits<Id>::max()) throw std::length_error("dpnn DAG has too many edges");
        Id offset = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const Id count = degree[i];
            degree[i] = offset;
            offset += count;
        }
        if (offset != edges) throw std::logic_error("DAG degree mismatch");
        degree[n] = offset;
        children.resize(edges);
        if (stars.collect) stars.packets.resize(n);
        tbb::parallel_for(std::size_t(0), spans.size(), [&](std::size_t s) {
            const uint64_t* e = spans[s].first;
            while (e != spans[s].second) {
                const uint64_t packet = *e++;
                const Id child = Id(packet >> 32);
                if (stars.collect) stars.packets[child] = e - 1;
                const uint64_t* end = e + Id(packet);
                for (; e != end; ++e) children[degree[Id(*e >> 32)] + Id(*e)] = child;
            }
        });
        if (stars.collect) {
            // Moving the owning vectors keeps the packet pointers valid.
            stars.storage.reserve(workers.size());
            for (Worker& w : workers) stars.storage.emplace_back(std::move(w.packets));
        }
    }

public:
    static bool enabled(std::size_t n) {
        return n >= 1024 && n <= (std::size_t(1) << 25);
    }

    bool build(const std::vector<Vec3>& pts, const std::vector<std::size_t>& bounds, int threads,
               std::vector<Id>& rank, std::vector<Id>& firstChild, RawVector<Id>& children,
               InsertionStars& stars) {
        const std::size_t n = pts.size();
        std::size_t prefix = 32;
        if (n < prefix || bounds.size() < 2 || bounds.front() != 0 || bounds.back() != n) return false;
        // Each lookup must point into a level that has already committed.
        for (std::size_t l = 1; l < bounds.size(); ++l)
            if (bounds[l - 1] != (bounds[l] >= 64 ? bounds[l] / 4 : 0)) return false;
        const auto reserve = (n / std::size_t(threads) + 1) * 20;
        degree.resize(n + 1);
        rank.resize(n);
        Worker& w = worker(reserve, Id(prefix - 1));
        if (!seed(pts, prefix, w, rank)) return false;
        try {
            for (std::size_t l = 0; l + 1 < bounds.size(); ++l) {
                const auto first = std::max(bounds[l], prefix), last = bounds[l + 1];
                if (first < last)
                    level(pts, first, last, threads, unsigned(bounds.size() - 2 - l), reserve, rank);
            }
        } catch (const TooManyCells&) {
            // Extremely high-complexity inputs can exceed the packed
            // address space. The caller can still use the CGAL builder.
            return false;
        }
        assemble(children, stars);
        firstChild = std::move(degree);
        return true;
    }
};
