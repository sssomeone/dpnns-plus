// Delaunay-based exact nearest-neighbor search in 3D: implementation.
// Public API: include/dpnn/dpnn.hpp
//
//  * Preprocessing inserts the points into a Delaunay triangulation in a
//    BRIO order (Hilbert order inside each level). When a
//    point is inserted, it becomes a successor of every earlier point it is
//    adjacent to; these successor lists form the successor DAG of DP-NNS.
//    The insertion runs in parallel one level at a time: the levels keep
//    their order, the points of a level are inserted concurrently.
//  * A uniform start grid stores, per cell, a node that lies on the walk of
//    every query in the cell, so that a nearest-neighbor query skips the
//    beginning of its walk.  It also stores where the scan of that node's
//    successor list may begin: the successors before it are closer to no
//    point of the cell.
//  * Batches of queries are processed in Morton order for cache locality.
#include "dpnn/dpnn.hpp"

#if defined(__AVX2__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>
#include <CGAL/Delaunay_triangulation_cell_base_3.h>
#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Spatial_sort_traits_adapter_3.h>
#include <CGAL/spatial_sort.h>
#include <CGAL/Bbox_3.h>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/global_control.h>
#include <tbb/info.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>
#include <tbb/parallel_reduce.h>
#include <tbb/parallel_sort.h>
#include <tbb/task_arena.h>

namespace {

using dpnn::GridOptions;

// Filtered exact predicates: with inexact orientation and in-sphere tests the
// insertion can loop forever on point sets with many cospherical points.
using K       = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point_3 = K::Point_3;
using Vb      = CGAL::Triangulation_vertex_base_with_info_3<unsigned, K>;
using Cb      = CGAL::Delaunay_triangulation_cell_base_3<K>;
using Tds     = CGAL::Triangulation_data_structure_3<Vb, Cb, CGAL::Parallel_tag>;

// vector::resize value-initializes every element, a long serial memset for
// arrays that are about to be overwritten in parallel.  This allocator
// default-initializes instead, which leaves trivial types untouched.
template <class T>
struct DefaultInitAllocator : std::allocator<T> {
    using std::allocator<T>::allocator;
    template <class U> struct rebind { using other = DefaultInitAllocator<U>; };
    template <class U>
    void construct(U* p) noexcept(std::is_nothrow_default_constructible_v<U>) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};
template <class T> using RawVector = std::vector<T, DefaultInitAllocator<T>>;

// Locks of the parallel insertion, one per triangulation vertex.  CGAL hands
// the lock structure a reference to the point of a vertex, whose address is
// fixed for the lifetime of the vertex, so hashing that address gives each
// vertex its own lock word (a table of 2^bits words).  The priority rule is
// that of CGAL's Spatial_lock_grid_3<Tag_priority_blocking>: a thread waits
// for a lower-priority holder and backs off from a higher-priority one, so
// waits never form a cycle.  A word stores the id of the holding thread.
class VertexLocks {
public:
    VertexLocks(const CGAL::Bbox_3& bbox, int bits)
        : bbox_(bbox), bits_(bits),
          words_(static_cast<std::atomic<uint32_t>*>(
              std::calloc(std::size_t(1) << bits, sizeof(std::atomic<uint32_t>)))) {
        if (!words_) throw std::bad_alloc();
    }
    ~VertexLocks() { std::free(words_); }
    VertexLocks(const VertexLocks&) = delete;
    VertexLocks& operator=(const VertexLocks&) = delete;

    const CGAL::Bbox_3& get_bbox() const { return bbox_; }

    template <typename P3>
    bool try_lock(const P3& p, int /*lock_radius*/ = 0) {
        const uint32_t word = index(p);
        State& me = state();
        uint32_t holder = words_[word].load(std::memory_order_relaxed);
        if (holder == me.id) return true;
        for (;;) {
            if (holder == 0) {
                if (words_[word].compare_exchange_weak(holder, me.id, std::memory_order_acquire,
                                                       std::memory_order_relaxed)) {
                    me.locked.push_back(word);
                    return true;
                }
                continue;                       // holder now holds the new owner
            }
            if (holder > me.id) return false;  // higher priority: back off
            std::this_thread::yield();          // lower priority: it will release soon
            holder = words_[word].load(std::memory_order_relaxed);
        }
    }

    template <typename P3>
    bool is_locked_by_this_thread(const P3& p) {
        return words_[index(p)].load(std::memory_order_relaxed) == state().id;
    }

    void unlock_all_points_locked_by_this_thread() {
        State& me = state();
        for (const uint32_t word : me.locked) words_[word].store(0, std::memory_order_release);
        me.locked.clear();
    }

    template <typename P3>
    void unlock_all_tls_locked_locations_but_one_point(const P3& p) {
        State& me = state();
        const uint32_t keep = index(p);
        bool kept = false;
        for (const uint32_t word : me.locked) {
            if (word == keep) { kept = true; continue; }
            words_[word].store(0, std::memory_order_release);
        }
        me.locked.clear();
        if (kept) me.locked.push_back(keep);
    }

private:
    struct State {
        const VertexLocks* owner = nullptr;
        uint32_t id = 0;
        std::vector<uint32_t> locked;
    };
    State& state() {
        thread_local State st;
        if (st.owner != this) {
            static std::atomic<uint32_t> next_id{0};
            st.owner = this;
            st.id = ++next_id;
            if (st.id == 0) st.id = ++next_id;
            st.locked.clear();
        }
        return st;
    }
    template <typename P3>
    uint32_t index(const P3& p) const {
        const uint64_t a = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(&p));
        return static_cast<uint32_t>((a * UINT64_C(0x9E3779B97F4A7C15)) >> (64 - bits_));
    }

    CGAL::Bbox_3 bbox_;
    int bits_;
    std::atomic<uint32_t>* words_;
};

using Delaunay = CGAL::Delaunay_triangulation_3<K, Tds, CGAL::Default, VertexLocks>;
using Vertex_handle = Delaunay::Vertex_handle;
using Cell_handle = Delaunay::Cell_handle;

struct Vec3 {
    double X = 0, Y = 0, Z = 0;
    Vec3() = default;
    Vec3(double x, double y, double z) : X(x), Y(y), Z(z) {}
    double x() const { return X; }
    double y() const { return Y; }
    double z() const { return Z; }
};

// Borrow the input only while the constructor copies it into the points
// used by the spatial sort. The vector and flat-array APIs each retain their
// own element type and bounds.
struct BuildInput {
    const dpnn::Point* points;
    const double* xyz;
    std::size_t count;

    explicit BuildInput(const std::vector<dpnn::Point>& p)
        : points(p.data()), xyz(nullptr), count(p.size()) {}
    BuildInput(const double* p, std::size_t n)
        : points(nullptr), xyz(p), count(n) {
        if (!p && n) throw std::invalid_argument("dpnn: null point array");
    }

    const double* operator[](std::size_t i) const noexcept {
        return points ? points[i].data() : xyz + 3 * i;
    }
};

uint64_t mix64(uint64_t value) noexcept {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

uint64_t point_fingerprint(double x, double y, double z) noexcept {
    // +0.0 and -0.0 are the same point.
    const uint64_t bx = (x == 0.0) ? 0 : std::bit_cast<uint64_t>(x);
    const uint64_t by = (y == 0.0) ? 0 : std::bit_cast<uint64_t>(y);
    const uint64_t bz = (z == 0.0) ? 0 : std::bit_cast<uint64_t>(z);
    return mix64(bx) ^ std::rotl(mix64(by), 21) ^ std::rotl(mix64(bz), 42);
}

using Point_with_info = std::pair<Point_3, unsigned>;
using Accessor        = CGAL::First_of_pair_property_map<Point_with_info>;
using Sort_traits_3   = CGAL::Spatial_sort_traits_adapter_3<K, Accessor>;

// The insertion order of CGAL::spatial_sort (BRIO with Hilbert order inside
// each level, median policy), computed with more parallelism.  CGAL shuffles
// the points serially, sorts the levels one after another and forks only at
// the first octant split.  This version replays the same shuffle on an index
// array and gathers in parallel, sorts the levels concurrently and forks the
// median recursion at every level above a cutoff.  The splits are the same
// nth_element calls on the same ranges, so the order is identical to CGAL's.
class ParallelSpatialSort {
public:
    using It = std::vector<Point_with_info>::iterator;

    static std::vector<uint32_t> permutation(std::size_t n) {
        // CGAL::cpp98::random_shuffle(begin, end, rng): swap i with rng(i + 1).
        std::vector<uint32_t> perm(n);
        for (std::size_t i = 0; i < n; ++i) perm[i] = static_cast<uint32_t>(i);
        {
            boost::rand48 random;
            boost::random_number_generator<boost::rand48, std::ptrdiff_t> rng(random);
            for (std::ptrdiff_t i = 1; i < static_cast<std::ptrdiff_t>(n); ++i)
                std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>(rng(i + 1))]);
        }
        return perm;
    }

    void operator()(std::vector<Point_with_info>& pts, std::vector<uint32_t> perm = {}) const {
        const std::size_t n = pts.size();
        if (n < 2) return;
        if (perm.size() != n) perm = permutation(n);
        std::vector<Point_with_info> shuffled(n);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n, 16384),
            [&](const tbb::blocked_range<std::size_t>& r) {
                for (std::size_t i = r.begin(); i != r.end(); ++i) shuffled[i] = pts[perm[i]];
            });
        pts.swap(shuffled);
        // Multiscale_sort(threshold 64, ratio 0.125): disjoint BRIO levels.
        std::vector<std::pair<It, It>> levels;
        It b = pts.begin(), e = pts.end();
        for (;;) {
            if (e - b >= kThreshold) {
                const It m = b + static_cast<std::ptrdiff_t>(double(e - b) * kRatio);
                levels.emplace_back(m, e);
                e = m;
            } else {
                levels.emplace_back(b, e);
                break;
            }
        }
        tbb::parallel_for(std::size_t(0), levels.size(), [&](std::size_t l) {
            sort<0, false, false, false>(levels[l].first, levels[l].second);
        });
    }

    static constexpr std::ptrdiff_t kThreshold = 64;
    static constexpr double kRatio = 0.125;

private:
    static constexpr std::ptrdiff_t kLimit = 8;          // CGAL's 3D threshold_hilbert
    static constexpr std::ptrdiff_t kFork = 1 << 13;

    template <int a, bool up>
    It split(It b, It e) const {
        return CGAL::internal::hilbert_split(b, e, CGAL::internal::Hilbert_cmp_3<Sort_traits_3, a, up>(k_));
    }

    template <int x, bool upx, bool upy, bool upz>
    void sort(It begin, It end) const {
        constexpr int y = (x + 1) % 3, z = (x + 2) % 3;
        if (end - begin <= kLimit) return;
        if (end - begin < kFork) {
            serial_.template recursive_sort<x, upx, upy, upz>(begin, end);
            return;
        }
        const It m0 = begin, m8 = end;
        const It m4 = split<x, upx>(m0, m8);
        It m2, m6;
        tbb::parallel_invoke([&] { m2 = split<y, upy>(m0, m4); },
                             [&] { m6 = split<y, !upy>(m4, m8); });
        It m1, m3, m5, m7;
        tbb::parallel_invoke([&] { m1 = split<z, upz>(m0, m2); },
                             [&] { m3 = split<z, !upz>(m2, m4); },
                             [&] { m5 = split<z, upz>(m4, m6); },
                             [&] { m7 = split<z, !upz>(m6, m8); });
        tbb::parallel_invoke([&] { sort<z, upz, upx, upy>(m0, m1); },
                             [&] { sort<y, upy, upz, upx>(m1, m2); },
                             [&] { sort<y, upy, upz, upx>(m2, m3); },
                             [&] { sort<x, upx, !upy, !upz>(m3, m4); },
                             [&] { sort<x, upx, !upy, !upz>(m4, m5); },
                             [&] { sort<y, !upy, upz, !upx>(m5, m6); },
                             [&] { sort<y, !upy, upz, !upx>(m6, m7); },
                             [&] { sort<z, !upz, !upx, upy>(m7, m8); });
    }

    Sort_traits_3 k_;
    CGAL::Hilbert_sort_median_3<Sort_traits_3, CGAL::Sequential_tag> serial_{k_, kLimit};
};

// Boundaries of the BRIO levels of the insertion order of n points, from 0 to
// n: level l spans [bounds[l], bounds[l + 1]).  Same recursion as above.
std::vector<std::size_t> brio_level_bounds(std::size_t n) {
    std::vector<std::size_t> bounds{n};
    for (std::size_t e = n; e >= std::size_t(ParallelSpatialSort::kThreshold);) {
        e = static_cast<std::size_t>(double(e) * ParallelSpatialSort::kRatio);
        bounds.push_back(e);
    }
    if (bounds.back() != 0) bounds.push_back(0);
    std::reverse(bounds.begin(), bounds.end());
    return bounds;
}

uint64_t morton_expand21(uint64_t v) noexcept {
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8)  & 0x100f00f00f00f00fULL;
    v = (v | v << 4)  & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2)  & 0x1249249249249249ULL;
    return v;
}

// On a multi-socket machine the build runs on the first NUMA node.
int auto_numa_node() {
    const std::vector<tbb::numa_node_id> nodes = tbb::info::numa_nodes();
    return nodes.size() > 1 ? nodes.front() : tbb::task_arena::automatic;
}

// Below a few thousand points the fixed costs of the parallel insertion
// exceed the insertion itself; cap the number of workers by the size.
int threads_for_size(std::size_t n) {
    return static_cast<int>(std::min<std::size_t>(n / 512, 1024));
}

// Incremental Delaunay insertion stops scaling before all cores of a large
// machine are useful because of lock contention.
// Earlier oneTBB releases only expose the NUMA overload by default.
// Core placement is a hint, independent of insertion and query semantics.
template<class Constraints>
void preferPhysicalCores(Constraints& c) {
    if constexpr (requires { c.set_max_threads_per_core(1); })
        c.set_max_threads_per_core(1);
}

template<class Constraints>
int availableConcurrency(const Constraints& c) {
    if constexpr (requires { tbb::info::default_concurrency(c); })
        return tbb::info::default_concurrency(c);
    else
        return tbb::info::default_concurrency(c.numa_id);
}

int auto_build_threads(int numa_id, bool big_build) {
    tbb::task_arena::constraints constraints;
    preferPhysicalCores(constraints);
    if (numa_id != tbb::task_arena::automatic) constraints.set_numa_id(numa_id);
    const int available = std::max(1, availableConcurrency(constraints));
    if (big_build && available >= 64) return 64;
    if (available >= 32) return 32;
    if (available >= 16) return 16;
    if (available >= 8)  return 8;
    return available;
}

// A node of the successor DAG: its point and the range of its successors in
// the flat successor array, which lists them in increasing insertion rank.
struct alignas(32) Node {
    double x, y, z;
    uint32_t firstChild, endChild;
};

inline double sqDist(double ax, double ay, double az, double bx, double by, double bz) noexcept {
    return (ax - bx) * (ax - bx) + (ay - by) * (ay - by) + (az - bz) * (az - bz);
}

// Temporary view of the incoming edges at the instant each site was
// inserted. The grid builder borrows the original per-worker packets
// without constructing a second CSR. Their buffers move here before the
// triangulation is released, and die when the constructor returns.
struct InsertionStars {
    bool collect = false;
    RawVector<const std::uint64_t*> packets;
    std::vector<RawVector<std::uint64_t>> storage;
};
#include "spatial_order.hpp"
#include "compact_delaunay.hpp"

// ============================================================================
// The index: successor DAG, start grid and queries.  Node indices follow the
// insertion order sigma (BRIO); `rank` is the order in which the insertions
// committed, which defines the direction of the successor edges.
// ============================================================================
class DpnnCore {
public:
    DpnnCore(BuildInput input, int threads, const GridOptions& grid) {
        const std::size_t N = input.count;
        if (N > std::numeric_limits<uint32_t>::max())
            throw std::length_error("dpnn supports at most UINT32_MAX points");
        const int size_cap = threads_for_size(N);
        const bool serial = threads == 1 || size_cap < 2;
        // Builds of millions of points gain more from a second socket than
        // they lose to cross-node traffic; smaller builds stay on one node.
        const bool big_build = !serial && N >= 4000000;
        const int numa_id = (serial || big_build) ? tbb::task_arena::automatic : auto_numa_node();
        const int nthreads = serial ? 1 : std::min(
            size_cap, threads <= 0 ? auto_build_threads(numa_id, big_build) : threads);
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism,
                               static_cast<std::size_t>(std::max(1, nthreads)));

        std::jthread dt_reaper;
        InsertionStars stars;
        auto build = [&] {
            if (!serial && CompactTriangulation::enabled(N)) {
                std::vector<Vec3> sortedPts;
                std::vector<int> sortedIds;
                const auto levels = spatialOrder(input, sortedPts, sortedIds);
                stars.collect = grid.resolution > 0 || (grid.resolution == 0 && sortedPts.size() >= 8192);
                buildParallel(sortedPts, std::move(sortedIds), nthreads, dt_reaper, levels, stars);
                return;
            }
            std::vector<Point_with_info> pts(N);
            std::vector<uint64_t> fingerprints(N);
            std::atomic<bool> all_finite{true};
            auto fill_point = [&](std::size_t i) {
                const double* p = input[i];
                const double x = p[0], y = p[1], z = p[2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    all_finite.store(false, std::memory_order_relaxed);
                pts[i] = Point_with_info(Point_3(x, y, z), static_cast<unsigned>(i));
                fingerprints[i] = point_fingerprint(x, y, z);
            };
            if (serial) {
                for (std::size_t i = 0; i < N; ++i) fill_point(i);
            } else {
                tbb::parallel_for(tbb::blocked_range<std::size_t>(0, N),
                    [&](const tbb::blocked_range<std::size_t>& r) {
                        for (std::size_t i = r.begin(); i != r.end(); ++i) fill_point(i);
                    });
            }
            if (!all_finite.load(std::memory_order_relaxed))
                throw std::invalid_argument("dpnn input coordinates must be finite");

            // Duplicates: keep the occurrence with the smallest index.
            // The deterministic shuffle depends only on the point count.
            // Generate it while sorting fingerprints. If deduplication changes
            // the count the spatial sort will regenerate the correct permutation.
            std::vector<uint32_t> perm;
            if (serial) std::sort(fingerprints.begin(), fingerprints.end());
            else if (N >= 8192) {
                tbb::parallel_invoke(
                    [&] { perm = ParallelSpatialSort::permutation(N); },
                    [&] { tbb::parallel_sort(fingerprints.begin(), fingerprints.end()); });
            } else tbb::parallel_sort(fingerprints.begin(), fingerprints.end());
            const bool maybe_duplicates =
                std::adjacent_find(fingerprints.begin(), fingerprints.end()) != fingerprints.end();
            std::vector<uint64_t>().swap(fingerprints);
            if (maybe_duplicates) {
                auto lexicographic = [](const Point_with_info& a, const Point_with_info& b) {
                    if (a.first.x() != b.first.x()) return a.first.x() < b.first.x();
                    if (a.first.y() != b.first.y()) return a.first.y() < b.first.y();
                    if (a.first.z() != b.first.z()) return a.first.z() < b.first.z();
                    return a.second < b.second;
                };
                if (serial) std::sort(pts.begin(), pts.end(), lexicographic);
                else        tbb::parallel_sort(pts.begin(), pts.end(), lexicographic);
                auto same_point = [](const Point_with_info& a, const Point_with_info& b) {
                    return a.first.x() == b.first.x() && a.first.y() == b.first.y() &&
                           a.first.z() == b.first.z();
                };
                pts.erase(std::unique(pts.begin(), pts.end(), same_point), pts.end());
            }

            // Insertion order sigma: BRIO levels, Hilbert order inside each.
            if (serial) CGAL::spatial_sort(pts.begin(), pts.end(), Sort_traits_3());
            else        ParallelSpatialSort()(pts, std::move(perm));

            const std::size_t n = pts.size();
            std::vector<Vec3> sortedPts(n);
            std::vector<int> sortedIds(n);
            tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n, 16384),
                [&](const tbb::blocked_range<std::size_t>& r) {
                    for (std::size_t i = r.begin(); i != r.end(); ++i) {
                        sortedPts[i] = Vec3(pts[i].first.x(), pts[i].first.y(), pts[i].first.z());
                        sortedIds[i] = static_cast<int>(pts[i].second);
                    }
                });
            std::vector<Point_with_info>().swap(pts);
            if (serial) buildSerial(sortedPts, std::move(sortedIds));
            else        buildParallel(sortedPts, std::move(sortedIds), nthreads, dt_reaper, brio_level_bounds(n), stars);
        };

        if (serial) {
            build();
        } else {
            tbb::task_arena::constraints constraints;
            constraints.set_max_concurrency(nthreads);
            preferPhysicalCores(constraints);
            if (numa_id != tbb::task_arena::automatic) constraints.set_numa_id(numa_id);
            tbb::task_arena arena(constraints);
            arena.execute(build);
        }
        buildStartGrid(grid, stars);
        if (dt_reaper.joinable()) dt_reaper.join();
    }

    std::size_t size() const { return nodes.size(); }

    // ---- nearest neighbor ----

    uint32_t nearest(const Vec3& p) const { return static_cast<uint32_t>(ids[walk(p)]); }

    // Batch of Q queries (xyz triples); result[i] answers query i.
    void nearestBatch(const dpnn::Point* xyz, std::size_t Q, bool parallel, uint32_t* result) const {
        if (Q == 0) return;
        if (Q >= 8192 && Q <= kNoNode &&
            (((packedGrid || !gridSkip.empty()) && gridStart.size() <= kNoNode) ||
             (!gridPairs.empty() && gridPairs.size() <= kNoNode))) {
            gridBatch(xyz, Q, parallel, result);
            return;
        }
        thread_local std::vector<uint32_t> order_tls;   // the calling thread's, see queryOrder
        queryOrder(xyz, Q, parallel, order_tls);
        const std::vector<uint32_t>& order = order_tls;
        auto run = [&](std::size_t position) {
            const std::size_t qi = order[position];
            result[qi] = nearest(Vec3(xyz[qi][0], xyz[qi][1], xyz[qi][2]));
        };
        forBatch(Q, parallel, run);
    }

    // ---- k nearest neighbors ----

    // Exact Manifold k-NN for one query: `out` receives the k ids in
    // ascending distance.  The query descends the DAG greedily from the root
    // to the nearest neighbor, recording its path, then expands the r-th
    // nearest point found so far (adds all its successors) in round r, and
    // adds the nodes of the path, deepest first, as the expansion reaches
    // their rank.  The k-NN query starts at the root: its expansion revisits
    // the part of the walk that a start node of the grid would skip.
    void knnInto(const Vec3& p, std::size_t k, uint32_t* out) const {
        if (k == 1) { out[0] = nearest(p); return; }
        KnnScratch& scratch = knn_scratch_.local();
        scratch.prepare(nodes.size(), k);
        const uint32_t epoch = ++scratch.epoch;
        uint32_t* const stamp = scratch.stamp.data();
        double* const best_d = scratch.best_d.data();
        uint32_t* const best_n = scratch.best_n.data();
        std::size_t best_count = 0;
        const double px = p.x(), py = p.y(), pz = p.z();

        // Insert `node` into the window, sorted by distance.  Equal distances
        // keep their discovery order: a newcomer goes after every entry at its
        // distance, and once the window is full a candidate tied with the k-th
        // is not taken.  This keeps the traversal exact when distances tie: a
        // node tied with the one being expanded lands behind it and is still
        // expanded in a later round.
        auto add = [&](uint32_t node) {
            if (stamp[node] == epoch) return;
            stamp[node] = epoch;
            const Node& n = nodes[node];
            const double distance = sqDist(n.x, n.y, n.z, px, py, pz);
            if (best_count == k && distance >= best_d[k - 1]) return;
            std::size_t i = (best_count < k) ? best_count : k - 1;
            for (; i > 0; --i) {
                const double previous = best_d[i - 1];
                if (previous <= distance) break;
                best_d[i] = previous;
                best_n[i] = best_n[i - 1];
            }
            best_d[i] = distance;
            best_n[i] = node;
            if (best_count < k) ++best_count;
        };

        uint32_t current = root;
        double minimum = sqDist(nodes[current].x, nodes[current].y, nodes[current].z, px, py, pz);
        std::size_t path_count = 0;
        for (bool improved = true; improved;) {
            improved = false;
            if (path_count == scratch.path.size()) scratch.path.resize(2 * path_count);
            scratch.path[path_count++] = current;
            const Node& node = nodes[current];
            for (uint32_t edge = node.firstChild; edge < node.endChild; ++edge) {
                const uint32_t child = children[edge];
                const Node& c = nodes[child];
                const double distance = sqDist(c.x, c.y, c.z, px, py, pz);
                if (distance < minimum) {
                    minimum = distance;
                    current = child;
                    improved = true;
                    break;
                }
            }
        }

        const uint32_t* const path = scratch.path.data();
        add(path[path_count - 1]);
        std::ptrdiff_t path_pos = static_cast<std::ptrdiff_t>(path_count) - 2;
        for (std::size_t round = 1; round < k; ++round) {
            if (round > best_count)
                throw std::logic_error("Manifold k-NN candidate frontier became empty");
            const uint32_t selected = best_n[round - 1];
            while (path_pos >= 0 &&
                   rank[path[static_cast<std::size_t>(path_pos + 1)]] >= rank[selected]) {
                add(path[static_cast<std::size_t>(path_pos)]);
                --path_pos;
            }
            const Node& node = nodes[selected];
            for (uint32_t edge = node.firstChild; edge < node.endChild; ++edge)
                add(children[edge]);
        }
        if (best_count != k)
            throw std::logic_error("Manifold k-NN returned fewer than k candidates");
        for (std::size_t i = 0; i < k; ++i) out[i] = static_cast<uint32_t>(ids[best_n[i]]);
    }

    // Batch of Q queries; row i of `result` (k ids) answers query i.
    void knnBatch(const dpnn::Point* xyz, std::size_t Q, std::size_t k, bool parallel,
                  uint32_t* result) const {
        if (Q == 0 || k == 0) return;
        if (k == 1) {
            nearestBatch(xyz, Q, parallel, result);
            return;
        }
        thread_local std::vector<uint32_t> order_tls;
        queryOrder(xyz, Q, parallel, order_tls);
        const std::vector<uint32_t>& order = order_tls;
        auto run = [&](std::size_t position) {
            const std::size_t qi = order[position];
            knnInto(Vec3(xyz[qi][0], xyz[qi][1], xyz[qi][2]), k, result + qi * k);
        };
        forBatch(Q, parallel, run);
    }

private:
    RawVector<Node>       nodes;      // the DAG, indexed in insertion order sigma
    RawVector<uint32_t>   children;   // successor lists, each in increasing rank
    std::vector<int>      ids;        // node -> input index
    std::vector<uint32_t> rank;       // node -> commit rank
    uint32_t              root = 0;   // the node of rank 0

    // Per-thread k-NN scratch: an epoch-stamped membership array (cleared in
    // O(1) by bumping the epoch), the sorted top-k window and the greedy path.
    struct KnnScratch {
        std::vector<uint32_t> stamp;
        std::vector<double>   best_d;
        std::vector<uint32_t> best_n;
        std::vector<uint32_t> path;
        uint32_t              epoch = 0;

        void prepare(std::size_t node_count, std::size_t k) {
            if (stamp.size() != node_count) {
                stamp.assign(node_count, 0);
                epoch = 0;
            } else if (epoch == std::numeric_limits<uint32_t>::max()) {
                std::fill(stamp.begin(), stamp.end(), 0u);
                epoch = 0;
            }
            if (best_d.size() < k) { best_d.resize(k); best_n.resize(k); }
            if (path.size() < 64) path.resize(64);
        }
    };
    mutable tbb::enumerable_thread_specific<KnnScratch> knn_scratch_;

    // Runs fn(position) for every position of a batch, in chunks of queries
    // that are consecutive in Morton order.
    template <class Fn>
    static void forBatch(std::size_t Q, bool parallel, Fn&& fn) {
        if (!parallel) {
            for (std::size_t position = 0; position < Q; ++position) fn(position);
            return;
        }
        constexpr std::size_t kGrain = 256;
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, Q, kGrain),
            [&](const tbb::blocked_range<std::size_t>& r) {
                for (std::size_t position = r.begin(); position != r.end(); ++position) fn(position);
            }, tbb::simple_partitioner());
    }

    // Cache the exact start cell while computing a coarse Morton order. One
    // stable counting pass groups nearby walks. Only the visit order loses
    // precision: each query still starts at its own full-resolution grid entry.
    static constexpr uint32_t kNoNode = std::numeric_limits<uint32_t>::max();

    void gridBatch(const dpnn::Point* xyz, std::size_t count, bool parallel, uint32_t* result) const {
        constexpr std::size_t buckets = 4096;
        // Offset successive histograms by one cache line to avoid mapping
        // the same bucket in every block to the same L1 cache set.
        constexpr std::size_t stride = buckets + 16;
        struct Key { uint32_t cell, bucket; };
        struct Visit { uint32_t cell, query; };
        // Bind the caller's scratch explicitly so TBB workers share it.
        thread_local std::vector<Key> keyBuffer;
        thread_local std::vector<Visit> visitBuffer;
        thread_local std::vector<uint32_t> histogram;
        const std::size_t blocks = parallel ? std::min<std::size_t>(
            tbb::this_task_arena::max_concurrency(), count / 8192) : 1;
        const std::size_t blockSize = (count + blocks - 1) / blocks;
        keyBuffer.resize(count);
        visitBuffer.resize(count);
        histogram.assign(blocks * stride, 0);
        Key* keys = keyBuffer.data();
        Visit* order = visitBuffer.data();
        uint32_t* offsets = histogram.data();
        auto forBlocks = [&](auto body) {
            if (blocks == 1) body(0);
            else tbb::parallel_for(std::size_t(0), blocks, body, tbb::static_partitioner());
        };
        // The center half of the default grid covers the data box. Give it
        // all 16 Morton bins per axis and clamp only the visit order in the
        // margins. The full cell address and the descent stay unchanged.
        // A grid with 32-bit cell IDs has fewer than 2048 cells per axis.
        uint16_t digit[2048];
        constexpr uint16_t spread[] = {
            0, 1, 8, 9, 64, 65, 72, 73, 512, 513, 520, 521, 576, 577, 584, 585
        };
        for (int i = 0; i < gridRes; ++i)
            digit[i] = spread[std::clamp((32 * i + 16) / gridRes - 8, 0, 15)];
        forBlocks([&](std::size_t b) {
            uint32_t* h = offsets + b * stride;
            const std::size_t end = std::min(count, (b + 1) * blockSize);
            for (std::size_t i = b * blockSize; i < end; ++i) {
                const double* q = xyz[i].data();
                uint32_t bucket = 0;
                const auto cell = gridCell(q[0], q[1], q[2], &bucket, digit);
                keys[i] = {static_cast<uint32_t>(cell), bucket};  // -1 becomes kNoNode
                ++h[bucket];
            }
        });
        // Exclusive prefix in (bucket, block) order gives disjoint output
        // intervals even when several blocks hit the same bucket.
        uint32_t pos = 0;
        for (std::size_t d = 0; d < buckets; ++d) {
            for (std::size_t b = 0; b < blocks; ++b) {
                uint32_t& n = offsets[b * stride + d];
                const uint32_t size = n;
                n = pos;
                pos += size;
            }
        }
        forBlocks([&](std::size_t b) {
            uint32_t* h = offsets + b * stride;
            const std::size_t end = std::min(count, (b + 1) * blockSize);
            for (std::size_t i = b * blockSize; i < end; ++i)
                order[h[keys[i].bucket]++] = {keys[i].cell, static_cast<uint32_t>(i)};
        });
        auto walk = [&](const tbb::blocked_range<std::size_t>& r) {
            constexpr std::size_t tile = 192;
            alignas(64) BatchWalk slots[tile];
            for (std::size_t b = r.begin(); b < r.end(); b += tile) {
                const std::size_t n = std::min(tile, r.end() - b);
                // Separate independent grid lookups from the dependent node
                // loads. A point outside the grid starts at the root.
                if (packedGrid) {
                    uint32_t words[tile];
                    for (std::size_t j = 0; j < n; ++j) {
                        const uint32_t cell = order[b + j].cell;
                        words[j] = cell == kNoNode ? root : gridStart[cell];
                    }
                    for (std::size_t j = 0; j < n; ++j) {
                        const uint32_t qi = order[b + j].query, v = words[j] & pairMask;
                        const auto& q = xyz[qi];
                        const Node& s = nodes[v];
                        const double d = sqDist(s.x, s.y, s.z, q[0], q[1], q[2]);
                        const uint32_t edge = unpackEdge(words[j], s);
                        slots[j] = {q[0], q[1], q[2], d, v, edge, s.endChild, qi};
                        prefetchList(edge);
                    }
                } else if (!gridPairs.empty()) {
                    GridPair pairs[tile];
                    for (std::size_t j = 0; j < n; ++j) {
                        const uint32_t cell = order[b + j].cell;
                        pairs[j] = cell == kNoNode ? GridPair{root, root} : gridPairs[cell];
                    }
                    for (std::size_t j = 0; j < n; ++j) {
                        const uint32_t qi = order[b + j].query;
                        const auto& q = xyz[qi];
                        const WalkStart start = chooseStart(pairs[j], Vec3(q[0], q[1], q[2]));
                        slots[j] = {q[0], q[1], q[2], start.distance, start.node, start.edge, start.end, qi};
                        prefetchList(start.edge);
                    }
                } else {
                    uint32_t starts[tile], edges[tile];
                    for (std::size_t j = 0; j < n; ++j) {
                        const uint32_t cell = order[b + j].cell;
                        starts[j] = cell == kNoNode ? root : gridStart[cell];
                        edges[j] = cell == kNoNode ? nodes[root].firstChild : gridSkip[cell];
                    }
                    for (std::size_t j = 0; j < n; ++j) {
                        const uint32_t qi = order[b + j].query;
                        const auto& q = xyz[qi];
                        const Node& s = nodes[starts[j]];
                        const double d = sqDist(s.x, s.y, s.z, q[0], q[1], q[2]);
                        slots[j] = {q[0], q[1], q[2], d, starts[j], edges[j], s.endChild, qi};
                        prefetchList(edges[j]);
                    }
                }
#if defined(__AVX2__)
                runBatchWalks<true>(slots, n, result);
#else
                runBatchWalks<false>(slots, n, result);
#endif
            }
        };
        if (!parallel) walk(tbb::blocked_range<std::size_t>(0, count));
        else tbb::parallel_for(tbb::blocked_range<std::size_t>(0, count, 256), walk,
                               tbb::simple_partitioner());
    }

    // ------------------------------------------------------------------------
    // Query order.  The batch is sorted by 24-bit Morton codes (8 bits per
    // axis) over the box of the start grid (or the box of the batch without a
    // grid; queries outside the box are clamped to it), so that consecutive
    // queries walk the same part of the DAG.  The sort is a two-pass LSD radix
    // sort of the codes in four parallel phases: keys and first histogram,
    // first scatter, second histogram, second scatter.  The order only affects
    // locality, never results.  The scratch buffers belong to the calling
    // thread: a fresh multi-megabyte buffer per batch costs page faults that
    // exceed the sort itself.
    // ------------------------------------------------------------------------
    void queryOrder(const dpnn::Point* xyz, std::size_t Q, bool parallel,
                    std::vector<uint32_t>& order) const {
        order.resize(Q);
        if (Q < 2) {
            for (std::size_t i = 0; i < Q; ++i) order[i] = static_cast<uint32_t>(i);
            return;
        }
        double lo[3], scale[3];
        if (gridRes > 0) {
            for (int a = 0; a < 3; ++a) {
                lo[a] = gridLo[a];
                scale[a] = 256.0 / (gridStep[a] * gridRes);
            }
        } else {
            struct Box { double lo[3], hi[3]; };
            auto grow = [](Box b, const double* q) {
                for (int a = 0; a < 3; ++a) { b.lo[a] = std::min(b.lo[a], q[a]); b.hi[a] = std::max(b.hi[a], q[a]); }
                return b;
            };
            const Box first = {{xyz[0][0], xyz[0][1], xyz[0][2]}, {xyz[0][0], xyz[0][1], xyz[0][2]}};
            Box box = first;
            if (parallel) {
                box = tbb::parallel_reduce(tbb::blocked_range<std::size_t>(0, Q, 4096), first,
                    [&](const tbb::blocked_range<std::size_t>& r, Box b) {
                        for (std::size_t i = r.begin(); i != r.end(); ++i) b = grow(b, xyz[i].data());
                        return b;
                    },
                    [](Box a, const Box& b) {
                        for (int d = 0; d < 3; ++d) { a.lo[d] = std::min(a.lo[d], b.lo[d]); a.hi[d] = std::max(a.hi[d], b.hi[d]); }
                        return a;
                    });
            } else {
                for (std::size_t i = 0; i < Q; ++i) box = grow(box, xyz[i].data());
            }
            for (int a = 0; a < 3; ++a) {
                const double span = box.hi[a] - box.lo[a];
                lo[a] = box.lo[a];
                scale[a] = span > 0 ? 256.0 / span : 0.0;
            }
        }
        // The calling thread's buffers, bound to references that the parallel
        // lambdas capture (naming a thread_local inside a lambda run by a worker
        // would refer to the worker's own instance).
        thread_local std::vector<uint64_t> keys_tls, tmp_tls;
        thread_local std::vector<uint32_t> hist_tls, base_tls;
        std::vector<uint64_t>& keys = keys_tls;
        std::vector<uint64_t>& tmp = tmp_tls;
        std::vector<uint32_t>& hist = hist_tls;
        std::vector<uint32_t>& base = base_tls;
        keys.resize(Q);
        tmp.resize(Q);
        auto key_of = [&](std::size_t i) {
            uint64_t code = 0;
            for (int a = 0; a < 3; ++a) {
                const double t = (xyz[i][a] - lo[a]) * scale[a];
                const uint64_t c = t <= 0 ? 0 : t >= 255.0 ? 255 : static_cast<uint64_t>(t);
                code |= morton_expand21(c) << a;
            }
            return (code << 32) | static_cast<uint64_t>(i);
        };
        constexpr int kDigit = 12;
        constexpr std::size_t kBuckets = std::size_t(1) << kDigit;
        const std::size_t blocks = parallel
            ? std::max<std::size_t>(1, std::min<std::size_t>(
                  static_cast<std::size_t>(tbb::this_task_arena::max_concurrency()), Q / 4096))
            : 1;
        const std::size_t block_len = (Q + blocks - 1) / blocks;
        auto for_blocks = [&](auto&& fn) {
            if (blocks == 1) { fn(0); return; }
            tbb::parallel_for(std::size_t(0), blocks, fn, tbb::static_partitioner());
        };
        hist.assign(blocks * kBuckets, 0u);
        base.resize(kBuckets);
        // Exclusive prefix over (bucket, block), bucket-major.
        auto prefix = [&]() {
            std::fill(base.begin(), base.end(), 0u);
            for (std::size_t b = 0; b < blocks; ++b) {
                const uint32_t* h = hist.data() + b * kBuckets;
                for (std::size_t d = 0; d < kBuckets; ++d) base[d] += h[d];
            }
            uint32_t offset = 0;
            for (std::size_t d = 0; d < kBuckets; ++d) {
                const uint32_t c = base[d];
                base[d] = offset;
                offset += c;
            }
            for (std::size_t b = 0; b < blocks; ++b) {
                uint32_t* h = hist.data() + b * kBuckets;
                for (std::size_t d = 0; d < kBuckets; ++d) {
                    const uint32_t c = h[d];
                    h[d] = base[d];
                    base[d] += c;
                }
            }
        };
        const int shift0 = 32, shift1 = 32 + kDigit;
        for_blocks([&](std::size_t b) {          // keys and the first histogram
            uint32_t* h = hist.data() + b * kBuckets;
            for (std::size_t i = b * block_len, e = std::min(Q, i + block_len); i < e; ++i) {
                keys[i] = key_of(i);
                ++h[(keys[i] >> shift0) & (kBuckets - 1)];
            }
        });
        prefix();
        for_blocks([&](std::size_t b) {          // first scatter
            uint32_t* h = hist.data() + b * kBuckets;
            for (std::size_t i = b * block_len, e = std::min(Q, i + block_len); i < e; ++i)
                tmp[h[(keys[i] >> shift0) & (kBuckets - 1)]++] = keys[i];
        });
        std::fill(hist.begin(), hist.end(), 0u);
        for_blocks([&](std::size_t b) {          // second histogram
            uint32_t* h = hist.data() + b * kBuckets;
            for (std::size_t i = b * block_len, e = std::min(Q, i + block_len); i < e; ++i)
                ++h[(tmp[i] >> shift1) & (kBuckets - 1)];
        });
        prefix();
        for_blocks([&](std::size_t b) {          // second scatter, straight into the order
            uint32_t* h = hist.data() + b * kBuckets;
            for (std::size_t i = b * block_len, e = std::min(Q, i + block_len); i < e; ++i)
                order[h[(tmp[i] >> shift1) & (kBuckets - 1)]++] = static_cast<uint32_t>(tmp[i]);
        });
    }

    // ------------------------------------------------------------------------
    // Start grid.  A uniform G^3 grid over the data box grown by half its span
    // on every side.  The walk of a point visits node c exactly when c is the
    // nearest neighbor of the point among the points inserted up to c, that
    // is, when the point lies in the Voronoi cell of c right after the
    // insertion of c.  If the walks of all eight corners of a grid cell visit
    // c, the corners lie in that Voronoi cell; the Voronoi cell is convex, so
    // the whole grid cell does, and c is on the walk of every query in it.
    // Each grid cell stores the deepest such node, and a nearest-neighbor walk
    // starts there instead of at the root; from c on, it takes the same steps.
    // ------------------------------------------------------------------------
    std::vector<uint32_t> gridStart;   // cell -> start node or packed (node, skip)
    std::vector<uint32_t> gridSkip;    // cell -> first edge of the start node to scan
    int gridRes = 0;                   // cells per axis; 0 = no grid
    double gridLo[3] = {0, 0, 0}, gridStep[3] = {1, 1, 1};

    static constexpr uint32_t kPathSlots = 16;

    // Greedy walk of (px, py, pz) from `cur`, a node on its walk: move to the
    // first successor (in rank order) that is closer, until none is.
    // The scan of the first node begins at edge `first`.
    uint32_t walkFrom(uint32_t cur, uint32_t first, double px, double py, double pz) const {
        double minDis = sqDist(nodes[cur].x, nodes[cur].y, nodes[cur].z, px, py, pz);
#if defined(__AVX2__)
        if (nodes.size() >= kVectorPointThreshold)
            return finishVectorWalk({px, py, pz, minDis, cur, first, nodes[cur].endChild, 0});
#endif
        for (bool moved = true; moved;) {
            moved = false;
            const uint32_t end = nodes[cur].endChild;
            for (uint32_t i = first; i < end; ++i) {
                const Node& c = nodes[children[i]];
                const double d = sqDist(c.x, c.y, c.z, px, py, pz);
                if (d < minDis) {
                    minDis = d;
                    cur = children[i];
                    first = nodes[cur].firstChild;
                    moved = true;
                    break;
                }
            }
        }
        return cur;
    }

    // Nearest node of a query, from the start node of its grid cell (the
    // root without a grid or outside it).
    uint32_t walk(const Vec3& p) const {
        const std::ptrdiff_t cell = gridCell(p.x(), p.y(), p.z());
        if (cell < 0) return walkFrom(root, nodes[root].firstChild, p.x(), p.y(), p.z());
        const std::size_t c = static_cast<std::size_t>(cell);
        if (packedGrid) {
            const uint32_t word = gridStart[c], v = word & pairMask;
            return walkFrom(v, unpackEdge(word, nodes[v]), p.x(), p.y(), p.z());
        }
        if (!gridPairs.empty()) return finishWalk(chooseStart(gridPairs[c], p), p);
        return walkFrom(gridStart[c], gridSkip[c], p.x(), p.y(), p.z());
    }

    // The outgoing edge is already known during the walk. Keeping it in the
    // temporary record avoids searching the same paths and CSR list again.
    struct GridStep { uint32_t rank, node, edge; };
    struct GridPath {
        GridStep steps[kPathSlots];
        unsigned size;
    };

    // A coordinate just below a face can round onto it in gridCell.
    // Pad both sides of every face, including shared corners. For a box
    // displacement h the squared-distance difference changes by
    // -2 (b-a).h. Store twice the coordinate uncertainty in drift.
    void gridBounds(int G, const double step[3], double radius[3], double drift[3]) const {
        for (int d = 0; d < 3; ++d) {
            const double pad = 32 * std::numeric_limits<double>::epsilon() *
                               (std::abs(gridLo[d]) + G * step[d]);
            radius[d] = 0.5 * step[d] + pad;
            drift[d] = 2 * pad;
        }
    }

    static double gridError(const Node& a, const Node& b, double da, double db, const double drift[3]) {
        return 1.e-13 * (da + db) + 1.e-300 + std::abs(b.x - a.x) * drift[0] +
               std::abs(b.y - a.y) * drift[1] + std::abs(b.z - a.z) * drift[2];
    }

    template<bool certify = false>
    void recordGridPath(double x, double y, double z, uint32_t v, uint32_t first,
                        GridPath& path, const double* drift = nullptr) const {
        double best = sqDist(nodes[v].x, nodes[v].y, nodes[v].z, x, y, z);
        unsigned slot = 0;
        for (;;) {
            const Node& node = nodes[v];
            uint32_t edge = first;
            for (; edge < node.endChild; ++edge) {
                const Node& c = nodes[children[edge]];
                const double d = sqDist(c.x, c.y, c.z, x, y, z);
                if constexpr (certify) {
                    // A corner is shared by cells on BOTH sides. If the
                    // comparison can flip in its rounding neighborhood,
                    // keep the current site and leave this edge unskipped.
                    if (!(std::abs(d - best) > gridError(node, c, best, d, drift))) {
                        path.steps[slot] = {rank[v], v, edge};
                        path.size = slot + 1;
                        return;
                    }
                }
                if (d < best) { best = d; break; }
            }
            // As in the original truncated records, the last slot is always
            // the deepest node. Do not infer a skip across a possible gap.
            const bool gap = slot == kPathSlots - 2 && edge != node.endChild;
            path.steps[slot] = {rank[v], v, gap ? node.firstChild : edge};
            if (edge == node.endChild) break;
            v = children[edge];
            first = nodes[v].firstChild;
            if (slot < kPathSlots - 1) ++slot;
        }
        path.size = slot + 1;
    }

    // Search the eight sorted paths from deepest to shallowest. A match
    // supplies both the common node and its minimum outgoing edge in one pass.
    std::pair<uint32_t, uint32_t> commonStart(const GridPath* const p[8],
                                              uint32_t parent) const {
        const uint32_t floor = rank[parent];
        for (unsigned t = p[0]->size; t-- > 0;) {
            const GridStep s = p[0]->steps[t];
            if (s.rank < floor) break;
            uint32_t edge = s.edge;
            unsigned b = 1;
            for (; b < 8; ++b) {
                const GridStep* q = p[b]->steps + p[b]->size - 1;
                while (q > p[b]->steps && q->rank > s.rank) --q;
                if (q->rank != s.rank) break;
                edge = std::min(edge, q->edge);
            }
            if (b == 8) return {s.node, edge};
        }
        return {parent, nodes[parent].firstChild};
    }

    // Start nodes of a G^3 grid over gridLo + [0, G) * step: per cell, the
    // deepest node on the walks of all eight corners.  With G even, the G/2
    // grid is computed first.  A corner lies in up to eight coarse cells, and
    // the start nodes of all of them are on its walk; the walk begins at the
    // shallowest of them.  Every fine cell lies in one of these coarse cells,
    // whose start node its eight corners share, so the deepest node they
    // share comes after the beginning of each of their records.
    void gridStarts(int G, const double step[3], std::vector<uint32_t>& start,
                    std::vector<uint32_t>* skip, bool paired = false) {
        std::vector<uint32_t> coarse, coarseSkip;
        const int Gc = (G % 2 == 0 && G / 2 >= 8) ? G / 2 : 0;
        if (Gc) {
            const double coarseStep[3] = {2 * step[0], 2 * step[1], 2 * step[2]};
            gridStarts(Gc, coarseStep, coarse, &coarseSkip);
        }
        auto coarse_cell = [&](std::size_t i, std::size_t j, std::size_t k) {
            const std::size_t c = std::size_t(Gc) - 1;
            return std::min(i, c) + std::min(j, c) * Gc + std::min(k, c) * std::size_t(Gc) * Gc;
        };
        // Shallowest start among the coarse cells that contain grid point
        // (i, j, k), and the first edge to scan there: the largest among the
        // coarse cells with that start, as each holds for the point.
        auto corner_start = [&](std::size_t i, std::size_t j, std::size_t k) {
            std::size_t lo[3], hi[3];
            const std::size_t idx[3] = {i, j, k};
            for (int a = 0; a < 3; ++a) {
                hi[a] = std::min(idx[a] / 2, std::size_t(Gc) - 1);
                lo[a] = (idx[a] % 2 == 0 && idx[a] > 0) ? idx[a] / 2 - 1 : hi[a];
            }
            const std::size_t first = coarse_cell(hi[0], hi[1], hi[2]);
            uint32_t best = coarse[first], edge = coarseSkip[first];
            for (std::size_t x = lo[0]; x <= hi[0]; ++x)
                for (std::size_t y = lo[1]; y <= hi[1]; ++y)
                    for (std::size_t z = lo[2]; z <= hi[2]; ++z) {
                        const std::size_t cc = coarse_cell(x, y, z);
                        const uint32_t v = coarse[cc];
                        if (rank[v] < rank[best]) { best = v; edge = coarseSkip[cc]; }
                        else if (v == best) edge = std::max(edge, coarseSkip[cc]);
                    }
            return std::pair<uint32_t, uint32_t>(best, edge);
        };
        const std::size_t n = G, cells = n * n * n;
        if (paired) gridPairs.resize(cells);
        else {
            start.resize(cells);
            if (skip) skip->resize(cells);
        }
        double radius[3], drift[3];
        gridBounds(G, step, radius, drift);
        // A worker streams its tile along z. Only the two faces bounding
        // the current layer are live. Adjacent tiles recompute shared corners.
        // Keep enough independent tiles even on the coarse levels.
        const std::size_t width = n >= 96 ? 12 : (n >= 48 ? 8 : 4);
        const std::size_t tiles = (n + width - 1) / width;
        const std::size_t pitch = width + 1, area = pitch * pitch;
        tbb::enumerable_thread_specific<std::unique_ptr<GridPath[]>> buffers;
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, tiles * tiles * tiles, 1),
            [&](const tbb::blocked_range<std::size_t>& r) {
                auto& buffer = buffers.local();
                if (!buffer) buffer.reset(new GridPath[2 * area]);
                for (std::size_t tile = r.begin(); tile < r.end(); ++tile) {
                    const std::size_t x0 = tile % tiles * width, y0 = tile / tiles % tiles * width;
                    const std::size_t z0 = tile / (tiles * tiles) * width;
                    const std::size_t z1 = std::min(n, z0 + width);
                    const std::size_t nx = std::min(n - x0, width), ny = std::min(n - y0, width);
                    GridPath* prev = buffer.get();
                    GridPath* curr = prev + area;
                    for (std::size_t k = z0; k <= z1; ++k) {
                        for (std::size_t y = 0; y <= ny; ++y) {
                            for (std::size_t x = 0; x <= nx; ++x) {
                                const auto from = Gc ? corner_start(x0 + x, y0 + y, k)
                                    : std::pair<uint32_t, uint32_t>(root, nodes[root].firstChild);
                                GridPath& path = curr[y * pitch + x];
                                recordGridPath<true>(gridLo[0] + step[0] * double(x0 + x),
                                                     gridLo[1] + step[1] * double(y0 + y),
                                                     gridLo[2] + step[2] * double(k),
                                                     from.first, from.second, path, drift);
                            }
                        }
                        if (k > z0) {
                            for (std::size_t y = 0; y < ny; ++y) {
                                for (std::size_t x = 0; x < nx; ++x) {
                                    const std::size_t i = x0 + x, j = y0 + y;
                                    const GridPath* a = prev + y * pitch + x;
                                    const GridPath* b = curr + y * pitch + x;
                                    const GridPath* paths[8] = {
                                        a, a + 1, a + pitch, a + pitch + 1, b, b + 1, b + pitch, b + pitch + 1
                                    };
                                    const auto parent = Gc ? coarse[coarse_cell(i / 2, j / 2, (k - 1) / 2)] : root;
                                    const auto [v, edge] = commonStart(paths, parent);
                                    const std::size_t cell = ((k - 1) * n + j) * n + i;
                                    if (paired) gridPairs[cell] = makeGridPair(v, edge, i, j, k - 1, radius);
                                    else {
                                        start[cell] = v;
                                        if (skip) (*skip)[cell] = edge;
                                    }
                                }
                            }
                        }
                        std::swap(prev, curr);
                    }
                }
            }, tbb::simple_partitioner());
    }

    // The eight children of a coarse cell share the point (x,y,z). Bit u
    // identifies the child extending towards (+x,+y,+z) for set bits 1,2,4
    // and the opposite direction for cleared bits. Return only children in
    // which a is strictly closer than b throughout the closed box.
    //
    // D_b(p+h) - D_a(p+h) = D_b(p) - D_a(p) - 2 (b-a).h, D = squared distance.
    // Each axis can independently subtract at most max(0, signed delta).
    // span is twice the child width. The slack covers
    // rounding in the squared distances and support terms. All terms being
    // subtracted are nonnegative, so a passing test has total support at
    // most D_b. Ambiguous or nonfinite comparisons keep the earlier start
    // or the earlier edge.
    static unsigned closerInChildren(const Node& a, const Node& b, double da,
                                     double x, double y, double z, const double span[3],
                                     const double drift[3]) {
        const double db = sqDist(b.x, b.y, b.z, x, y, z);
        const double dx = (b.x - a.x) * span[0];
        const double dy = (b.y - a.y) * span[1];
        const double dz = (b.z - a.z) * span[2];
        const double f = db - da - gridError(a, b, da, db, drift);
        if (f > std::abs(dx) + std::abs(dy) + std::abs(dz)) return 0xffu;
        if (!(f > 0)) return 0;
#if defined(__AVX2__)
        const auto vx = _mm256_set_pd(dx, -dx, dx, -dx);
        const auto vy = _mm256_set_pd(dy, dy, -dy, -dy);
        const auto zero = _mm256_setzero_pd();
        const auto xy = _mm256_add_pd(_mm256_max_pd(zero, vx), _mm256_max_pd(zero, vy));
        const auto lo = _mm256_set1_pd(f - std::max(0., -dz));
        const auto hi = _mm256_set1_pd(f - std::max(0.,  dz));
        return unsigned(_mm256_movemask_pd(_mm256_cmp_pd(xy, lo, _CMP_LT_OQ))) |
              (unsigned(_mm256_movemask_pd(_mm256_cmp_pd(xy, hi, _CMP_LT_OQ))) << 4);
#else
        unsigned mask = 0;
        for (unsigned u = 0; u < 8; ++u) {
            const double xy = std::max(0., (u & 1) ? dx : -dx) + std::max(0., (u & 2) ? dy : -dy);
            if (xy < f - std::max(0., (u & 4) ? dz : -dz)) mask |= 1u << u;
        }
        return mask;
#endif
    }

    // One center walk gives candidates for all eight children. A site is
    // a record minimum at insertion exactly in its then Voronoi cell.
    // The incoming edges list all Delaunay neighbors at that instant, so
    // intersecting just their half-spaces certifies a start for an entire
    // child. A truncated center path can only omit a possible improvement.
    // The coarse start is always the first record and covers every child.
    void gridFromStars(int G, const double step[3], std::vector<uint32_t>& start,
                       std::vector<uint32_t>* skip, bool paired, const InsertionStars& stars, bool pack = false) {
        if (stars.packets.empty() || G < 16 || G % 2 ||
            !(step[0] > 0 && step[1] > 0 && step[2] > 0) ||
            !std::isfinite(G * (step[0] + step[1] + step[2]))) {
            gridStarts(G, step, start, skip, paired);
            return;
        }
        const std::size_t n = G, g = n / 2;
        std::vector<uint32_t> coarse, coarseSkip;
        const double coarseStep[3] = {2 * step[0], 2 * step[1], 2 * step[2]};
        gridFromStars(int(g), coarseStep, coarse, &coarseSkip, false, stars);
        if (pack) {
            packedGrid = true;
            skip = nullptr;
        }
        const std::size_t size = n * n * n;
        if (paired) gridPairs.resize(size);
        else {
            start.resize(size);
            if (skip) skip->resize(size);
        }
        double radius[3], drift[3];
        gridBounds(G, step, radius, drift);
        const double span[3] = {2 * step[0], 2 * step[1], 2 * step[2]};
        const std::size_t offsets[8] = {0, 1, n, n + 1, n*n, n*n + 1, n*n + n, n*n + n + 1};
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, g * g, 2), [&](const auto& r) {
            for (std::size_t line = r.begin(); line < r.end(); ++line) {
                const auto j = 2 * (line % g), k = 2 * (line / g);
                const double y = gridLo[1] + step[1] * (j + 1);
                const double z = gridLo[2] + step[2] * (k + 1);
                for (std::size_t i = 0; i < n; i += 2) {
                    const double x = gridLo[0] + step[0] * (i + 1);
                    const std::size_t cell = (k * n + j) * n + i;
                    const std::size_t coarseCell = line * g + i / 2;
                    const uint32_t parent = coarse[coarseCell], first = coarseSkip[coarseCell];
                    GridPath path;
                    recordGridPath(x, y, z, parent, first, path);
                    unsigned pending = 0xffu;
                    uint32_t starts[8], edges[8];
                    for (unsigned t = path.size; pending && t-- > 0;) {
                        const uint32_t v = path.steps[t].node;
                        const Node& a = nodes[v];
                        const double da = sqDist(a.x, a.y, a.z, x, y, z);
                        unsigned mask = pending;
                        if (v != parent) {
                            const uint64_t* item = stars.packets[v];
                            const uint32_t count = uint32_t(*item++);
                            for (uint32_t e = 0; e < count; ++e) {
                                const Node& b = nodes[uint32_t(item[e] >> 32)];
                                mask &= closerInChildren(a, b, da, x, y, z, span, drift);
                                if (!mask) break;
                            }
                        }
                        if (!mask) continue;
                        pending ^= mask;
                        // A child is done at the first edge that could
                        // improve the answer anywhere inside its box.
                        uint32_t edge = v == parent ? first : a.firstChild;
                        while (mask) {
                            unsigned ready = mask;
                            if (edge < a.endChild)
                                ready &= ~closerInChildren(a, nodes[children[edge]], da, x, y, z, span, drift);
                            mask ^= ready;
                            for (; ready; ready &= ready - 1) {
                                const unsigned u = std::countr_zero(ready);
                                starts[u] = v;
                                edges[u] = edge;
                            }
                            ++edge;
                        }
                    }
                    for (unsigned u = 0; u < 8; ++u) {
                        const auto dst = cell + offsets[u];
                        if (paired)
                            gridPairs[dst] = makeGridPair(starts[u], edges[u], i + (u & 1), j + ((u >> 1) & 1),
                                                          k + (u >> 2), radius);
                        else if (pack)
                            start[dst] = encodeGridStart(starts[u], edges[u]);
                        else {
                            start[dst] = starts[u];
                            if (skip) (*skip)[dst] = edges[u];
                        }
                    }
                }
            }
        });
    }

    // Optionally store two (node, relative edge) words. The first describes
    // the start, the second its first unskipped successor. Terminal cells
    // repeat the start in the second word.
    struct GridPair { uint32_t a, b; };
    std::vector<GridPair> gridPairs;
    static constexpr unsigned pairBits = 22;
    static constexpr uint32_t pairMask = (1u << pairBits) - 1;

    // Ordinary grid on a small enough index: one 32-bit word per cell.
    // Store the node in 22 bits and the relative edge in 10 bits. For
    // out-degree >= 1024, use the smallest power-of-two unit that fits the
    // entire list. Rounding the edge down can only repeat comparisons.
    bool packedGrid = false;

    static unsigned skipShift(const Node& node) {
        return std::bit_width((node.endChild - node.firstChild) >> (32 - pairBits));
    }

    uint32_t encodeGridStart(uint32_t v, uint32_t edge) const {
        const Node& node = nodes[v];
        const uint32_t skip = (edge - node.firstChild) >> skipShift(node);
        return v | (skip << pairBits);
    }

    static uint32_t unpackEdge(uint32_t word, const Node& node) {
        return node.firstChild + ((word >> pairBits) << skipShift(node));
    }

    GridPair makeGridPair(uint32_t s, uint32_t first, std::size_t i, std::size_t j,
                          std::size_t k, const double radius[3]) const {
        auto encode = [&](uint32_t v, uint32_t edge) {
            // A saturated skip only reinstates earlier comparisons.
            const uint32_t skip = std::min(kNoNode >> pairBits, edge - nodes[v].firstChild);
            return v | (skip << pairBits);
        };
        const Node& a = nodes[s];
        if (first == a.endChild) {
            const auto word = encode(s, first);
            return {word, word};
        }
        const uint32_t t = children[first];
        const Node& b = nodes[t];
        const double x = gridLo[0] + (double(i) + .5) * gridStep[0];
        const double y = gridLo[1] + (double(j) + .5) * gridStep[1];
        const double z = gridLo[2] + (double(k) + .5) * gridStep[2];
        // After the first comparison a successor c must beat BOTH
        // s and t to improve the minimum. For either n, d(n)^2 -
        // d(c)^2 is affine, maximal at the corner facing c - n.
        // Keep ambiguous comparisons, including non-finite bounds.
        auto possible = [&](const Node& n, const Node& c) {
            const double px = x + std::copysign(radius[0], c.x - n.x);
            const double py = y + std::copysign(radius[1], c.y - n.y);
            const double pz = z + std::copysign(radius[2], c.z - n.z);
            const double dc = sqDist(c.x, c.y, c.z, px, py, pz);
            const double dn = sqDist(n.x, n.y, n.z, px, py, pz);
            return !(dc > dn + 1e-12 * (dc + dn + 1.0));
        };
        auto scan = [&](const Node& n, const Node& other, uint32_t edge) {
            for (; edge < n.endChild; ++edge) {
                const Node& c = nodes[children[edge]];
                if (possible(n, c) && possible(other, c)) break;
            }
            return edge;
        };
        return {encode(s, scan(a, b, first + 1)),
                encode(t, scan(b, a, b.firstChild))};
    }

    struct WalkStart {
        uint32_t node, edge, end;
        double distance;
    };

    WalkStart chooseStart(GridPair pair, const Vec3& p) const {
        const uint32_t s = pair.a & pairMask, t = pair.b & pairMask;
        const Node& a = nodes[s];
        const Node& b = nodes[t];
        const double da = sqDist(a.x, a.y, a.z, p.x(), p.y(), p.z());
        const double db = sqDist(b.x, b.y, b.z, p.x(), p.y(), p.z());
        const uint32_t ea = a.firstChild + (pair.a >> pairBits);
        const uint32_t eb = b.firstChild + (pair.b >> pairBits);
        return {db < da ? t : s, db < da ? eb : ea, db < da ? b.endChild : a.endChild,
                db < da ? db : da};
    }

    uint32_t finishWalk(WalkStart w, const Vec3& p) const {
#if defined(__AVX2__)
        if (nodes.size() >= kVectorPointThreshold)
            return finishVectorWalk({p.x(), p.y(), p.z(), w.distance, w.node, w.edge, w.end, 0});
#endif
        while (w.edge < w.end) {
            const uint32_t child = children[w.edge++];
            const Node& c = nodes[child];
            const double dc = sqDist(c.x, c.y, c.z, p.x(), p.y(), p.z());
            if (dc < w.distance) w = {child, c.firstChild, c.endChild, dc};
        }
        return w.node;
    }

    // A walk yields when it changes node. Prefetch the next list before
    // working on other queries, hiding the memory latency of deep nodes.
    struct BatchWalk {
        double x, y, z, best;
        uint32_t node, edge, end, query;
    };

    void prefetchList(uint32_t edge) const {
#if defined(__clang__) || defined(__GNUC__)
        __builtin_prefetch(children.data() + edge);
#elif defined(_M_X64) || defined(_M_IX86)
        _mm_prefetch(reinterpret_cast<const char*>(children.data() + edge), _MM_HINT_T0);
#else
        (void)edge;
#endif
    }

    template<bool four>
    bool advanceBatchWalk(BatchWalk& w) const {
        const Node* data = nodes.data();
        auto jump = [&](uint32_t child, double d) {
            w.best = d;
            w.node = child;
            w.edge = data[child].firstChild;
            w.end = data[child].endChild;
            prefetchList(w.edge);
            return true;
        };
        std::size_t edge = w.edge;
#if defined(__AVX2__)
        if constexpr (four) {
            // Four contiguous loads per group, one per 32-byte node. Unpack
            // xyz across lanes, discarding the last word with the list bounds.
            // Match sqDist's operation order. The lowest set bit selects the
            // first strictly closer successor, even when several qualify.
            const __m256d px = _mm256_set1_pd(w.x);
            const __m256d py = _mm256_set1_pd(w.y);
            const __m256d pz = _mm256_set1_pd(w.z);
            const __m256d best = _mm256_set1_pd(w.best);
            // A short tail may share its vector load with the following
            // list. Never cross the CSR allocation. Ignore all lanes past
            // this node's end even if their distances are smaller.
            const std::size_t stop = std::min<std::size_t>(
                w.end, children.size() >= 3 ? children.size() - 3 : 0);
            for (; edge < stop; edge += 4) {
                const auto a = std::bit_cast<__m256d>(data[children[edge]]);
                const auto b = std::bit_cast<__m256d>(data[children[edge + 1]]);
                const auto c = std::bit_cast<__m256d>(data[children[edge + 2]]);
                const auto d = std::bit_cast<__m256d>(data[children[edge + 3]]);
                const auto xz0 = _mm256_unpacklo_pd(a, b);
                const auto xz1 = _mm256_unpacklo_pd(c, d);
                const auto y0 = _mm256_unpackhi_pd(a, b);
                const auto y1 = _mm256_unpackhi_pd(c, d);
                const auto dx = _mm256_sub_pd(_mm256_permute2f128_pd(xz0, xz1, 0x20), px);
                const auto dy = _mm256_sub_pd(_mm256_permute2f128_pd(y0, y1, 0x20), py);
                const auto dz = _mm256_sub_pd(_mm256_permute2f128_pd(xz0, xz1, 0x31), pz);
                const auto xy = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
                const auto dist = _mm256_add_pd(xy, _mm256_mul_pd(dz, dz));
                // Each true double lane contributes eight consecutive bits.
                const auto closer = _mm256_cmp_pd(dist, best, _CMP_LT_OQ);
                const unsigned mask = static_cast<unsigned>(
                    _mm256_movemask_epi8(_mm256_castpd_si256(closer)));
                if (mask) {
                    const unsigned lane = std::countr_zero(mask) / 8;
                    if (lane >= w.end - edge) return false;
                    alignas(32) double values[4];
                    _mm256_store_pd(values, dist);
                    return jump(children[edge + lane], values[lane]);
                }
            }
        }
#endif
        for (; edge < w.end; ++edge) {
            const uint32_t child = children[edge];
            const Node& n = data[child];
            const double d = sqDist(n.x, n.y, n.z, w.x, w.y, w.z);
            if (d < w.best) return jump(child, d);
        }
        return false;
    }

#if defined(__AVX2__)
    // Isolated queries benefit from four independent node loads on large
    // indexes. Keep the scalar loop for short, cache-resident searches.
    static constexpr std::size_t kVectorPointThreshold = 1'000'000;

    uint32_t finishVectorWalk(BatchWalk w) const {
        while (advanceBatchWalk<true>(w)) {}
        return w.node;
    }
#endif

    template<bool four>
    void runBatchWalks(BatchWalk* slots, std::size_t count, uint32_t* result) const {
        // Keep eight walks in flight. Replace each finished walk with the
        // next unused query. Once all queries have started, drain the tail.
        constexpr std::size_t width = 8;
        std::size_t next = width;
        // One round can retire at most 'width' walks. With that much
        // reserve, all eight slot addresses are known at compile time.
        if constexpr (four) {
            while (next + width <= count) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                for (std::size_t i = 0; i < width; ++i) {
                    BatchWalk& w = slots[i];
                    if (!advanceBatchWalk<four>(w)) {
                        result[w.query] = ids[w.node];
                        w = slots[next++];
                    }
                }
            }
        }
        for (std::size_t turn = 0; next < count; ++turn) {
            BatchWalk& w = slots[turn % width];
            if (!advanceBatchWalk<four>(w)) {
                result[w.query] = ids[w.node];
                w = slots[next++];
            }
        }
        for (std::size_t i = 0; i < std::min(width, count); ++i) {
            BatchWalk& w = slots[i];
            while (advanceBatchWalk<four>(w)) {}
            result[w.query] = ids[w.node];
        }
    }

    // By default G is chosen from the size: about eight cells per point, a
    // multiple of 8 from 16 to 128 (at most 17 MB with the scan positions):
    // G = 64 near 25K points, 128 from about 240K points on.  Beyond 128 the
    // queries gain a few percent while the corner walks of the build grow as
    // G^3.
    // Below 8192 points no grid is built, as the walks are short anyway.  The grid
    // covers the data box scaled by `extent` about its center, or the box
    // given in the options.
    void buildStartGrid(const GridOptions& options, const InsertionStars& stars) {
        const std::size_t N = nodes.size();
        if (N == 0 || options.resolution < 0) return;
        if (options.resolution == 0 && N < 8192) return;
        const int G = options.resolution > 0
            ? options.resolution
            : std::clamp(8 * static_cast<int>(std::lround(std::cbrt(8.0 * double(N)) / 8.0)), 16, 128);
        const bool paired = options.two_candidates && N <= pairMask + 1u;
        const bool explicit_box = options.box_min[0] < options.box_max[0] &&
                                  options.box_min[1] < options.box_max[1] &&
                                  options.box_min[2] < options.box_max[2];
        if (explicit_box) {
            for (int d = 0; d < 3; ++d) {
                gridLo[d] = options.box_min[d];
                gridStep[d] = (options.box_max[d] - options.box_min[d]) / G;
            }
            for (int d = 0; d < 3; ++d)
                if (!(gridStep[d] > 0) || !std::isfinite(std::abs(gridLo[d]) + G * gridStep[d])) return;
            gridRes = G;
            gridFromStars(G, gridStep, gridStart, &gridSkip, paired, stars, !paired && N <= pairMask + 1u);
            return;
        }
        const double margin = (options.extent - 1) / 2;
        struct Box { double lo[3], hi[3]; };
        constexpr double inf = std::numeric_limits<double>::infinity();
        const Box empty = {{inf, inf, inf}, {-inf, -inf, -inf}};
        const Box box = tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>(0, N, 16384), empty,
            [&](const tbb::blocked_range<std::size_t>& r, Box b) {
                for (std::size_t i = r.begin(); i != r.end(); ++i) {
                    const double c[3] = {nodes[i].x, nodes[i].y, nodes[i].z};
                    for (int d = 0; d < 3; ++d) { b.lo[d] = std::min(b.lo[d], c[d]); b.hi[d] = std::max(b.hi[d], c[d]); }
                }
                return b;
            },
            [](Box a, const Box& b) {
                for (int d = 0; d < 3; ++d) { a.lo[d] = std::min(a.lo[d], b.lo[d]); a.hi[d] = std::max(a.hi[d], b.hi[d]); }
                return a;
            });
        for (int d = 0; d < 3; ++d) {
            const double span = std::max(box.hi[d] - box.lo[d], 1e-12);
            gridLo[d] = box.lo[d] - margin * span;
            gridStep[d] = (1 + 2 * margin) * span / G;
        }
        for (int d = 0; d < 3; ++d)
            if (!(gridStep[d] > 0) || !std::isfinite(std::abs(gridLo[d]) + G * gridStep[d])) return;
        gridRes = G;
        gridFromStars(G, gridStep, gridStart, &gridSkip, paired, stars, !paired && N <= pairMask + 1u);
    }

    // Cell of a point, or -1 outside the grid.
    inline std::ptrdiff_t gridCell(double px, double py, double pz, uint32_t* bucket = nullptr,
                                    const uint16_t* digit = nullptr) const {
        if (gridRes == 0) return -1;
        const double fx = (px - gridLo[0]) / gridStep[0], fy = (py - gridLo[1]) / gridStep[1],
                     fz = (pz - gridLo[2]) / gridStep[2];
        if (!(fx >= 0 && fy >= 0 && fz >= 0 && fx < gridRes && fy < gridRes && fz < gridRes)) {
            if (bucket) {
                auto clipped = [&](double t) {
                    return digit[static_cast<unsigned>(std::min(gridRes - 1.0, std::max(0.0, t)))];
                };
                *bucket = clipped(fx) | (clipped(fy) << 1) | (clipped(fz) << 2);
            }
            return -1;
        }
        const auto x = static_cast<unsigned>(fx), y = static_cast<unsigned>(fy), z = static_cast<unsigned>(fz);
        if (bucket) *bucket = digit[x] | (digit[y] << 1) | (digit[z] << 2);
        return static_cast<std::ptrdiff_t>(x + std::size_t(gridRes) * (y + std::size_t(gridRes) * z));
    }

    // ------------------------------------------------------------------------
    // Construction.
    // ------------------------------------------------------------------------

    // The finite neighbors of v, i.e. the vertices of its star.  This is the
    // walk of CGAL's finite_adjacent_vertices, with the same per-cell and
    // per-vertex marks, but it reuses the caller's buffers instead of
    // allocating on every call, which with many workers contends on the heap.
    // In the parallel build every cell and vertex touched here lies in the
    // region that the calling worker still holds locked.
    static void starNeighbors(const Delaunay& dt, Vertex_handle v, std::vector<Vertex_handle>& out,
                              std::vector<Cell_handle>& star) {
        out.clear();
        star.clear();
        if (dt.dimension() != 3) {
            dt.finite_adjacent_vertices(v, std::back_inserter(out));
            return;
        }
        const Cell_handle first = v->cell();
        first->tds_data().mark_in_conflict();
        star.push_back(first);
        for (std::size_t head = 0; head < star.size(); ++head) {
            const Cell_handle c = star[head];
            for (int i = 0; i < 4; ++i) {
                const Vertex_handle u = c->vertex(i);
                if (u == v) continue;
                const Cell_handle next = c->neighbor(i);
                if (next->tds_data().is_clear()) {
                    next->tds_data().mark_in_conflict();
                    star.push_back(next);
                }
                if (!u->visited_for_vertex_extractor) {
                    u->visited_for_vertex_extractor = true;
                    out.push_back(u);
                }
            }
        }
        for (const Cell_handle c : star) c->tds_data().clear();
        std::size_t kept = 0;
        for (const Vertex_handle u : out) {
            u->visited_for_vertex_extractor = false;
            if (!dt.is_infinite(u)) out[kept++] = u;
        }
        out.resize(kept);
    }

    // Serial build: insertion in the order sigma; the successors of a point
    // are the later points adjacent to it at their insertion.
    void buildSerial(const std::vector<Vec3>& pts, std::vector<int>&& sortedIds) {
        const std::size_t N = pts.size();
        ids = std::move(sortedIds);
        rank.resize(N);
        for (std::size_t i = 0; i < N; ++i) rank[i] = static_cast<uint32_t>(i);
        root = 0;
        std::vector<std::vector<uint32_t>> successors(N);
        {
            Delaunay dt;
            Vertex_handle hint;
            std::vector<Vertex_handle> vss;
            std::vector<Cell_handle> star;
            for (std::size_t i = 0; i < N; ++i) {
                hint = dt.insert(Delaunay::Point(pts[i].x(), pts[i].y(), pts[i].z()), hint);
                hint->info() = static_cast<unsigned>(i);
                starNeighbors(dt, hint, vss, star);
                for (Vertex_handle vv : vss) {
                    const uint32_t j = static_cast<uint32_t>(vv->info());
                    if (j < i) successors[j].push_back(static_cast<uint32_t>(i));
                }
            }
        }
        std::size_t total = 0;
        for (const auto& list : successors) total += list.size();
        if (total > std::numeric_limits<uint32_t>::max())
            throw std::length_error("dpnn DAG has too many edges");
        nodes.resize(N);
        children.resize(total);
        uint32_t offset = 0;
        for (std::size_t i = 0; i < N; ++i) {
            Node& n = nodes[i];
            n.x = pts[i].x(); n.y = pts[i].y(); n.z = pts[i].z();
            n.firstChild = offset;
            std::copy(successors[i].begin(), successors[i].end(), children.begin() + offset);
            offset += static_cast<uint32_t>(successors[i].size());
            n.endChild = offset;
        }
    }

    void finishNodes(const std::vector<Vec3>& pts, const std::vector<uint32_t>& first_child) {
        const auto N = pts.size();
        nodes.resize(N);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, N),
            [&](const tbb::blocked_range<std::size_t>& r) {
                for (std::size_t s = r.begin(); s != r.end(); ++s) {
                    Node& node = nodes[s];
                    node.x = pts[s].x();
                    node.y = pts[s].y();
                    node.z = pts[s].z();
                    node.firstChild = first_child[s];
                    node.endChild = first_child[s + 1];
                }
            });
    }

    // Parallel build.  The points are inserted concurrently, one BRIO level of
    // sigma at a time: no point of a level is attempted before every point of
    // the earlier levels has committed, so the commit order pi never mixes two
    // levels; inside a level the commit order is free.  The successor edges
    // follow pi (a neighbor present at an insertion always committed earlier),
    // and every successor list is sorted by pi.
    void buildParallel(const std::vector<Vec3>& pts, std::vector<int>&& sortedIds, int nthreads,
                       std::jthread& dt_reaper, const std::vector<std::size_t>& levels,
                       InsertionStars& stars) {
        const std::size_t N = pts.size();
        ids = std::move(sortedIds);
        if (N == 0) return;

        if (CompactTriangulation::enabled(N)) {
            auto compact = std::make_unique<CompactTriangulation>();
            std::vector<uint32_t> firstChild;
            if (compact->build(pts, levels, nthreads, rank,
                               firstChild, children, stars)) {
                dt_reaper = std::jthread([release = std::move(compact)]() mutable { release.reset(); });
                root = 0;
                finishNodes(pts, firstChild);
                return;
            }
        }

        struct Box { double lo[3], hi[3]; };
        constexpr double inf = std::numeric_limits<double>::infinity();
        const Box empty = {{inf, inf, inf}, {-inf, -inf, -inf}};
        const Box box = tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>(0, N, 16384), empty,
            [&](const tbb::blocked_range<std::size_t>& r, Box b) {
                for (std::size_t i = r.begin(); i != r.end(); ++i) {
                    const Vec3& q = pts[i];
                    b.lo[0] = std::min(b.lo[0], q.x()); b.hi[0] = std::max(b.hi[0], q.x());
                    b.lo[1] = std::min(b.lo[1], q.y()); b.hi[1] = std::max(b.hi[1], q.y());
                    b.lo[2] = std::min(b.lo[2], q.z()); b.hi[2] = std::max(b.hi[2], q.z());
                }
                return b;
            },
            [](Box a, const Box& b) {
                for (int d = 0; d < 3; ++d) {
                    a.lo[d] = std::min(a.lo[d], b.lo[d]);
                    a.hi[d] = std::max(a.hi[d], b.hi[d]);
                }
                return a;
            });
        const double xmin = box.lo[0], ymin = box.lo[1], zmin = box.lo[2];
        const double xmax = box.hi[0], ymax = box.hi[1], zmax = box.hi[2];
        const double diag = std::sqrt((xmax-xmin)*(xmax-xmin)+(ymax-ymin)*(ymax-ymin)+(zmax-zmin)*(zmax-zmin));
        const double pad = (diag > 0 ? diag : 1.0) * 1e-3 + 1e-9;

        const int hint_res = std::min(300, std::max(50,
            static_cast<int>(1.5 * std::cbrt(static_cast<double>(N))) + std::max(0, nthreads - 8)));
        const double hint_scale[3] = {
            hint_res / ((xmax + pad) - (xmin - pad)),
            hint_res / ((ymax + pad) - (ymin - pad)),
            hint_res / ((zmax + pad) - (zmin - pad))};

        // One lock word per vertex (hashed), at least 4N words.
        int lock_bits = 16;
        while (lock_bits < 26 && (std::size_t(1) << lock_bits) < 4 * N) ++lock_bits;
        VertexLocks locks(CGAL::Bbox_3(xmin-pad, ymin-pad, zmin-pad, xmax+pad, ymax+pad, zmax+pad),
                          lock_bits);
        auto triangulation = std::make_unique<Delaunay>();
        Delaunay& dt = *triangulation;
        dt.set_lock_data_structure(&locks);

        std::atomic<uint32_t> piCounter{0};
        std::atomic<uint64_t> order_violations{0};
        using EdgeVec = std::vector<uint64_t>;          // (parent pi << 32) | child pi
        tbb::enumerable_thread_specific<EdgeVec> tls_edges;
        std::vector<uint32_t> sigmaOfPi(N);
        const std::size_t edges_per_worker = (N / static_cast<std::size_t>(std::max(1, nthreads)) + 1) * 20;
        auto local_edges = [&]() -> EdgeVec& {
            EdgeVec& buf = tls_edges.local();
            if (buf.capacity() == 0) buf.reserve(edges_per_worker);
            return buf;
        };

        // The new vertex k becomes a successor of each of its neighbors.
        auto record_neighbors = [&](Vertex_handle v, uint32_t k, EdgeVec& buf) {
            thread_local std::vector<Cell_handle> star;
            thread_local std::vector<Vertex_handle> vss;
            starNeighbors(dt, v, vss, star);
            for (Vertex_handle vv : vss) {
                const uint32_t j = static_cast<uint32_t>(vv->info());
                if (j == k) continue;
                if (j > k) order_violations.fetch_add(1, std::memory_order_relaxed);
                buf.emplace_back((uint64_t(std::min(j, k)) << 32) | uint64_t(std::max(j, k)));
            }
        };

        // Point-location hints.  CGAL's parallel locate locks every cell it
        // walks through until the insertion finishes, so a walk that starts far
        // away both fails easily and blocks other workers along its path.
        // Every cell of a hint grid remembers one committed vertex inside it,
        // and an insertion starts from the vertex of its own cell.
        auto hint_cell = [&](const Vec3& q) -> std::size_t {
            auto axis = [&](double v, double lo, double scale) {
                const double x = (v - lo) * scale;
                return !(x > 0) ? 0 : x >= hint_res ? hint_res - 1 : int(x);
            };
            const std::size_t ix = axis(q.x(), xmin - pad, hint_scale[0]);
            const std::size_t iy = axis(q.y(), ymin - pad, hint_scale[1]);
            const std::size_t iz = axis(q.z(), zmin - pad, hint_scale[2]);
            return (iz * hint_res + iy) * hint_res + ix;
        };
        // calloc'ed: untouched cells cost nothing, and 0 means "no vertex yet".
        std::unique_ptr<std::atomic<uint32_t>, decltype(&std::free)> hint_grid(
            static_cast<std::atomic<uint32_t>*>(std::calloc(
                std::size_t(hint_res) * hint_res * hint_res, sizeof(std::atomic<uint32_t>))),
            &std::free);
        if (!hint_grid) throw std::bad_alloc();
        std::vector<Vertex_handle> vertex_of_sigma(N);
        auto near_hint = [&](std::size_t i, Vertex_handle fallback) -> Vertex_handle {
            const uint32_t s = hint_grid.get()[hint_cell(pts[i])].load(std::memory_order_acquire);
            return s ? vertex_of_sigma[s - 1] : fallback;
        };

        auto commit = [&](Vertex_handle v, std::size_t sigma_i, EdgeVec& buf) {
            const uint32_t k = piCounter.fetch_add(1, std::memory_order_relaxed);
            v->info() = k;
            sigmaOfPi[k] = static_cast<uint32_t>(sigma_i);
            record_neighbors(v, k, buf);
            vertex_of_sigma[sigma_i] = v;
            hint_grid.get()[hint_cell(pts[sigma_i])].store(static_cast<uint32_t>(sigma_i + 1),
                                                           std::memory_order_release);
        };

        // A serial prefix seeds enough geometry that the first parallel
        // insertions do not all conflict in one small region.  CGAL's parallel
        // insertion also needs a full-dimensional triangulation.
        Vertex_handle hint;
        std::size_t num_seq = std::min<std::size_t>(N, std::max<std::size_t>(
            128, std::min<std::size_t>(4096, std::max<std::size_t>(
                64 * static_cast<std::size_t>(nthreads),
                static_cast<std::size_t>(std::sqrt(double(N)) * 0.5)))));
        {
            EdgeVec& buf = local_edges();
            for (std::size_t i = 0; i < num_seq; ++i) {
                hint = dt.insert(Delaunay::Point(pts[i].x(), pts[i].y(), pts[i].z()), hint);
                commit(hint, i, buf);
            }
            while (num_seq < N && dt.dimension() < 3) {
                hint = dt.insert(Delaunay::Point(pts[num_seq].x(), pts[num_seq].y(), pts[num_seq].z()), hint);
                commit(hint, num_seq, buf);
                ++num_seq;
            }
        }
        tbb::enumerable_thread_specific<Vertex_handle> tls_hint(hint);

        // One attempt to insert point i: it fails when a needed lock is held by
        // a thread of higher priority.
        auto try_insert_once = [&](std::size_t i, Vertex_handle& h, EdgeVec& buf) {
            const Delaunay::Point p(pts[i].x(), pts[i].y(), pts[i].z());
            bool success = false;
            h = near_hint(i, h);
            if (dt.try_lock_vertex(h)) {
                bool could_lock_zone = false;
                Vertex_handle nv = dt.insert(p, h, &could_lock_zone);
                if (could_lock_zone) {
                    commit(nv, i, buf);
                    h = nv;
                    success = true;
                }
            }
            dt.unlock_all_elements();
            return success;
        };
        // Retrying in a tight loop livelocks once the workers are
        // oversubscribed; back off after a few failures.
        auto insert_spinning = [&](std::size_t i, Vertex_handle& h, EdgeVec& buf) {
            for (unsigned attempt = 0; !try_insert_once(i, h, buf); ++attempt) {
                if (attempt >= 8) {
                    std::this_thread::yield();
                    attempt = 4;
                }
            }
        };

        // One level [first, last).  Workers take sigma-ordered blocks from a
        // counter, which keeps the Hilbert locality of the insertions.  A failed
        // insertion goes to the worker's own retry list and is retried between
        // blocks, so nobody waits for the last contended points.
        auto insert_level = [&](std::size_t first, std::size_t last, std::size_t bsize) {
            const std::size_t blocks = (last - first + bsize - 1) / bsize;
            std::atomic<std::size_t> next_block{0};
            std::atomic<std::size_t> inserted{0};
            const int workers = std::max(1, tbb::this_task_arena::max_concurrency());
            tbb::parallel_for(tbb::blocked_range<int>(0, workers, 1),
                [&](const tbb::blocked_range<int>&) {
                    Vertex_handle& h = tls_hint.local();
                    EdgeVec& buf = local_edges();
                    std::vector<std::pair<std::size_t, unsigned>> retry;   // (sigma, failures)
                    std::size_t done = 0;
                    auto retry_pass = [&] {
                        std::size_t out = 0;
                        for (std::size_t r = 0; r < retry.size(); ++r) {
                            auto [i, fails] = retry[r];
                            if (fails >= 64) {
                                insert_spinning(i, h, buf);
                                ++done;
                            } else if (try_insert_once(i, h, buf)) {
                                ++done;
                            } else {
                                retry[out++] = {i, fails + 1};
                            }
                        }
                        retry.resize(out);
                    };
                    for (;;) {
                        const std::size_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                        if (b >= blocks) break;
                        const std::size_t lo = first + b * bsize;
                        const std::size_t hi = std::min(last, lo + bsize);
                        for (std::size_t i = lo; i < hi; ++i) {
                            if (try_insert_once(i, h, buf)) ++done;
                            else retry.push_back({i, 1u});
                        }
                        if (!retry.empty()) retry_pass();
                    }
                    while (!retry.empty()) {
                        retry_pass();
                        if (!retry.empty()) std::this_thread::yield();
                    }
                    inserted.fetch_add(done, std::memory_order_relaxed);
                }, tbb::simple_partitioner());
            if (inserted.load() != last - first)
                throw std::logic_error("parallel insertion left points uncommitted");
        };

        const std::size_t workers = static_cast<std::size_t>(std::max(1, nthreads));
        const std::size_t span = std::max(std::min<std::size_t>(1048576, std::max<std::size_t>(65536, N / 16)),
                                          8 * workers);
        const std::size_t block_size = std::max<std::size_t>(64, span / (4 * workers));
        for (std::size_t l = 0; l + 1 < levels.size(); ++l) {
            const std::size_t lo = std::max(levels[l], num_seq), hi = levels[l + 1];
            if (lo >= hi) continue;
            // A small level still reaches all workers: at most a quarter of
            // its per-worker share per block.
            const std::size_t bsize = std::min(block_size, std::max<std::size_t>(64, (hi - lo) / (4 * workers)));
            insert_level(lo, hi, bsize);
        }
        dt.set_lock_data_structure(nullptr);
        if (order_violations.load(std::memory_order_relaxed) != 0)
            throw std::logic_error("parallel Delaunay commit order invariant violated");

        // Release the detached triangulation while assembling the DAG and
        // start grid. The constructor joins the cleanup thread before return.
        dt_reaper = std::jthread([owner = std::move(triangulation)]() mutable { owner.reset(); });

        // Successor lists by counting sort on the parent: count out-degrees,
        // prefix sum in sigma order, scatter, then sort each short list by pi.
        std::vector<std::pair<const uint64_t*, const uint64_t*>> spans;
        std::size_t edge_count = 0;
        for (const EdgeVec& buf : tls_edges) {
            edge_count += buf.size();
            constexpr std::size_t piece = std::size_t(1) << 16;
            for (std::size_t b = 0; b < buf.size(); b += piece)
                spans.emplace_back(buf.data() + b, buf.data() + std::min(buf.size(), b + piece));
        }
        if (edge_count > std::numeric_limits<uint32_t>::max())
            throw std::length_error("dpnn DAG has too many edges");
        std::unique_ptr<std::atomic<uint32_t>[]> cursor(new std::atomic<uint32_t>[N]);
        tbb::parallel_for(std::size_t(0), N, [&](std::size_t s) {
            cursor[s].store(0, std::memory_order_relaxed);
        });
        tbb::parallel_for(std::size_t(0), spans.size(), [&](std::size_t s) {
            for (const uint64_t* e = spans[s].first; e != spans[s].second; ++e)
                cursor[sigmaOfPi[static_cast<uint32_t>(*e >> 32)]].fetch_add(1, std::memory_order_relaxed);
        });
        std::vector<uint32_t> first_child(N + 1);
        {
            uint32_t offset = 0;
            for (std::size_t s = 0; s < N; ++s) {
                first_child[s] = offset;
                offset += cursor[s].load(std::memory_order_relaxed);
                cursor[s].store(first_child[s], std::memory_order_relaxed);
            }
            first_child[N] = offset;
        }
        children.resize(edge_count);
        tbb::parallel_for(std::size_t(0), spans.size(), [&](std::size_t s) {
            for (const uint64_t* e = spans[s].first; e != spans[s].second; ++e) {
                const uint32_t parent = sigmaOfPi[static_cast<uint32_t>(*e >> 32)];
                children[cursor[parent].fetch_add(1, std::memory_order_relaxed)] =
                    static_cast<uint32_t>(*e);          // child pi, for now
            }
        });
        cursor.reset();
        // Returning the edge buffers to the OS takes a few ms; do it off the
        // critical path, like the triangulation itself.
        std::jthread edge_reaper([bufs = std::move(tls_edges)]() mutable { bufs.clear(); });
        // Every adjacency is recorded once; a duplicate means a broken invariant.
        std::atomic<bool> has_dup{false};
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, N),
            [&](const tbb::blocked_range<std::size_t>& r) {
                for (std::size_t s = r.begin(); s != r.end(); ++s) {
                    uint32_t* const b = children.data() + first_child[s];
                    uint32_t* const e = children.data() + first_child[s + 1];
                    std::sort(b, e);
                    for (uint32_t* c = b; c != e; ++c)
                        if (c != b && *c == c[-1]) has_dup.store(true, std::memory_order_relaxed);
                    for (uint32_t* c = b; c != e; ++c) *c = sigmaOfPi[*c];
                }
            });
        if (has_dup.load(std::memory_order_relaxed))
            throw std::logic_error("dpnn recorded a successor edge twice");

        rank.resize(N);
        tbb::parallel_for(std::size_t(0), N, [&](std::size_t p) {
            rank[sigmaOfPi[p]] = static_cast<uint32_t>(p);
        });
        root = sigmaOfPi[0];
        finishNodes(pts, first_child);
    }
};

} // namespace

// ============================================================================
// Public API.
// ============================================================================
namespace dpnn {

static_assert(sizeof(Point) == 3 * sizeof(double), "Point must be three packed doubles");

struct NearestNeighbor::Impl {
    DpnnCore core;
    Impl(BuildInput pts, int threads, const GridOptions& grid) : core(pts, threads, grid) {}
};

static void check_grid(const GridOptions& grid) {
    if (grid.resolution > 1024)
        throw std::invalid_argument("dpnn: grid resolution above 1024");
    if (!(grid.extent > 0))
        throw std::invalid_argument("dpnn: grid extent must be positive");
}

NearestNeighbor::NearestNeighbor(const std::vector<Point>& points, int threads, const GridOptions& grid) {
    check_grid(grid);
    impl_ = std::make_unique<Impl>(BuildInput(points), threads, grid);
}

NearestNeighbor::NearestNeighbor(const double* xyz, std::size_t num_points, int threads,
                                 const GridOptions& grid) {
    check_grid(grid);
    impl_ = std::make_unique<Impl>(BuildInput(xyz, num_points), threads, grid);
}

NearestNeighbor::~NearestNeighbor() = default;
NearestNeighbor::NearestNeighbor(NearestNeighbor&&) noexcept = default;
NearestNeighbor& NearestNeighbor::operator=(NearestNeighbor&&) noexcept = default;

std::size_t NearestNeighbor::size() const { return impl_->core.size(); }

static void require_points(const NearestNeighbor& index) {
    if (index.size() == 0) throw std::logic_error("the dpnn index has no points");
}

std::uint32_t NearestNeighbor::query(const Point& p) const {
    require_points(*this);
    return impl_->core.nearest(Vec3(p[0], p[1], p[2]));
}

std::uint32_t NearestNeighbor::query(double x, double y, double z) const {
    require_points(*this);
    return impl_->core.nearest(Vec3(x, y, z));
}

std::vector<std::uint32_t> NearestNeighbor::query(const std::vector<Point>& queries,
                                                  bool parallel) const {
    std::vector<std::uint32_t> result(queries.size());
    query(queries, result.data(), parallel);
    return result;
}

void NearestNeighbor::query(const std::vector<Point>& queries, std::uint32_t* out,
                            bool parallel) const {
    if (!queries.empty()) require_points(*this);
    impl_->core.nearestBatch(queries.data(), queries.size(),
                             parallel, out);
}

std::vector<std::uint32_t> NearestNeighbor::query_knn(const Point& p, std::size_t k) const {
    if (k > size()) throw std::invalid_argument("k cannot exceed the number of indexed points");
    std::vector<std::uint32_t> result(k);
    if (k > 0) impl_->core.knnInto(Vec3(p[0], p[1], p[2]), k, result.data());
    return result;
}

std::vector<std::uint32_t> NearestNeighbor::query_knn(const std::vector<Point>& queries,
                                                      std::size_t k, bool parallel) const {
    std::vector<std::uint32_t> result(queries.size() * k);
    query_knn(queries, k, result.data(), parallel);
    return result;
}

void NearestNeighbor::query_knn(const std::vector<Point>& queries, std::size_t k,
                                std::uint32_t* out, bool parallel) const {
    if (k > size()) throw std::invalid_argument("k cannot exceed the number of indexed points");
    impl_->core.knnBatch(queries.data(), queries.size(), k,
                         parallel, out);
}

} // namespace dpnn
