// Exercise the public API, including the two batch cutoffs and the scalar
// tail of the four-lane scan. Check distances independently of the DAG.
#include "dpnn/dpnn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Id = std::uint32_t;
using Points = std::vector<dpnn::Point>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid input was accepted");
}

double squared(const dpnn::Point& a, const dpnn::Point& b) {
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x*x + y*y + z*z;
}

// Squared distances to distinct central sites round to the same double.
// The branch behind the first skipped edge can contain the unique minimizer.
void checkNearlyCoincident() {
    constexpr double h = 0x1p-52;
    Points sites{{-1, 0, 0}, {0, 0, 0}, {h, 0, 0}, {2*h, 0, 0}, {1, 0, 0}};
    const Points q{{-.875, 8, 0}, {.875, 8, 0}, {0, 0, 0}, {h, 0, 0}, {2*h, 0, 0}};
    require(squared(q[1], sites[1]) == squared(q[1], sites[2]), "Invalid rounded-distance case");
    do {
        dpnn::NearestNeighbor index(sites, 1);
        require(index.size() == sites.size(), "Distinct near sites were merged");
        const auto batch = index.query(q, false);
        const auto ranked = index.query_knn(q, 3, false);
        for (std::size_t i = 0; i < q.size(); ++i) {
            std::vector<double> d;
            for (const auto& p : sites) d.push_back(squared(p, q[i]));
            std::sort(d.begin(), d.end());
            const auto id = index.query(q[i]);
            require(id < sites.size() && batch[i] == id && squared(sites[id], q[i]) == d[0],
                    "Rounded tie hid a nearer successor");
            const auto row = ranked.begin() + 3*i;
            for (int j = 0; j < 3; ++j) {
                require(row[j] < sites.size() && std::find(row, row+j, row[j]) == row+j &&
                        squared(sites[row[j]], q[i]) == d[j], "Rounded tie in ranked search");
            }
        }
    } while (std::next_permutation(sites.begin(), sites.end()));
}

// The grid has 64 cells per axis. Both x coordinates map to cell 23
// because (nextafter(x, 0) + 0.5) rounds up. A one-sided certificate
// at x would skip the second site even for a query exactly on that site.
void checkRoundedFace(bool pair) {
    std::mt19937_64 rng(27);
    std::uniform_real_distribution<double> unit(0.6, 0.9);
    const double x = 0.21875;
    Points points{{0, 0, 0}, {1, 1, 1}, {x, x, x}, {std::nextafter(x, 0.), x, x}};
    while (points.size() < 32768) points.push_back({unit(rng), unit(rng), unit(rng)});
    dpnn::GridOptions grid;
    grid.two_candidates = pair;
    dpnn::NearestNeighbor index(points, 4, grid);
    Points queries(8193);
    for (std::size_t i = 0; i < queries.size(); ++i) queries[i] = points[2 + i % 2];
    require(index.query(points[2]) == 2 && index.query(points[3]) == 3, "Rounded grid face");
    const auto ids = index.query(queries, false);
    for (std::size_t i = 0; i < queries.size(); ++i)
        require(ids[i] == 2 + i % 2, "Rounded grid face in batch");
}

void check(std::size_t n, int threads, bool flat, dpnn::GridOptions grid = {}) {
    std::mt19937_64 engine(137 + n);
    std::uniform_real_distribution<double> unit(0., 1.);
    Points points(n);
    points[0] = {0, 0, 0};
    points[1] = {1, 1, 1};
    // Several different sites in the same quantization bin.
    for (std::size_t i = 2; i < 18; ++i) points[i] = {0.5 + 1.e-8 * i, 0.5, 0.5};
    for (std::size_t i = 18; i < n; ++i) points[i] = {unit(engine), unit(engine), unit(engine)};
    points.push_back({-0., 0., -0.});
    points.push_back(points[7]);
    points.push_back(points[n - 1]);
    std::vector<double> xyz;
    for (const auto& p : points) xyz.insert(xyz.end(), p.begin(), p.end());
    auto index = flat ? dpnn::NearestNeighbor(xyz.data(), points.size(), threads, grid)
                      : dpnn::NearestNeighbor(points, threads, grid);
    std::vector<double>().swap(xyz);
    require(index.size() == n, "Incorrect deduplication");
    require(index.query(points[0]) == 0 && index.query(points[7]) == 7 &&
            index.query(points[n - 1]) == n - 1, "Wrong representative");
    points.resize(n);
    Points q(8201);
    for (std::size_t i = 0; i < q.size(); ++i) {
        auto sample = [&] { return 3 * unit(engine) - 1; };
        q[i] = {sample(), sample(), sample()};
        if (i % 5 == 0) q[i] = points[i % n];
        if (i % 7 == 0) {
            const double v = double(i % 65) / 32 - 0.5;
            q[i] = {v, std::nextafter(v, -1.), std::nextafter(v, 2.)};
        }
    }
    q[0] = {-0.5, 0.5, 1.5};
    q[1] = {1.5, -0.5, -0.5};
    q[2] = {0.5, 0.5, 0.5};
    std::vector<Id> scalar;
    for (const auto& p : q) scalar.push_back(index.query(p));
    for (bool parallel : {false, true}) {
        require(index.query(q, parallel) == scalar, "Batch and scalar disagree");
        std::vector<Id> output(q.size());
        index.query(q, output.data(), parallel);
        require(output == scalar, "Caller-owned output disagrees");
        index.query_knn(q, 1, output.data(), parallel);
        require(output == scalar, "Caller-owned output disagrees");
    }
    for (std::size_t size : {0, 1, 8191, 8192, 8193}) {
        const Points batch(q.begin(), q.begin() + size);
        const auto out = index.query_knn(batch, 1, false);
        require(out.size() == size && std::equal(out.begin(), out.end(), scalar.begin()),
                "Incorrect batch boundary");
    }

    // Check full ranked distances and distinctness. Different sites may
    // be equidistant, so allow any of the tied indices.
    q.resize(48);
    constexpr std::size_t k = 17;
    const auto knn = index.query_knn(q, k, false);
    std::vector<double> distances(n);
    for (std::size_t i = 0; i < q.size(); ++i) {
        for (std::size_t j = 0; j < n; ++j) distances[j] = squared(points[j], q[i]);
        std::partial_sort(distances.begin(), distances.begin() + k, distances.end());
        require(scalar[i] < n && squared(points[scalar[i]], q[i]) <= distances[0]*(1+1.e-12) + 1.e-300,
                "Nearest distance differs from exhaustive search");
        const auto row = knn.begin() + i*k;
        for (std::size_t j = 0; j < k; ++j) {
            require(row[j] < n && std::find(row, row+j, row[j]) == row+j, "Invalid k-NN result");
            require(std::abs(squared(points[row[j]], q[i]) - distances[j]) <= 1.e-12*distances[j] + 1.e-300,
                    "Ranked distance differs from exhaustive search");
        }
    }
}
} // namespace

int main() try {
    checkNearlyCoincident();
    rejects([] { dpnn::NearestNeighbor index(nullptr, 20, 4); });
    for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        Points p(8193);
        p.back()[2] = bad;
        rejects([&] { dpnn::NearestNeighbor index(p, 4); });
    }
    const dpnn::NearestNeighbor repeated(Points(16385, {1., 2., 3.}), 4);
    require(repeated.size() == 1 && repeated.query(0, 0, 0) == 0, "Identical sites");
    checkRoundedFace(false);
    checkRoundedFace(true);
    check(1031, 1, false);
    check(8192, 4, true);
    check(131073, 4, false);
    dpnn::GridOptions grid;
    grid.two_candidates = true;
    check(8192, 4, false, grid);
    grid.resolution = 31;
    grid.box_min = {0.23, -0.45, 0.32};
    grid.box_max = {1.7, 2.2, 1.35};
    check(8192, 4, true, grid);
    grid.resolution = 48;
    grid.two_candidates = false;
    check(8192, 4, false, grid);
    grid.resolution = -1;
    check(8192, 4, false, grid);
    std::cout << "Nearest-neighbor checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
