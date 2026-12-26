# DPNNS-Plus

Code of the paper

> **Delaunay-Based Nearest Neighbor Search with Grid-Accelerated Queries and Parallel Construction**<br>
> Pengfei Wang, Shiqing Xin, Changhe Tu<br>
> [arXiv:2611.15320](https://arxiv.org/abs/2611.15320)

DPNNS-Plus is an accelerated version of DP-NNS
([code](https://github.com/sssomeone/DPNN), [paper](https://doi.org/10.1109/TPAMI.2025.3610211)):
exact nearest-neighbor and k-nearest-neighbor search for 3D points on the
successor DAG of an incremental Delaunay construction. It is fastest when the
data points lie on a surface and the queries fill the surrounding volume.
The implementation uses three complementary optimizations.

- **Parallel construction** uses a stratified Hilbert order and inserts
  points one BRIO level at a time. The default parallel path stores four
  site IDs and four opposite-face references in each 32-byte tetrahedron.
  Workers reserve successor slots as insertions commit. This produces the
  correct scan order without a separate edge sort.
- **Grid acceleration** uses insertion-time Delaunay neighbors to certify
  where queries in a cell can start and which outgoing edges they can skip.
  The construction-only tetrahedra and neighbor records are released before
  the constructor returns.
- **Batch locality** groups queries by Morton code. Large batches with a
  grid keep the full cell ID, use one counting pass and interleave eight
  walks per CPU thread. The first strictly closer successor still wins.

## Build

Requirements: a C++20 compiler, CMake ≥ 3.20, [CGAL](https://www.cgal.org/) ≥ 5.4
(with the Boost headers) and [oneTBB](https://github.com/oneapi-src/oneTBB).

```bash
# Ubuntu:  sudo apt install cmake libcgal-dev libboost-dev libtbb-dev
# conda:   conda install -c conda-forge cmake cgal-cpp tbb-devel
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/dpnn_example                     # 200K points on a torus, 1M queries
./build/dpnn_example points.xyz          # your points, one "x y z" per line
```

Tested on Ubuntu 22.04 (GCC 11) and Windows 11 (clang-cl). On Windows, put
`tbb12.dll` and `tbbmalloc.dll` on the `PATH` or next to the executable.

For an AVX2-capable target, add `-DDPNN_AVX2=ON` when configuring CMake
to enable four-lane scans. Leave this option off for a portable build.
To run the regression tests, configure with `-DDPNN_BUILD_TESTS=ON`,
build and run `ctest --test-dir build -C Release --output-on-failure`.

## Usage

```cpp
#include <dpnn/dpnn.hpp>

std::vector<dpnn::Point> points = ...;              // {x, y, z}
dpnn::NearestNeighbor index(points);                // parallel construction

std::uint32_t i = index.query({0.1, 0.2, 0.3});     // index of the nearest point
std::vector<std::uint32_t> nn  = index.query(queries, false);         // single-threaded batch
std::vector<std::uint32_t> knn = index.query_knn(queries, 8);  // 8 ids per query
```

The start grid covers the bounding box of the points scaled by 2 about its
center, with its resolution chosen from the number of points. When the queries
lie farther out, or for a finer grid, set it at construction; results do not
change, only the speed:

```cpp
dpnn::GridOptions grid;
grid.resolution = 96;    // cells per axis (0: from the size, -1: no grid)
grid.two_candidates = true; // optional, defaults to false
grid.extent = 10.0;      // grid box = data box scaled by 10 about its center
// or an explicit box: grid.box_min = {...}; grid.box_max = {...};
dpnn::NearestNeighbor index(points, /*threads=*/0, grid);
```

A single-threaded batch still uses spatial ordering. Call `query(p)`
directly for a single point. Results always refer to the input rows.
When multiple sites are exactly equidistant, the selected ID can depend
on the insertion order.

For nearly coincident sites a rounded tie could otherwise hide a closer
successor. During construction these sites share later branches of the
walk, in insertion order. Their coordinates and IDs remain distinct.
Queries use double-precision distances, so extreme scales can still
cause rounding, underflow or overflow.

For at most 4,194,304 distinct points, the ordinary grid on the compact
parallel path can use 4 bytes per cell (8 MiB at resolution 128). This
requires an even resolution of at least 16. Very long scan offsets round
down, so the walk may revisit some edges. The two-candidate option uses 8
bytes per cell and precomputes the continuation of both outcomes of the
first comparison. Above the point limit the ordinary grid uses 8 bytes.
The fallback grid builder streams two layers of corner paths per worker.

Coordinates remain double throughout. The 30-bit Hilbert key is for
ordering. In-sphere tests that the floating-point filter cannot resolve
use CGAL's exact predicates. Serial builds, unsupported sizes and
lower-dimensional inputs retain the CGAL construction path.

Link with `add_subdirectory(dpnns-plus)` and `target_link_libraries(app PRIVATE dpnn)`.
See `include/dpnn/dpnn.hpp` for the full interface.

## Citation

```bibtex
@article{wang2026delaunay,
  title   = {Delaunay-Based Nearest Neighbor Search with Grid-Accelerated Queries and Parallel Construction},
  author  = {Wang, Pengfei and Xin, Shiqing and Tu, Changhe},
  journal = {arXiv preprint arXiv:2611.15320},
  year    = {2026}
}

@article{10.1145/3811271,
  author = {Wang, Pengfei and Guo, Qinghao and Zhao, Haisen and Xin, Shiqing and Chen, Shuangmin and Tu, Changhe and Wang, Wenping},
  title = {Manifold k-NN: Accelerated k-NN Queries for Manifold Point Clouds},
  year = {2026},
  issue_date = {July 2026},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  volume = {45},
  number = {4},
  issn = {0730-0301},
  url = {https://doi.org/10.1145/3811271},
  doi = {10.1145/3811271},
  journal = {ACM Trans. Graph.},
  month = jul,
  articleno = {49},
  numpages = {12}
}

@ARTICLE{11165079,
  author={Wang, Pengfei and Song, Jiantao and Xin, Shiqing and Chen, Shuangmin and Tu, Changhe and Wang, Wenping and Wang, Jiaye},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  title={Efficient Nearest Neighbor Search Using Dynamic Programming},
  year={2025},
  volume={},
  number={},
  pages={1-16},
  keywords={Delaunay triangulation;density peak clustering;farthest point sampling;nearest neighbor search;voronoi diagram},
  doi={10.1109/TPAMI.2025.3610211}}
```

## License

MIT
