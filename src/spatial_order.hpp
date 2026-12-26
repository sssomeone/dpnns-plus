// Spatially stratified BRIO. Quantization only affects order. Equal codes
// are grouped before sampling so exact duplicates always stay together.
// Included inside the implementation namespace in dpnn.cpp.
struct SpatialKey {
    std::uint32_t code, row;
};
static std::uint32_t spread10(std::uint32_t x) {
    x = (x | x << 16) & 0x030000ff;
    x = (x | x << 8) & 0x0300f00f;
    x = (x | x << 4) & 0x030c30c3;
    return (x | x << 2) & 0x09249249;
}

// A Hilbert orientation consists of a cyclic axis permutation and three
// direction bits. Each table entry consumes three octants at a time.
struct HilbertTable {
    std::uint16_t entries[24][512];
    HilbertTable() {
        for (unsigned s = 0; s < 24; ++s)
            for (unsigned input = 0; input < 512; ++input) {
                unsigned axis = s >> 3, flips = s & 7, code = 0;
                for (int shift = 6; shift >= 0; shift -= 3) {
                    const unsigned bits = (input >> shift) ^ flips;
                    const unsigned x = axis, y = (axis + 1) % 3, z = (axis + 2) % 3;
                    const unsigned a = (bits >> x) & 1, b = a ^ ((bits >> y) & 1),
                                   c = b ^ ((bits >> z) & 1);
                    const unsigned oct = 4 * a + 2 * b + c;
                    code = code * 8 + oct;
                    switch (oct) {
                    case 0:
                        axis = z;
                        break;
                    case 1:
                    case 2:
                        axis = y;
                        break;
                    case 3:
                    case 4:
                        flips ^= (1u << y) | (1u << z);
                        break;
                    case 5:
                    case 6:
                        axis = y;
                        flips ^= (1u << x) | (1u << y);
                        break;
                    case 7:
                        axis = z;
                        flips ^= (1u << x) | (1u << z);
                        break;
                    }
                }
                entries[s][input] = std::uint16_t(((8 * axis + flips) << 9) | code);
            }
    }
    std::uint32_t operator()(std::uint32_t m) const {
        const unsigned a = entries[0][m >> 21];
        const unsigned b = entries[a >> 9][(m >> 12) & 511];
        const unsigned c = entries[b >> 9][(m >> 3) & 511];
        const unsigned d = entries[c >> 9][(m & 7) << 6];
        return ((a & 511) << 21) | ((b & 511) << 12) | ((c & 511) << 3) | ((d & 511) >> 6);
    }
};
// Three stable passes leave the result in aux. Prefix offsets are
// computed in block order so the parallel scatter needs no atomics.
static void spatialRadix(SpatialKey* data, SpatialKey* aux, std::size_t n) {
    constexpr std::size_t bins = 1024, stride = bins + 16, chunk = 32768;
    const std::size_t blocks = (n + chunk - 1) / chunk;
    RawVector<std::uint32_t> histogram(blocks * stride);
    for (unsigned pass = 0; pass < 3; ++pass) {
        const unsigned shift = pass * 10;
        tbb::parallel_for(std::size_t(0), blocks, [&](std::size_t b) {
            auto* counts = histogram.data() + stride * b;
            std::fill_n(counts, bins, 0);
            for (std::size_t i = b * chunk; i < std::min(n, (b + 1) * chunk); ++i)
                ++counts[(data[i].code >> shift) & (bins - 1)];
        });
        std::uint32_t pos = 0;
        for (std::size_t d = 0; d < bins; ++d)
            for (std::size_t b = 0; b < blocks; ++b) {
                auto& t = histogram[b * stride + d];
                std::uint32_t next = pos + t;
                t = pos;
                pos = next;
            }
        tbb::parallel_for(std::size_t(0), blocks, [&](std::size_t b) {
            auto* counts = histogram.data() + stride * b;
            for (std::size_t i = b * chunk; i < std::min(n, (b + 1) * chunk); ++i) {
                const auto k = data[i];
                aux[counts[(k.code >> shift) & (bins - 1)]++] = k;
            }
        });
        std::swap(data, aux);
    }
}

// Emit one representative per group in the next coarser level. All other
// points keep their relative order. A partial final group stays in its level.
static std::uint32_t stratifiedPosition(std::uint32_t i, std::uint32_t n, unsigned level = 0) {
    constexpr unsigned bits = 2;
    while (n >= 64) {
        const std::uint32_t next = n >> bits, block = i >> bits, mask = (1u << bits) - 1;
        if (block == next) return i;
        const std::uint32_t pick =
            std::uint32_t(mix64((std::uint64_t(level) << 32) + block + 20260811)) & mask;
        const std::uint32_t j = i & mask;
        if (j != pick) return next + i - block - (j > pick);
        i = block;
        n = next;
        ++level;
    }
    return i;
}

static std::vector<std::size_t> spatialOrder(BuildInput input, std::vector<Vec3>& pts,
                                             std::vector<int>& ids) {
    const std::size_t n = input.count;
    struct Bounds {
        double lo[3], hi[3];
        bool valid;
    };
    const double inf = std::numeric_limits<double>::infinity();
    const auto box = tbb::parallel_reduce(
        tbb::blocked_range<std::size_t>(0, n, 8192), Bounds{{inf, inf, inf}, {-inf, -inf, -inf}, true},
        [&](const auto& r, Bounds b) {
            for (std::size_t i = r.begin(); i < r.end(); ++i) {
                auto p = input[i];
                for (int d = 0; d < 3; ++d) {
                    b.valid &= std::isfinite(p[d]);
                    b.lo[d] = std::min(b.lo[d], p[d]);
                    b.hi[d] = std::max(b.hi[d], p[d]);
                }
            }
            return b;
        },
        [](Bounds a, Bounds b) {
            a.valid &= b.valid;
            for (int d = 0; d < 3; ++d) {
                a.lo[d] = std::min(a.lo[d], b.lo[d]);
                a.hi[d] = std::max(a.hi[d], b.hi[d]);
            }
            return a;
        });
    if (!box.valid) throw std::invalid_argument("dpnn input coordinates must be finite");
    double scale[3];
    for (int d = 0; d < 3; ++d) {
        const double width = box.hi[d] - box.lo[d];
        scale[d] = 1024 / std::max(width, 1.e-300);
    }
    RawVector<SpatialKey> keys(n), sorted(n);
    static const HilbertTable hilbert;
    tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n, 4096), [&](const auto& r) {
        for (std::size_t i = r.begin(); i < r.end(); ++i) {
            const double* p = input[i];
            auto digit = [&](int d) {
                const double x = (p[d] - box.lo[d]) * scale[d];
                // On overflow an axis can lose all ordering precision.
                // Only its key is used here; keep the original coordinates.
                return spread10(!(x > 0.) ? 0u : x >= 1023. ? 1023u : std::uint32_t(x));
            };
            const std::uint32_t xyz = digit(0) | (digit(1) << 1) | (digit(2) << 2);
            keys[i] = {hilbert(xyz), std::uint32_t(i)};
        }
    });
    spatialRadix(keys.data(), sorted.data(), n);
    // Do not split a run of identical keys between threads. Distinct
    // points in the same bin are ordered by full precision, then row.
    const std::size_t chunk = 4096, blocks = (n + chunk - 1) / chunk;
    std::vector<std::size_t> cuts(blocks + 1), offsets(blocks + 1);
    for (std::size_t b = 1; b < blocks; ++b) {
        auto pos = std::max(b * chunk, cuts[b - 1]);
        while (pos < n && sorted[pos - 1].code == sorted[pos].code) ++pos;
        cuts[b] = pos;
    }
    cuts[blocks] = n;
    auto less = [&](SpatialKey a, SpatialKey b) {
        auto p = input[a.row], q = input[b.row];
        for (int d = 0; d < 3; d++)
            if (p[d] != q[d]) return p[d] < q[d];
        return a.row < b.row;
    };
    auto same = [&](SpatialKey a, SpatialKey b) {
        auto p = input[a.row], q = input[b.row];
        return p[0] == q[0] && p[1] == q[1] && p[2] == q[2];
    };
    tbb::parallel_for(std::size_t(0), blocks, [&](std::size_t b) {
        std::size_t count = 0;
        auto end = cuts[b + 1];
        for (std::size_t i = cuts[b]; i < end;) {
            std::size_t j = i + 1;
            while (j < end && sorted[j].code == sorted[i].code) ++j;
            if (j - i > 1) {
                std::sort(sorted.begin() + i, sorted.begin() + j, less);
                std::size_t k = std::unique(sorted.begin() + i, sorted.begin() + j, same) - sorted.begin();
                for (std::size_t u = i; u < k; u++) keys[cuts[b] + count++] = sorted[u];
            } else
                keys[cuts[b] + count++] = sorted[i];
            i = j;
        }
        offsets[b + 1] = count;
    });
    for (std::size_t i = 0; i < blocks; ++i) offsets[i + 1] += offsets[i];
    const std::uint32_t count = std::uint32_t(offsets.back());
    pts.resize(count);
    ids.resize(count);
    tbb::parallel_for(std::size_t(0), blocks, [&](std::size_t b) {
        for (std::size_t i = offsets[b]; i < offsets[b + 1]; ++i) {
            const auto row = keys[cuts[b] + (i - offsets[b])].row;
            auto j = stratifiedPosition(std::uint32_t(i), count);
            const double* p = input[row];
            pts[j] = Vec3(p[0], p[1], p[2]);
            ids[j] = int(row);
        }
    });
    std::vector<std::size_t> levels{count};
    while (levels.back() >= 64) levels.push_back(levels.back() / 4);
    if (levels.back()) levels.push_back(0);
    std::reverse(levels.begin(), levels.end());
    return levels;
}
