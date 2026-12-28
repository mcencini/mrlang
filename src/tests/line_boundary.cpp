// The native line-boundary functor, using host scalar operations. Every
// result is compared with independently indexed complex128 sums.
#include "common/line_boundary.h"
#include "common/rules.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace mrlang::line_boundary;
using C = std::complex<float>;
using D = std::complex<double>;

struct Algebra {
    C zero() const { return {}; }
    C add(C a, C b) const { return a + b; }
    C mul(C a, C b) const { return a * b; }
    C mul_conj(C a, C b) const { return a * std::conj(b); }
};

// Pack leading axes in a random order, with gaps and optional shared weights.
// Keep the strides outside the implementation under test for the reference.
template <std::size_t N>
std::pair<std::array<Index, N>, Index> strides(std::mt19937& rng, Index voxels,
                                              std::array<Index, N> shape, bool shared)
{
    std::array<Index, N> order{}, stride{};
    for (Index i = 0; i < N; ++i)
        order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    Index n = voxels;
    for (Index i : order) {
        if (shared && (rng() % 3 == 0))
            continue;
        stride[i] = n + rng() % 3;
        n += (shape[i] - 1) * stride[i];
    }
    return {stride, n};
}

C sample(std::mt19937& rng)
{
    std::uniform_real_distribution<float> d(-1, 1);
    return {d(rng), d(rng)};
}

void one(unsigned seed)
{
    std::mt19937 rng(seed);
    Index rows = 1 + rng() % 11, cols = 1 + rng() % 7;
    Index items = 1 + rng() % 5, voxels = 1 + rng() % 41;
    auto [w, nw] = strides(rng, voxels, std::array<Index, 3>{rows, cols, items}, true);
    auto [x, nx] = strides(rng, voxels, std::array<Index, 2>{cols, items}, false);
    Layout l{rows, cols, items, voxels, w[0], w[1], w[2], x[0], x[1]};
    assert(l.valid(nw, nx));
    assert(!l.valid(nw - 1, nx));
    assert(!l.valid(nw, nx - 1));
    std::vector<C> maps(nw), src(nx), adj(nx, C{999, 999});
    for (C& m : maps) {
        m = sample(rng);
        if (seed % 2 == 0)
            m = {m.real(), 0};
    }
    for (C& v : src)
        v = sample(rng);
    auto read = [&](Index j) { return maps.at(j); };
    std::vector<D> expected(nx);
    std::vector<bool> used(nx);
    D lhs{}, rhs{};
    for (Index r = 0; r < rows; ++r)
        for (Index t = 0; t < items; ++t)
            for (Index g = 0; g < voxels; ++g) {
                D reference{};
                C y = sample(rng);
                for (Index c = 0; c < cols; ++c) {
                    Index i = c * x[0] + t * x[1] + g;
                    Index j = r * w[0] + c * w[1] + t * w[2] + g;
                    reference += D(src[i]) * D(maps[j]);
                    expected[i] += D(y) * std::conj(D(maps[j]));
                    used[i] = true;
                }
                C actual = load(l, src.data(), read, Algebra{}, r, t, g);
                assert(std::abs(D(actual) - reference) <= 2e-6 * (1 + std::abs(reference)));
                store(l, adj.data(), read, Algebra{}, r, t, g, y, r != 0);
                lhs += std::conj(D(actual)) * D(y);
            }
    for (Index i = 0; i < nx; ++i) {
        if (!used[i]) {
            assert(adj[i] == C(999, 999)); // untouched gaps
            continue;
        }
        assert(std::abs(D(adj[i]) - expected[i]) <= 3e-6 * (1 + std::abs(expected[i])));
        rhs += std::conj(D(src[i])) * D(adj[i]);
    }
    assert(std::abs(lhs - rhs) <= 3e-5 * (1 + std::abs(lhs) + std::abs(rhs)));
}

void checkRules(unsigned seed)
{
    using namespace mrlang::rules;
    std::mt19937 rng(seed);
    Factor m, f, g, p, w;
    m.kind = Kind::Mix;
    f.kind = g.kind = Kind::FFT;
    p.kind = Kind::Pad;
    w.kind = Kind::Multiply;
    std::array<int64_t, 3> axes{1, 2, 3};
    std::shuffle(axes.begin(), axes.end(), rng);
    f.axes = {axes[0]};
    g.axes = {axes[1]};
    if (rng() % 2)
        g.axes.push_back(axes[2]);
    f.centred = g.centred = (rng() % 2 != 0);
    Factor mh = m, fh = f, gh = g, ph = p;
    mh.adjoint = fh.adjoint = gh.adjoint = ph.adjoint = true;
    Lines there, back, both, one, repeated, packed;
    assert(there.take({m, p, f, w, g}));
    assert(there.into == 0 && there.from < 0);
    assert(back.take({gh, w, fh, ph, mh}));
    assert(back.into < 0 && back.from == 4);
    assert(both.take({m, p, f, w, g, w, gh, w, fh, ph, mh}));
    assert(both.into == 0 && both.from == 10);
    int32_t part[11], stage[11];
    describe(both, 11, part, stage);
    assert(part[0] == int32_t(Part::Load) && stage[0] == 0);
    assert(part[10] == int32_t(Part::Tail) && stage[10] == 3);
    assert(!one.take({m, f}));
    assert(!repeated.take({m, f, w, f}));
    m.packed = true;
    assert(!packed.take({m, f, w, g}));
}

int main()
{
    for (unsigned seed = 926000; seed < 926512; ++seed)
        one(seed);
    for (unsigned seed = 926512; seed < 926768; ++seed)
        checkRules(seed);
    Layout l{8, 3, 4, 17, 51, 17, 0, 17, 51};
    assert(l.valid(408, 204));
    Layout alias = l;
    alias.image_item = 0;
    assert(!alias.valid(408, 204));
    alias = l;
    alias.map_row = 1;
    assert(!alias.valid(408, 204));
    alias = l;
    alias.map_row = unlimited;
    assert(!alias.valid(unlimited, 204));
    Bytes cost{};
    assert(fits(l, 1, 2, 32, sizeof(C), 8, 1024, cost));
    assert(cost.explicit_grid == 8 * 4 * 17 * sizeof(C));
    assert(cost.working == 2 * 32 * sizeof(C) + 8);
    assert(!fits(l, 1, 2, 32, sizeof(C), 8, 500, cost));
    assert(!fits(l, 8, 4, 32, sizeof(C), 0, unlimited, cost));
    assert(!fits(l, 1, 2, unlimited, sizeof(C), 0, unlimited, cost));
    assert(!fits(l, 1, 2, 32, sizeof(C), unlimited, unlimited, cost));
    assert(!fits(l, 0, 2, 32, sizeof(C), 0, unlimited, cost));
    std::array<C, 16> ranges{};
    assert(disjoint(ranges.data(), 8, ranges.data() + 8, 8, sizeof(C)));
    assert(disjoint(ranges.data() + 8, 8, ranges.data(), 8, sizeof(C)));
    assert(!disjoint(ranges.data(), 8, ranges.data() + 7, 8, sizeof(C)));
    assert(!disjoint(ranges.data() + 7, 8, ranges.data(), 8, sizeof(C)));
    assert(!disjoint(ranges.data(), 8, ranges.data(), 8, sizeof(C)));
    assert(!disjoint(ranges.data(), unlimited, ranges.data() + 8, 8, sizeof(C)));
    std::cout << "512 fresh dense-boundary checks, 256 randomized rule checks, and guards passed\n";
}
