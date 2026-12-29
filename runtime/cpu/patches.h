// What is done to groups of patches of an image (docs/design/steps-on-patches.md), on the
// CPU: a list of steps on the array of a group, whose singular values each lowers for one way
// to unfold it.  Where the groups lie, and how they go back, is said by who calls it.
//
// The array of a group lies in one piece, and its rows are whole registers.  As many groups
// as a register has lanes are done together, whose small matrices are diagonalised side by
// side.

#pragma once

#include "matrices.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

Wide get(const float *from) {
  Wide a;
  std::memcpy(&a, from, sizeof a);
  return a;
}
void put(float *to, Wide a) { std::memcpy(to, &a, sizeof a); }

/// The sum of the lanes, by halves: `sum_` of common/numbers.h.
float sum(const Wide &x) {
  using Four = Lanes<4>;
  constexpr int FOURS = LANES / 4;
  Four v[FOURS];
  std::memcpy(v, &x, sizeof x);
  for (int half = FOURS / 2; half > 0; half /= 2)
    for (int i = 0; i < half; ++i)
      v[i] += v[i + half];
  return (v[0][0] + v[0][2]) + (v[0][1] + v[0][3]);
}

/// The array of one group: L entries of K patches, whose V numbers follow one another in
/// `wide` floats, of which `used` are whole registers; real parts, then imaginary ones.  What lies
/// along V is the longest side of a matrix: the voxels of a patch, or for one patch with fewer of
/// them its joint entries.
struct Sizes {
  int L, K, V, used, wide;
  /// Rows a multiple of 1 KiB apart would all want the same few places of the first cache.
  Sizes(int L, int K, int V)
      : L(L), K(K), V(V), used((V + LANES - 1) / LANES * LANES),
        wide(used % 256 ? used : used + LANES) {}
  int64_t floats() const { return 2 * half(); }
  int64_t half() const { return int64_t(L) * K * wide; }
};

/// The array as a matrix: row i has `parts` pieces of `used` floats.
struct Unfolded {
  int rows, parts;
  int64_t row, part, half;
  int used;
  Unfolded(const Sizes &s, bool along_L)
      : rows(along_L ? s.L : s.K), parts(along_L ? s.K : s.L),
        row(along_L ? int64_t(s.K) * s.wide : s.wide),
        part(along_L ? s.wide : int64_t(s.K) * s.wide), half(s.half()), used(s.used) {}
  int even() const { return (rows + 1) & ~1; }

  /// Lane g of G[i, j .. j + J) = row i of A times the conjugate of rows j .. of B.
  template <int J> void products(const float *A, const float *B, int i, int j, Z *G, int g) const {
    Wide re[J] = {}, im[J] = {};
    for (int s = 0; s < parts; ++s) {
      const float *a = A + i * row + s * part, *b = B + j * row + s * part;
      for (int v = 0; v < used; v += LANES) {
        const Wide x = get(a + v), y = get(a + half + v);
        for (int r = 0; r < J; ++r) {
          const Wide u = get(b + r * row + v), w = get(b + r * row + half + v);
          re[r] += x * u;
          re[r] += y * w;
          im[r] += y * u;
          im[r] -= x * w;
        }
      }
    }
    for (int r = 0; r < J; ++r) {
      Z &to = G[i * even() + j + r];
      to.x[g] += sum(re[r]), to.y[g] += sum(im[r]);
    }
  }

  /// Lane g of G += A B^H, on and below the diagonal.
  void products(const float *A, const float *B, Z *G, int g) const {
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j <= i; j += 4)
        up_to_four(i + 1 - j, [&](auto J) { products<decltype(J)::value>(A, B, i, j, G, g); });
    }
  }

  /// Rows i .. i + I of `to` (+)= lane g of S times `from`.
  template <int I>
  void times(const Z *S, int g, const float *from, float *to, int i, bool more) const {
    float x[I][MAX_K], y[I][MAX_K];
    for (int r = 0; r < I; ++r)
      for (int j = 0; j < rows; ++j)
        x[r][j] = S[(i + r) * even() + j].x[g], y[r][j] = S[(i + r) * even() + j].y[g];
    for (int s = 0; s < parts; ++s)
      for (int v = 0; v < used; v += LANES) {
        Wide re[I] = {}, im[I] = {};
        for (int j = 0; j < rows; ++j) {
          const float *f = from + j * row + s * part + v;
          const Wide a = get(f), b = get(f + half);
          for (int r = 0; r < I; ++r) {
            re[r] += x[r][j] * a;
            re[r] -= y[r][j] * b;
            im[r] += x[r][j] * b;
            im[r] += y[r][j] * a;
          }
        }
        for (int r = 0; r < I; ++r) {
          float *t = to + (i + r) * row + s * part + v;
          put(t, more ? get(t) + re[r] : re[r]);
          put(t + half, more ? get(t + half) + im[r] : im[r]);
        }
      }
  }
  void times(const Z *S, int g, const float *from, float *to, bool more = false) const {
    for (int i = 0; i < rows; i += 4)
      up_to_four(rows - i, [&](auto I) { times<decltype(I)::value>(S, g, from, to, i, more); });
  }

  template <class F> static void up_to_four(int n, const F &f) {
    n >= 4   ? f(std::integral_constant<int, 4>())
    : n == 3 ? f(std::integral_constant<int, 3>())
    : n == 2 ? f(std::integral_constant<int, 2>())
             : f(std::integral_constant<int, 1>());
  }

  void mirror(Z *G) const {
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < i; ++j)
        G[j * even() + i] = conj(G[i * even() + j]);
  }
};

/// Lowers the singular values of the array unfolded along one side by t.
struct Lowering {
  Unfolded u;
  float t;
  Matrices m; // which has the derivative for t, too
  Lowering(const Sizes &s, bool along_L, float t) : u(s, along_L), t(t), m(u.rows) {}

  Z *G() { return m.held.data(); }
  Z *Q() { return m.Q(u.rows); }

  /// Before the arrays x of all lanes, and for a derivative those of d, are taken.
  void begin(bool along) {
    std::fill_n(G(), u.even() * u.even(), Z{});
    if (along)
      std::fill_n(Q(), u.even() * u.even(), Z{});
  }
  void take(const float *x, int g) { u.products(x, x, G(), g); }
  void take(const float *x, const float *d, int g) {
    take(x, g);
    u.products(d, x, Q(), g);
    u.products(x, d, Q(), g);
  }
  /// G = S, and for a derivative Q = B.
  void solve(bool along) {
    u.mirror(G());
    if (along)
      u.mirror(Q());
    m.solve(u.rows, t, along);
  }
};

/// Steps one after the other, on the arrays of up to LANES groups.
struct Steps {
  const Sizes s;
  std::vector<Lowering> all;

  explicit Steps(const Sizes &s) : s(s) {}
  void lower(bool along_L, float t) { all.emplace_back(s, along_L, t); }

  /// What was made of the array of a lane.
  const float *made(int g) const { return x.at[g]; }

  /// `load(g, to)` gives the array of a lane, and `give(g, from)` takes what is made of it.
  /// One array after another as far as can be: they are read while they are in the cache.
  template <class Load, class Give> void run(int lanes, const Load &load, const Give &give) {
    x.make(s.floats());
    const int count = int(all.size());
    for (int a = 0; a <= count; ++a) {
      if (a < count)
        all[a].begin(false);
      for (int g = 0; g < lanes; ++g) {
        if (!a)
          load(g, x.at[g]);
        else
          x.write(g, [&](float *to) { times(a - 1, g, x.at[g], to); });
        if (a < count)
          continue;
        give(g, x.at[g]);
      }
      for (int g = 0; g < lanes && a < count; ++g)
        all[a].take(x.at[g], g);
      if (a < count)
        all[a].solve(false);
    }
  }

  /// The derivative at the arrays that `load` gives, along those of `load_along`: S D + B M
  /// for each step; or its adjoint, for which the steps are their own and come in the
  /// opposite order.
  template <class Load, class Along, class Give>
  void derivative(int lanes, bool back, const Load &load, const Along &load_along,
                  const Give &give) {
    const int count = int(all.size());
    points.resize(std::max(1, count));
    for (Arrays &p : points)
      p.make(s.floats());
    x.make(s.floats());
    for (int g = 0; g < lanes; ++g)
      load(g, points[0].at[g]), load_along(g, x.at[g]);
    const auto next = [&](int a) {
      for (int g = 0; g < lanes && a + 1 < count; ++g)
        times(a, g, points[a].at[g], points[a + 1].at[g]);
    };
    const auto along = [&](int a) {
      Lowering &q = all[a];
      q.begin(true);
      for (int g = 0; g < lanes; ++g)
        q.take(points[a].at[g], x.at[g], g);
      q.solve(true);
      for (int g = 0; g < lanes; ++g)
        x.write(g, [&](float *to) {
          times(a, g, x.at[g], to);
          q.u.times(q.Q(), g, points[a].at[g], to, true);
        });
    };
    for (int a = 0; a < count; ++a) {
      if (!back) {
        along(a);
      } else if (a + 1 < count) {
        all[a].begin(false);
        for (int g = 0; g < lanes; ++g)
          all[a].take(points[a].at[g], g);
        all[a].solve(false);
      }
      next(a);
    }
    for (int a = count - 1; a >= 0 && back; --a)
      along(a);
    for (int g = 0; g < lanes; ++g)
      give(g, x.at[g]);
  }

private:
  /// An array for every lane and one that is free, where the next one is written: that of
  /// the lane is the free one then.
  struct Arrays {
    std::vector<float> held;
    float *at[LANES + 1] = {};
    void make(int64_t size) {
      if (held.empty()) {
        held.resize((LANES + 1) * size);
        for (int g = 0; g <= LANES; ++g)
          at[g] = &held[g * size];
      }
    }
    template <class F> void write(int g, const F &f) {
      f(at[LANES]);
      std::swap(at[g], at[LANES]);
    }
  };
  Arrays x;
  std::vector<Arrays> points;

  void times(int a, int g, const float *from, float *to) {
    all[a].u.times(all[a].G(), g, from, to);
  }
};

} // namespace
