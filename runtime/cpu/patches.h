// What is done to groups of patches of an image (docs/design/steps-on-patches.md), on the
// CPU: a list of steps on the array of a group.  Each lowers its singular values for one way
// to unfold it, or the size of its numbers, or turns it by a matrix along an axis.  Where the
// groups lie, and how they go back, is said by who calls it.
//
// The array of a group lies in one piece, and its rows are whole registers.  As many groups
// as a register has lanes are done together, whose small matrices are diagonalised side by
// side.

#pragma once

#include "../block_steps.h"
#include "matrices.h"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

// Called for every register: as functions of their own they cost more than the arithmetic.
[[gnu::always_inline]] inline Wide get(const float *from) {
  Wide a;
  std::memcpy(&a, from, sizeof a);
  return a;
}
[[gnu::always_inline]] inline void put(float *to, const Wide &a) { std::memcpy(to, &a, sizeof a); }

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
///
/// Or the arrays of LANES groups together, each number beside those of the other groups: then
/// registers are full however short a line of a patch is.  `apart`: from one number of a group
/// to the next.
struct Sizes {
  int L, K, V, apart, used, wide;
  /// Rows a multiple of 1 KiB apart would all want the same few places of the first cache.
  /// Those of blocks side by side follow one another without a gap.
  Sizes(int L, int K, int V, bool together = false)
      : L(L), K(K), V(V), apart(together ? LANES : 1),
        used((V * apart + LANES - 1) / LANES * LANES),
        wide(used % 256 || together ? used : used + LANES) {}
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

/// Lowers the singular values of the array unfolded along one side by t, or multiplies them by a
/// function of them (`Shaped`).
struct Lowering {
  Unfolded u;
  float t;
  const float *shape;
  Matrices m; // which has the derivative for t, too
  Lowering(const Sizes &s, bool along_L, float t, const float *shape)
      : u(s, along_L), t(t), shape(shape), m(u.rows) {}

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
    if (shape)
      m.solve(u.rows, Shaped{shape, t}, along);
    else
      m.solve(u.rows, Soft{t}, along);
  }
};

/// Turns the array along one axis of a patch by a real matrix, `side` x `side`: entry i is
/// the sum over j of M[i, j] times entry j; or by its transpose.
struct Turning {
  Sizes s;
  int outer, side, stride, pitch; // of a patch: `outer` x `side` x `stride` numbers
  std::vector<float> across[2], down[2]; // M and its transpose, by rows and by columns
  Turning(const Sizes &s, const float *M, int side, int stride)
      : s(s), outer(s.V / side / stride), side(side), stride(stride * s.apart),
        pitch((side + LANES - 1) / LANES * LANES) {
    for (int back = 0; back < 2; ++back) {
      across[back].resize(side * side), down[back].resize(side * pitch);
      for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j)
          across[back][i * side + j] = down[back][j * pitch + i] =
              back ? M[j * side + i] : M[i * side + j];
    }
  }

  /// Whether it can be done in the place of the array: with one register after another.
  bool in_place() const { return stride % LANES == 0; }

  int numbers() const { return 2 * s.L * s.K; } // of rows: real parts, then imaginary ones

  /// Rows from r on that are done at once: as many as stay in the first cache.
  int some(int r) const {
    constexpr int64_t HELD = 16 << 10;
    const int64_t many = in_place() ? HELD / sizeof(float) / s.wide : 1;
    return int(std::clamp<int64_t>(many, 1, numbers() - r));
  }

  /// Row r of the array and so many more, in place.  A function of its own, as are the ways in
  /// and out of on_blocks.h: within the loop over blocks GCC runs out of registers (20 % slower
  /// with AVX2).
  [[gnu::noinline]] void in_registers(int r, int rows, float *x, bool back) const {
    x += int64_t(r) * s.wide;
    known_side([&](auto known) {
      constexpr int SIDE = decltype(known)::value;
      const int64_t line = int64_t(side) * stride, end = rows * s.wide;
      const auto every = [&](const auto &M) {
        // Two registers of lines at once share what is read of the matrix; 16 registers are
        // too few for that.
        constexpr bool PAIRS = LANES == 16;
        const std::integral_constant<int, 1> one;
        const std::integral_constant<int, 2> two;
        int64_t at = 0;
        for (; PAIRS && stride == LANES && at + 2 * line <= end; at += 2 * line)
          whole<SIDE>(two, x + at, line, M);
        for (; at < end; at += line) {
          int c = 0;
          for (; PAIRS && c + 2 * LANES <= stride; c += 2 * LANES)
            whole<SIDE>(two, x + at + c, LANES, M);
          for (; c < stride; c += LANES)
            whole<SIDE>(one, x + at + c, 0, M);
        }
      };
      // A matrix of 4 stays in registers.  Without fused products, spreading one of its numbers
      // takes as long as using it, whatever its side.
      if constexpr (SIDE == 4 || (SIDE && LANES == 4)) {
        Wide M[SIDE * SIDE];
        for (int i = 0; i < SIDE * SIDE; ++i)
          M[i] = across[back][i] - Wide{};
        every(M);
      } else {
        every(across[back].data());
      }
    });
  }

  /// Row r of the array.  What is written past the end of a line is replaced by the next one,
  /// and behind the patch by zeros: later rows come later.
  void operator()(int r, const float *from, float *to, bool back) const {
    const float *const x = from + int64_t(r) * s.wide;
    float *const y = to + int64_t(r) * s.wide;
    if (stride == 1)
      for (int o = 0; o < outer; o += 4)
        Unfolded::up_to_four(outer - o, [&](auto n) {
          lines<decltype(n)::value>(x + o * side, y + o * side, down[back].data());
        });
    else
      known_side([&](auto known) {
        for (int o = 0; o < outer; ++o)
          for (int i = 0; i < side; i += 4)
            Unfolded::up_to_four(side - i, [&](auto n) {
              const int64_t at = int64_t(o) * side * stride;
              entries<decltype(n)::value, decltype(known)::value>(x + at, y + at + i * stride,
                                                                  &across[back][i * side]);
            });
      });
    std::fill(y + s.V, y + s.used, 0.f);
  }

private:
  /// The usual sides have loops of their own.
  template <class F> void known_side(const F &f) const {
    side == 4   ? f(std::integral_constant<int, 4>())
    : side == 5 ? f(std::integral_constant<int, 5>())
    : side == 6 ? f(std::integral_constant<int, 6>())
    : side == 8 ? f(std::integral_constant<int, 8>())
                : f(std::integral_constant<int, 0>());
  }
  /// Registers of lines that lie side by side, `gap` from one register to the next.
  template <int SIDE, class Many, class Matrix>
  [[gnu::always_inline]] inline void whole(Many, float *x, int64_t gap, const Matrix &M) const {
    constexpr int N = Many::value;
    const int side = SIDE ? SIDE : this->side;
    Wide in[SIDE ? SIDE : 32][N];
    for (int j = 0; j < side; ++j)
      for (int n = 0; n < N; ++n)
        in[j][n] = get(x + j * stride + n * gap);
    for (int i = 0; i < side; i += 4)
      Unfolded::up_to_four(side - i, [&](auto many) {
        constexpr int I = decltype(many)::value;
        Wide sum[I][N] = {};
        for (int j = 0; j < side; ++j)
          for (int r = 0; r < I; ++r) {
            const Wide m = M[(i + r) * side + j] - Wide{};
            for (int n = 0; n < N; ++n)
              sum[r][n] += m * in[j][n];
          }
        for (int r = 0; r < I; ++r)
          for (int n = 0; n < N; ++n)
            put(x + (i + r) * stride + n * gap, sum[r][n]);
      });
  }
  /// Entries i .. i + I of the lines that lie side by side.
  template <int I, int SIDE> void entries(const float *x, float *y, const float *M) const {
    const int side = SIDE ? SIDE : this->side;
    for (int c = 0;;) {
      Wide sum[I] = {};
      for (int j = 0; j < side; ++j) {
        const Wide a = get(x + j * stride + c);
        for (int i = 0; i < I; ++i)
          sum[i] += M[i * side + j] * a;
      }
      for (int i = 0; i < I; ++i)
        put(y + i * stride + c, sum[i]);
      if (c + LANES >= stride)
        return;
      c = std::min(c + LANES, stride - LANES);
    }
  }
  /// N lines whose entries follow one another.
  template <int N> void lines(const float *x, float *y, const float *M) const {
    constexpr int MOST = 32;
    float made[N][(MOST + LANES - 1) / LANES * LANES];
    for (int c = 0; c < side; c += LANES) {
      Wide sum[N] = {};
      for (int j = 0; j < side; ++j) {
        const Wide m = get(M + j * pitch + c);
        for (int n = 0; n < N; ++n)
          sum[n] += x[n * side + j] * m;
      }
      for (int n = 0; n < N; ++n)
        put(made[n] + c, sum[n]);
    }
    for (int n = 0; n < N; ++n)
      std::memcpy(y + n * side, made[n], side * sizeof(float));
  }
};

/// Lowers the size of the numbers by t: that of all joint entries of a voxel together, or of
/// every number alone.  Or it multiplies them by a function of the size (`Shaped`).
struct Softening {
  Sizes s;
  float t;
  bool together;
  const float *shape;
  double slope = 0.;
  std::vector<float> keep, bend;
  Softening(const Sizes &s, float t, bool together, const float *shape)
      : s(s), t(t), together(together), shape(shape), keep(s.used), bend(s.used) {}

  /// In place; or for a derivative at x, of d in place.
  void operator()(float *x, float *d) {
    shape ? scale(Shaped{shape, t}, x, d) : scale(t, x, d);
  }

private:
  template <class Gain> void scale(const Gain f, float *x, float *d) {
    for (int one = 0; one < (together ? s.K : s.K * s.L); ++one) {
      Wide sum{};
      for (int v = 0; v < s.used; v += LANES) {
        Wide size{}, cross{};
        each_row(one, [&](int64_t r) {
          const Wide a = get(x + r + v);
          size += a * a;
          if (d)
            cross += a * get(d + r + v);
        });
        Wide a, b;
        sum += mrlang_block_steps::weights(size, cross, f, a, b);
        put(&keep[v], a), put(&bend[v], b);
      }
      slope += ::sum(sum);
      each_row(one, [&](int64_t r) {
        for (int v = 0; v < s.used; v += LANES)
          if (d)
            put(d + r + v, get(&keep[v]) * get(d + r + v) + get(&bend[v]) * get(x + r + v));
          else
            put(x + r + v, get(&keep[v]) * get(x + r + v));
      });
    }
  }

  /// The rows whose size is one: of a patch, or a single one.
  template <class F> void each_row(int one, const F &f) const {
    const int step = together ? s.K : s.L * s.K;
    for (int r = one; r < 2 * s.L * s.K; r += step) // real parts, then imaginary ones
      f(int64_t(r) * s.wide);
  }
};

/// Steps one after the other, on the arrays of up to LANES groups.
struct Steps {
  const Sizes s;
  enum Kind { LOWER, TURN, SOFTEN };
  struct Step {
    Kind kind;
    int number; // among those of its kind
    bool back;  // the transpose of a matrix
    float per;  // the derivative of its threshold for t
  };
  std::vector<Step> all;

  explicit Steps(const Sizes &s) : s(s) {}
  /// Thresholds are t times `per`, or with a `shape` it is that function of the sizes.
  void lower(bool along_L, float t, float per = 1.f, const float *shape = nullptr) {
    all.push_back({LOWER, int(lowerings.size()), false, per});
    lowerings.emplace_back(s, along_L, t * per, shape);
  }
  /// By a matrix, or with `back` by its transpose.
  void turn(const float *M, int side, int stride, bool back) {
    all.push_back({TURN, int(turnings.size()), back, 0.f});
    turnings.emplace_back(s, M, side, stride);
  }
  void soften(float t, float per, bool together, const float *shape) {
    all.push_back({SOFTEN, int(softenings.size()), false, per});
    softenings.emplace_back(s, t * per, together, shape);
  }

  /// Groups that are done together: small matrices are diagonalised side by side.  Without
  /// any, and with arrays of their own, one group after another stays in the cache.
  int lanes() const { return lowerings.empty() && s.apart == 1 ? 1 : LANES; }

  /// What was made of the array of a lane.
  const float *made(int g) const { return x.of(g); }
  /// The derivative of a step for t, times what it was taken along.
  double slope(int a) const {
    const Step &q = all[a];
    return q.per * (q.kind == LOWER    ? lowerings[q.number].m.slope
                    : q.kind == SOFTEN ? softenings[q.number].slope
                                       : 0.);
  }

  /// `load(g, count, to)` gives the array of a lane, or of so many that lie side by side, and
  /// `give(g, count, from)` takes what is made of it.
  /// One array after another as far as can be: they are read while they are in the cache.
  template <class Load, class Give> void run(int lanes, const Load &load, const Give &give) {
    x.make(s, this->lanes());
    const int count = int(all.size());
    for (int a = 0, before = -1;; before = a++) {
      const int first = a;
      while (a < count && all[a].kind != LOWER)
        ++a;
      for (int g = 0; g < x.many(lanes); ++g) {
        if (before < 0)
          x.take(g, lanes, load);
        else
          step(before, g, x);
        for (int q = first; q < a;)
          q = step(q, g, x);
        if (a == count)
          x.each(g, lanes, give);
      }
      if (a == count)
        return;
      solve(a, lanes, x, nullptr);
    }
  }

  /// The derivative at the arrays that `load` gives, along those of `load_along`, step by step;
  /// or its adjoint, for which the steps come in the opposite order: all but the matrices
  /// are their own.
  template <class Load, class Along, class Give>
  void derivative(int lanes, bool back, const Load &load, const Along &load_along,
                  const Give &give) {
    const int count = int(all.size());
    int last = count - 1; // where the array itself is asked for
    while (last >= 0 && all[last].kind == TURN)
      --last;
    points.resize(std::max(1, count - int(std::count_if(all.begin(), all.end(), [](const Step &q) {
                                 return q.kind == TURN;
                               }))));
    for (Arrays &p : points)
      p.make(s, this->lanes());
    x.make(s, this->lanes());
    const int groups = lanes;
    lanes = x.many(groups);
    for (int g = 0; g < lanes; ++g)
      points[0].take(g, groups, load), x.take(g, groups, load_along);
    int p = 0; // the array before step a
    for (int a = 0; a < count; ++a) {
      if (all[a].kind == TURN) {
        int next = a;
        for (int g = 0; g < lanes; ++g) {
          if (a < last)
            next = step(a, g, points[p]);
          if (!back)
            next = step(a, g, x);
        }
        a = std::max(a, next - 1);
        continue;
      }
      if (!back)
        along(a, lanes, points[p]);
      else if (a < last && all[a].kind == LOWER)
        solve(a, lanes, points[p], nullptr);
      if (a < last) {
        for (int g = 0; g < lanes; ++g)
          next(a, g, points[p].at[g], points[p + 1].at[g]);
        ++p;
      }
    }
    for (int a = count - 1; a >= 0 && back;)
      if (all[a].kind == TURN) {
        int next = a;
        for (int g = 0; g < lanes; ++g)
          next = step(a, g, x, true);
        a = next;
      } else
        along(a--, lanes, points[p--]);
    for (int g = 0; g < lanes; ++g)
      x.each(g, groups, give);
  }

private:
  std::vector<Lowering> lowerings;
  std::vector<Turning> turnings;
  std::vector<Softening> softenings;

  /// An array for every lane and one that is free, where the next one is written: that of
  /// the lane is the free one then.
  struct Arrays {
    std::vector<Wide>
        held; // begins where a register does: others lie across two lines of the cache
    float *at[LANES + 1] = {};
    int lanes = 0;
    bool together = false; // the first array is that of all lanes
    void make(const Sizes &s, int many) {
      if (held.empty()) {
        together = s.apart > 1, lanes = together ? 1 : many;
        const int all = together ? 1 : lanes + 1; // side by side every step is in place
        const int64_t apart = s.floats() + LANES; // a row is written past its end
        held.resize(all * apart / LANES);
        for (int g = 0; g < all; ++g)
          at[g] = reinterpret_cast<float *>(held.data()) + g * apart;
      }
    }
    int many(int groups) const { return together ? 1 : groups; }
    float *of(int g) const { return together ? at[0] + g : at[g]; }
    template <class Load> void take(int g, int groups, const Load &load) {
      if (together && groups < LANES)
        std::fill(held.begin(), held.end(), Wide{});
      each(g, groups, load);
    }
    /// f(first group, how many, their array) for array g.
    template <class F> void each(int g, int groups, const F &f) {
      f(g, together ? groups : 1, at[g]);
    }
    template <class F> void write(int g, const F &f) {
      f(at[g], at[lanes]);
      std::swap(at[g], at[lanes]);
    }
  };
  Arrays x;
  std::vector<Arrays> points;

  /// The matrices of step a, from arrays of all lanes; with d for a derivative.
  void solve(int a, int lanes, const Arrays &from, const Arrays *d) {
    Lowering &q = lowerings[all[a].number];
    q.begin(d);
    for (int g = 0; g < lanes; ++g)
      d ? q.take(from.at[g], d->at[g], g) : q.take(from.at[g], g);
    q.solve(d);
  }

  /// Step a on the array of a lane, and turns that follow one another at once: a row stays
  /// in the first cache.  Returns the next step.  `transposed`: the transposes, from the
  /// last to the first.
  int step(int a, int g, Arrays &on, bool transposed = false) {
    const Step &q = all[a];
    const int by = transposed ? -1 : 1;
    if (q.kind == SOFTEN)
      return softenings[q.number](on.at[g], nullptr), a + by;
    if (q.kind == LOWER) {
      Lowering &l = lowerings[q.number];
      on.write(g, [&](const float *from, float *to) { l.u.times(l.G(), g, from, to); });
      return a + by;
    }
    const auto turns = [&](int i) { return i >= 0 && i < int(all.size()) && all[i].kind == TURN; };
    const auto turn = [&](int i, int r, const float *from, float *to) {
      turnings[all[i].number](r, from, to, all[i].back != transposed);
    };
    const int rows = turnings[q.number].numbers();
    int end = a;
    if (s.apart > 1) {
      while (turns(end))
        end += by;
      for (int r = 0, some; r < rows; r += some) {
        some = turnings[q.number].some(r);
        for (int i = a; i != end; i += by)
          turnings[all[i].number].in_registers(r, some, on.at[g], all[i].back != transposed);
      }
      return end;
    }
    on.write(g, [&](const float *from, float *to) {
      for (int r = 0; r < rows; ++r)
        turn(a, r, from, to);
    });
    return a + by;
  }
  /// The same from one array to another, for a step that is no matrix along a patch.
  void next(int a, int g, const float *from, float *to) {
    if (all[a].kind == LOWER) {
      Lowering &l = lowerings[all[a].number];
      return l.u.times(l.G(), g, from, to);
    }
    std::memcpy(to, from, s.floats() * sizeof(float));
    Softening &q = softenings[all[a].number];
    const double before = q.slope;
    q(to, nullptr);
    q.slope = before;
  }

  /// S D + B M in the place of D, or the same of numbers.
  void along(int a, int lanes, const Arrays &from) {
    if (all[a].kind == SOFTEN) {
      for (int g = 0; g < lanes; ++g)
        softenings[all[a].number](from.at[g], x.at[g]);
      return;
    }
    solve(a, lanes, from, &x);
    Lowering &q = lowerings[all[a].number];
    for (int g = 0; g < lanes; ++g)
      x.write(g, [&](const float *d, float *to) {
        q.u.times(q.G(), g, d, to);
        q.u.times(q.Q(), g, from.at[g], to, true);
      });
  }
};

} // namespace
