// What an interval does to pools that exchange magnetization: a free water with
// exchanging pools, a semisolid one, or both.
//
// The longitudinal magnetizations relax and exchange by the exponential of a
// matrix of rates, and so do the transverse ones.  The exponentials are
// BlochSim's closed forms, ported from its src/blochsim/_layout_complex.hpp:
// two_pool_step, transverse_step and three_pool_step.  They are written over
// the number type, so with Multi the same code is their derivative.  As there,
// two pools are computed in single precision, and three in double where their
// eigenvalues are apart.  More than one exchanging pool has no closed form:
// BlochSim leaves it to PyTorch's matrix_exp (its sequence/_pools.py), and here
// it is the same method, a series of the scaled matrix and squarings.
//
// A semisolid pool may also hold dipolar order (Provotorov's; see
// docs/design/dipolar-order.md), which an interval only lets decay.  BlochSim
// has none.
//
// What differs, and why:
//  - where two eigenvalues meet, the closed forms are 0 / 0.  BlochSim turns to
//    a series very close to that point (1e-12 for two pools, 1e-4 for three);
//    here the series is longer and used up to 1/4, because on the way there
//    derivatives, and second ones above all, lose their digits first;
//  - the two second pools do not exchange with each other, so three_pool_step
//    leaves out two entries that are zero.  A gradient runs back through the
//    same exponential along any matrix, so all nine are used here.

#ifndef MRLANG_POOLS_H
#define MRLANG_POOLS_H

#include <type_traits>

#include "common/multi.h"

// A function that is called, for what would be long in every place.
#ifdef __CUDACC__
#define MRLANG_HD_CALLED __host__ __device__ __noinline__
#else
#define MRLANG_HD_CALLED __attribute__((noinline))
#endif

namespace mrlang_pools {

using namespace mrlang;

/// Tables of operators.  A row is an interval: the n x n longitudinal operator,
/// the n magnetizations it lets grow, the m x m transverse one as pairs and what
/// is left of the dipolar order where there is some (`bound` is 2).  Row 0
/// is the state at rest, and with `rates` the last row holds what the
/// operators are the exponentials of.
struct Problem {
  const float *tissue;   // (properties, voxels)
  const float *along;    // (parts - 1, properties, voxels): directions
  const double *lengths; // (intervals), s
  const float *grad;     // backward: (parts, rows, entries, padded)
  float *out; // (rows, parts * entries, padded); backward (parts, properties, voxels)
  int64_t voxels, padded;
  int32_t intervals, exchanging, bound, parts, rates, backward;
};

template <class E, int n> struct Matrix {
  E at[n][n];
};

// cosh and sinh(r) / r by the square of r, up to a quarter: neither has a root.
template <class F, class E> MRLANG_HD void series(const E &s, E &cosine, E &scale) {
  cosine = s * F(1.0 / 132) + F(1);
  scale = s * F(1.0 / 156) + F(1);
  const F even[] = {F(1.0 / 90), F(1.0 / 56), F(1.0 / 30), F(1.0 / 12), F(1.0 / 2)};
  const F odd[] = {F(1.0 / 110), F(1.0 / 72), F(1.0 / 42), F(1.0 / 20), F(1.0 / 6)};
  for (int i = 0; i < 5; ++i) {
    cosine = s * cosine * even[i] + F(1);
    scale = s * scale * odd[i] + F(1);
  }
}

template <class N>
MRLANG_HD void lifted_series(const N &middle, const N &square, N &cosine, N &scale) {
  const N lift = exact_exp(middle);
  series<typename Innermost<N>::type>(square, cosine, scale);
  cosine = cosine * lift, scale = scale * lift;
}
template <class N> MRLANG_HD Complex<N> complex_exp(const Complex<N> &x) {
  const N size = exact_exp(x.re);
  return {size * exact_cos(x.im), size * exact_sin(x.im)};
}
template <class N>
MRLANG_HD void lifted_series(const Complex<N> &middle, const Complex<N> &square, Complex<N> &cosine,
                             Complex<N> &scale) {
  const Complex<N> lift = complex_exp(middle);
  series<typename Innermost<N>::type>(square, cosine, scale);
  cosine = cosine * lift, scale = scale * lift;
}
/// The series in the lanes that are near.
template <class W, class E>
MRLANG_HD void where_series(const W &near, const E &middle, const E &square, E &cosine, E &scale) {
  E c, k;
  lifted_series(middle, square, c, k);
  cosine = where_(near, c, cosine), scale = where_(near, k, scale);
}

/// exp(middle) times cosh and sinh(r) / r, with r^2 = square.  Two eigenvalues
/// that decay stay below one as exponentials of middle +- r.
template <class N> MRLANG_HD void halves(const N &middle, const N &square, N &cosine, N &scale) {
  using F = typename Innermost<N>::type;
  const auto near = primal(square) < F(0.25);
  if (all_(near))
    return lifted_series(middle, square, cosine, scale);
  const N root = exact_sqrt(where_(near, square * F(0) + F(1), square));
  const N upper = exact_exp(middle + root), lower = exact_exp(middle - root);
  cosine = (upper + lower) * F(0.5);
  scale = (upper - lower) * F(0.5) / root;
  if (mixed_(near))
    where_series(near, middle, square, cosine, scale);
}

// The principal root; the larger part is taken by a root and the smaller by a
// division, which loses no digits near the negative real axis.
template <class F> MRLANG_HD Complex<F> complex_sqrt(const Complex<F> &x) { // not of zero
  using C = typename Innermost<F>::type;
  const auto right = x.re >= C(0), below = x.im < C(0);
  const F size = exact_sqrt(x.re * x.re + x.im * x.im);
  const F large = exact_sqrt((size + where_(right, x.re, -x.re)) * C(0.5));
  const F small = where_(below, -x.im, x.im) / (large * C(2));
  return {where_(right, large, small),
          where_(below, -where_(right, small, large), where_(right, small, large))};
}
template <int K, class S>
MRLANG_HD Complex<Multi<K, S>> complex_sqrt(const Complex<Multi<K, S>> &x) {
  using F = typename Innermost<S>::type;
  const Complex<S> root = complex_sqrt(Complex<S>{x.re.v, x.im.v});
  const S half = F(0.5) / (root.re * root.re + root.im * root.im);
  Complex<Multi<K, S>> out;
  out.re.v = root.re, out.im.v = root.im;
  for (int k = 0; k < K; ++k) {
    out.re.d[k] = (x.re.d[k] * root.re + x.im.d[k] * root.im) * half;
    out.im.d[k] = (x.im.d[k] * root.re - x.re.d[k] * root.im) * half;
  }
  return out;
}

template <class N>
MRLANG_HD void halves(const Complex<N> &middle, const Complex<N> &square, Complex<N> &cosine,
                      Complex<N> &scale) {
  using F = typename Innermost<N>::type;
  const auto re = primal(square.re), im = primal(square.im);
  const auto near = re * re + im * im < F(0.0625);
  if (all_(near))
    return lifted_series(middle, square, cosine, scale);
  const Complex<N> root = complex_sqrt(where_(near, square * F(0) + F(1), square));
  const Complex<N> upper = complex_exp(middle + root), lower = complex_exp(middle - root);
  const N by = F(0.5) / (root.re * root.re + root.im * root.im);
  cosine = (upper + lower) * F(0.5);
  scale = by * ((upper - lower) * conj(root));
  if (mixed_(near))
    where_series(near, middle, square, cosine, scale);
}

// The transverse magnetization of free water alone.
template <class N>
MRLANG_HD Matrix<Complex<N>, 1> exponential(const Matrix<Complex<N>, 1> &x) {
  return {{{complex_exp(x.at[0][0])}}};
}

// two_pool_step on real numbers, transverse_step on complex ones.
template <class E> MRLANG_HD Matrix<E, 2> exponential(const Matrix<E, 2> &x) {
  using F = typename Innermost<E>::type;
  const E middle = (x.at[0][0] + x.at[1][1]) * F(0.5), gap = (x.at[0][0] - x.at[1][1]) * F(0.5);
  E cosine, scale;
  halves(middle, gap * gap + x.at[0][1] * x.at[1][0], cosine, scale);
  return {{{cosine + scale * gap, scale * x.at[0][1]}, {scale * x.at[1][0], cosine - scale * gap}}};
}

/// (exp(high) - exp(low)) / (high - low), the exponentials already taken.
template <class N>
MRLANG_HD N exp_difference(const N &low, const N &high, const N &exp_low, const N &exp_high) {
  using F = typename Innermost<N>::type;
  const N half = (high - low) * F(0.5);
  const N square = half * half;
  if (primal(square) < F(0.25)) {
    N cosine, scale;
    series<F>(square, cosine, scale);
    return exp_low * exact_exp(half) * scale;
  }
  return (exp_high - exp_low) / (high - low);
}

template <class N>
MRLANG_HD N product(const Matrix<N, 3> &left, const Matrix<N, 3> &right, int i, int j) {
  return left.at[i][0] * right.at[0][j] + left.at[i][1] * right.at[1][j] +
         left.at[i][2] * right.at[2][j];
}

/// A 3 x 3 matrix less its mean, and what its characteristic polynomial needs.
template <class N> struct Centred {
  using F = typename Innermost<N>::type;
  Matrix<N, 3> s;
  N third, minors, determinant;

  MRLANG_HD explicit Centred(const Matrix<N, 3> &x) : s(x) {
    const auto &a = x.at, &b = s.at;
    third = (a[0][0] + a[1][1] + a[2][2]) * F(1.0 / 3);
    for (int i = 0; i < 3; ++i)
      s.at[i][i] = a[i][i] - third;
    const N low = b[1][1] * b[2][2] - b[1][2] * b[2][1];
    minors = b[0][0] * (b[1][1] + b[2][2]) + low - b[0][1] * b[1][0] - b[0][2] * b[2][0];
    determinant = b[0][0] * low - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) +
                  b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
  }
};

// three_pool_step where the eigenvalues are close: the exponential's series,
// each power beyond the second made of lower ones.  As in BlochSim, 24 terms
// hold single precision up to a spread of 4 (see spread in _pools.py).
template <int TERMS, class N> MRLANG_HD Matrix<N, 3> by_series(const Centred<N> &c) {
  using F = typename Innermost<N>::type;
  const N none = c.third * F(0);
  N flat = none + F(1), linear = none, square = none;
  N sum_flat = flat, sum_linear = none, sum_square = none;
  F weight = F(1);
  for (int k = 1; k < TERMS; ++k) {
    const N next = flat - square * c.minors;
    flat = square * c.determinant;
    square = linear;
    linear = next;
    weight = weight / F(k);
    sum_flat = sum_flat + flat * weight;
    sum_linear = sum_linear + linear * weight;
    sum_square = sum_square + square * weight;
  }
  const N lift = exact_exp(c.third);
  Matrix<N, 3> out;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      N sum = sum_linear * c.s.at[i][j] + sum_square * product(c.s, c.s, i, j);
      if (i == j)
        sum = sum + sum_flat;
      out.at[i][j] = lift * sum;
    }
  return out;
}

// three_pool_step where they are apart: Newton's form of the polynomial through
// the exponential at the three roots.  In double, as in BlochSim.
template <class N> MRLANG_HD Matrix<N, 3> by_roots(const Matrix<N, 3> &x) {
  using F = typename Innermost<N>::type;
  const Centred<N> c(x);
  const N &third = c.third, &minors = c.minors, &determinant = c.determinant;
  const auto &a = x.at;
  Matrix<N, 3> out;
  const N radius = exact_sqrt(minors * F(-1.0 / 3));
  N argument = determinant * F(0.5) / (radius * radius * radius);
  constexpr F limit = 1.0 - 1e-16;
  if (primal(argument) > limit || primal(argument) < -limit)
    argument = argument * F(0) + (primal(argument) > F(0) ? limit : -limit);
  const N angle = exact_acos(argument) * F(1.0 / 3);
  const auto root = [&](F turn) { return radius * F(2) * exact_cos(angle - turn) + third; };
  // The angle is within [0, pi / 3], which orders them.
  constexpr F turn = F(2.09439510239319549231);
  const N high = root(F(0)), middle = root(turn), low = root(F(2) * turn);
  const N at_low = exact_exp(low), at_middle = exact_exp(middle), at_high = exact_exp(high);
  const N first = exp_difference(low, middle, at_low, at_middle);
  const N second = (exp_difference(middle, high, at_middle, at_high) - first) / (high - low);
  Matrix<N, 3> m = x, n = x;
  for (int i = 0; i < 3; ++i)
    m.at[i][i] = a[i][i] - low, n.at[i][i] = a[i][i] - middle;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      out.at[i][j] = first * m.at[i][j] + second * product(m, n, i, j);
      if (i == j)
        out.at[i][j] = out.at[i][j] + at_low;
    }
  return out;
}

template <class E, int n>
MRLANG_HD Matrix<E, n> multiplied(const Matrix<E, n> &a, const Matrix<E, n> &b) {
  Matrix<E, n> out;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      out.at[i][j] = a.at[i][0] * b.at[0][j];
      for (int k = 1; k < n; ++k)
        out.at[i][j] = out.at[i][j] + a.at[i][k] * b.at[k][j];
    }
  return out;
}

/// The exponential of a matrix whose norm is at most 2^halvings: its series, to
/// the power 9 in single and 12 in double precision, by cubes.
template <class E, int n>
MRLANG_HD_CALLED Matrix<E, n> by_squares(Matrix<E, n> x, int halvings) {
  using F = typename Innermost<E>::type;
  F scale = F(1);
  for (int i = 0; i < halvings; ++i)
    scale = scale * F(0.5);
  for (int i = 0; i < n * n; ++i)
    x.at[i / n][i % n] = x.at[i / n][i % n] * scale;
  const Matrix<E, n> square = multiplied(x, x), cube = multiplied(square, x);
  constexpr int CUBES = sizeof(F) == sizeof(float) ? 3 : 4;
  F weights[3 * CUBES + 1] = {F(1)};
  for (int k = 1; k <= 3 * CUBES; ++k)
    weights[k] = weights[k - 1] / F(k);
  Matrix<E, n> out = cube;
  for (int part = CUBES - 1; part >= 0; --part) {
    const F *w = weights + 3 * part;
    if (part == CUBES - 1)
      for (int i = 0; i < n * n; ++i)
        out.at[i / n][i % n] = out.at[i / n][i % n] * w[3];
    else
      out = multiplied(out, cube);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j)
        out.at[i][j] = out.at[i][j] + x.at[i][j] * w[1] + square.at[i][j] * w[2];
      out.at[i][i] = out.at[i][i] + w[0];
    }
  }
  for (int i = 0; i < halvings; ++i)
    out = multiplied(out, out);
  return out;
}

// An entry's size, real or complex, at most.
template <class N> MRLANG_HD double size_in_lane(const N &x, int w) {
  const auto value = primal(x);
  return fabs(Lane<decltype(+value)>::get(value, w));
}
template <class N> MRLANG_HD double size_in_lane(const Complex<N> &x, int w) {
  return size_in_lane(x.re, w) + size_in_lane(x.im, w);
}
template <class N> struct InDouble {
  using type = typename Lane<N>::type;
  static constexpr int COUNT = Lane<N>::COUNT;
  static MRLANG_HD type get(const N &x, int w) { return Lane<N>::get(x, w); }
  static MRLANG_HD void set(N &x, int w, const type &v) { Lane<N>::set(x, w, v); }
};
template <class N> struct InDouble<Complex<N>> {
  using type = Complex<typename Lane<N>::type>;
  static constexpr int COUNT = Lane<N>::COUNT;
  static MRLANG_HD type get(const Complex<N> &x, int w) {
    return {Lane<N>::get(x.re, w), Lane<N>::get(x.im, w)};
  }
  static MRLANG_HD void set(Complex<N> &x, int w, const type &v) {
    Lane<N>::set(x.re, w, v.re), Lane<N>::set(x.im, w, v.im);
  }
};

/// Every squaring doubles the rounding error of what does not decay, so long
/// intervals are computed in double precision, a voxel at a time.
template <class E, int n>
MRLANG_HD_CALLED Matrix<E, n> scaled_and_squared(const Matrix<E, n> &x) {
  using L = InDouble<E>;
  double norms[L::COUNT], most = 0;
  for (int w = 0; w < L::COUNT; ++w) {
    norms[w] = 0;
    for (int i = 0; i < n; ++i) {
      double row = 0;
      for (int j = 0; j < n; ++j)
        row += size_in_lane(x.at[i][j], w);
      norms[w] = row > norms[w] ? row : norms[w];
    }
    most = norms[w] > most ? norms[w] : most;
  }
  const auto halvings = [](double norm) {
    int count = 0;
    for (; norm > 1.0 && count < 60; norm *= 0.5)
      ++count;
    return count;
  };
  if (!(most > 16.0))
    return by_squares(x, halvings(most));
  Matrix<E, n> out;
  for (int w = 0; w < L::COUNT; ++w) {
    Matrix<typename L::type, n> one;
    for (int i = 0; i < n * n; ++i)
      one.at[i / n][i % n] = L::get(x.at[i / n][i % n], w);
    one = by_squares(one, halvings(norms[w]));
    for (int i = 0; i < n * n; ++i)
      L::set(out.at[i / n][i % n], w, one.at[i / n][i % n]);
  }
  return out;
}

template <class E, int n> MRLANG_HD Matrix<E, n> exponential(const Matrix<E, n> &x) {
  return scaled_and_squared(x);
}
template <class N>
MRLANG_HD Matrix<Complex<N>, 3> exponential(const Matrix<Complex<N>, 3> &x) {
  return scaled_and_squared(x);
}

template <class N> MRLANG_HD Matrix<N, 3> exponential(const Matrix<N, 3> &x) {
  using F = typename Innermost<N>::type;
  using L = Lane<N>;
  const Centred<N> c(x);
  const auto spread = primal(c.minors) * F(-2); // the sum of the squared eigenvalues of s
  const auto near = spread < F(1);
  Matrix<N, 3> out;
  if (all_(near) || mixed_(near))
    out = by_series<16>(c);
  if (all_(near))
    return out;
  for (int w = 0; w < L::COUNT; ++w) {
    if (Lane<decltype(+spread)>::get(spread, w) < 1.0)
      continue;
    Matrix<typename L::type, 3> one;
    for (int i = 0; i < 9; ++i)
      one.at[i / 3][i % 3] = L::get(x.at[i / 3][i % 3], w);
    one = by_roots(one);
    for (int i = 0; i < 9; ++i)
      L::set(out.at[i / 3][i % 3], w, one.at[i / 3][i % 3]);
  }
  return out;
}

/// The adjoint of the exponential's derivative at x, applied to g: the
/// derivative at the adjoint of x.
template <class N, int n>
MRLANG_HD Matrix<N, n> pulled(const Matrix<N, n> &x, const Matrix<N, n> &g) {
  using D = Multi<1, N>;
  Matrix<D, n> both;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      both.at[i][j] = {x.at[j][i], {g.at[i][j]}};
  both = exponential(both);
  Matrix<N, n> out;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      out.at[i][j] = both.at[i][j].d[0];
  return out;
}
template <class N, int n>
MRLANG_HD Matrix<Complex<N>, n> pulled(const Matrix<Complex<N>, n> &x,
                                       const Matrix<Complex<N>, n> &g) {
  using D = Multi<1, N>;
  Matrix<Complex<D>, n> both;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      both.at[i][j] = {{x.at[j][i].re, {g.at[i][j].re}}, {-x.at[j][i].im, {g.at[i][j].im}}};
  both = exponential(both);
  Matrix<Complex<N>, n> out;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      out.at[i][j] = {both.at[i][j].re.d[0], both.at[i][j].im.d[0]};
  return out;
}

/// Which pools there are beside the free water: `HELD` is 0 without a semisolid
/// one, 1 with one, and 2 with one that also holds dipolar order.
template <int EXCHANGING, int HELD> struct Pools {
  static constexpr bool BOUND = HELD > 0, DIPOLAR = HELD > 1;
  static constexpr int m = 1 + EXCHANGING, n = m + BOUND;
  static constexpr int PROPERTIES = 2 + 5 * EXCHANGING + 3 * BOUND + DIPOLAR;
  static constexpr int ENTRIES = n * n + n + 2 * m * m + DIPOLAR;

  /// Rates in 1/s and the magnetizations at rest.
  template <class N> struct Rates {
    Matrix<N, n> a;
    Matrix<Complex<N>, m> c;
    N rest[n];
    N dipolar; // none without its pool

    /// From T1, T2; each exchanging pool's fraction, exchange, T1, T2 and shift;
    /// the semisolid one's fraction, exchange, T1 and T1D.  Times in ms.
    MRLANG_HD explicit Rates(const N *t) {
      using F = typename Innermost<N>::type;
      const N none = t[0] * F(0);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          a.at[i][j] = none;
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
          c.at[i][j] = {none, none};
      const N *semisolid = t + 2 + 5 * EXCHANGING;
      N free = none + F(1);
      for (int i = 1; i < m; ++i)
        free = free - t[5 * i - 3];
      if constexpr (BOUND)
        free = free - semisolid[0];
      rest[0] = free;
      a.at[0][0] = F(-1000) / t[0];
      N loss = F(-1000) / t[1];
      // A pool leaves the free water at its own share of the exchange rate and
      // returns at the free water's, which keeps the total.
      for (int i = 1; i < m; ++i) {
        const N *pool = t + 5 * i - 3;
        const N out = pool[1] * pool[0], back = pool[1] * free;
        rest[i] = pool[0];
        a.at[0][0] = a.at[0][0] - out;
        a.at[0][i] = back, a.at[i][0] = out;
        a.at[i][i] = F(-1000) / pool[2] - back;
        loss = loss - out;
        c.at[0][i] = {back, none}, c.at[i][0] = {out, none};
        c.at[i][i] = {F(-1000) / pool[3] - back, pool[4] * F(-6.28318530717958647693)};
      }
      if constexpr (BOUND) {
        const N out = semisolid[1] * semisolid[0], back = semisolid[1] * free;
        rest[n - 1] = semisolid[0];
        a.at[0][0] = a.at[0][0] - out;
        a.at[0][n - 1] = back, a.at[n - 1][0] = out;
        a.at[n - 1][n - 1] = F(-1000) / semisolid[2] - back;
      }
      dipolar = none;
      if constexpr (DIPOLAR)
        dipolar = F(-1000) / semisolid[3];
      c.at[0][0] = {loss, none};
    }
  };
};

// Rates that act for a time, which is the same for every direction.
template <class E, int n, class F>
MRLANG_HD Matrix<E, n> lasting(const Matrix<E, n> &x, F seconds) {
  Matrix<E, n> out;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      out.at[i][j] = x.at[i][j] * seconds;
  return out;
}

// A number from its parts, and back.
template <class N> struct Parts {
  static constexpr int COUNT = 1;
  template <class G> static MRLANG_HD N make(G part) { return part(0); }
  template <class G> static MRLANG_HD void split(const N &x, G part) { part(0, x); }
};
template <int K, class F> struct Parts<Multi<K, F>> {
  static constexpr int COUNT = 1 + K;
  template <class G> static MRLANG_HD Multi<K, F> make(G part) {
    Multi<K, F> out;
    out.v = part(0);
    for (int k = 0; k < K; ++k)
      out.d[k] = part(1 + k);
    return out;
  }
  template <class G> static MRLANG_HD void split(const Multi<K, F> &x, G part) {
    part(0, x.v);
    for (int k = 0; k < K; ++k)
      part(1 + k, x.d[k]);
  }
};

// Env reads the numbers of its voxels from a row of them, and writes them.
template <class N, class P, class Env>
MRLANG_HD void load(const Problem &p, const Env &env, N *tissue) {
  for (int q = 0; q < P::PROPERTIES; ++q)
    tissue[q] = Parts<N>::make([&](int part) {
      return env.read(part ? p.along + ((part - 1) * P::PROPERTIES + q) * p.voxels
                           : p.tissue + q * p.voxels);
    });
}

/// The operators, and their derivatives where N has any.
template <class N, class P, class Env> MRLANG_HD void operators(const Problem &p, const Env &env) {
  using F = typename Innermost<N>::type;
  constexpr int n = P::n, m = P::m;
  N tissue[P::PROPERTIES];
  load<N, P>(p, env, tissue);
  const typename P::template Rates<N> rates(tissue);
  const auto put = [&](int64_t row, int entry, const N &x) {
    Parts<N>::split(x, [&](int part, auto v) {
      const int64_t at = row * p.parts + part;
      env.write(p.out + (at * P::ENTRIES + entry) * p.padded, v);
    });
  };
  const auto line = [&](int64_t row, const Matrix<N, n> &a, const N *grown,
                        const Matrix<Complex<N>, m> &c, const N &dipolar) {
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j)
        put(row, i * n + j, a.at[i][j]);
      put(row, n * n + i, grown[i]);
    }
    for (int i = 0; i < m * m; ++i) {
      put(row, n * n + n + 2 * i, c.at[i / m][i % m].re);
      put(row, n * n + n + 2 * i + 1, c.at[i / m][i % m].im);
    }
    if constexpr (P::DIPOLAR)
      put(row, P::ENTRIES - 1, dipolar);
  };
  line(0, lasting(rates.a, F(0)), rates.rest, lasting(rates.c, F(0)), rates.dipolar * F(0));
  for (int i = 0; i < p.intervals; ++i) {
    const Matrix<N, n> e = exponential(lasting(rates.a, F(p.lengths[i])));
    N grown[n];
    for (int k = 0; k < n; ++k) {
      grown[k] = rates.rest[k];
      for (int j = 0; j < n; ++j)
        grown[k] = grown[k] - e.at[k][j] * rates.rest[j];
    }
    N left = rates.dipolar;
    if constexpr (P::DIPOLAR)
      left = exact_exp(rates.dipolar * F(p.lengths[i]));
    line(1 + i, e, grown, exponential(lasting(rates.c, F(p.lengths[i]))), left);
  }
  if (p.rates) {
    N nothing[n];
    for (int k = 0; k < n; ++k)
      nothing[k] = rates.rest[k] * F(0);
    line(1 + p.intervals, rates.a, nothing, rates.c, rates.dipolar);
  }
}

/// The gradient by the tissue from that by the operators.
template <class N, class P, class Env> MRLANG_HD void gradient(const Problem &p, const Env &env) {
  using F = typename Innermost<N>::type;
  constexpr int n = P::n, m = P::m;
  N tissue[P::PROPERTIES];
  load<N, P>(p, env, tissue);
  const typename P::template Rates<N> rates(tissue);
  const int64_t rows = 1 + p.intervals + p.rates;
  const auto given = [&](int64_t row, int entry) {
    return Parts<N>::make([&](int part) {
      return env.read(p.grad + ((part * rows + row) * P::ENTRIES + entry) * p.padded);
    });
  };
  Matrix<N, n> by_a = lasting(rates.a, F(0));
  Matrix<Complex<N>, m> by_c = lasting(rates.c, F(0));
  N by_rest[n], by_dipolar = rates.dipolar * F(0);
  for (int k = 0; k < n; ++k)
    by_rest[k] = given(0, n * n + k);
  for (int row = 1; row <= p.intervals; ++row) {
    const F seconds = F(p.lengths[row - 1]);
    const Matrix<N, n> a = lasting(rates.a, seconds);
    const Matrix<N, n> e = exponential(a);
    Matrix<N, n> g;
    for (int i = 0; i < n; ++i) {
      const N grown = given(row, n * n + i);
      by_rest[i] = by_rest[i] + grown;
      for (int j = 0; j < n; ++j) {
        by_rest[j] = by_rest[j] - e.at[i][j] * grown;
        g.at[i][j] = given(row, i * n + j) - grown * rates.rest[j];
      }
    }
    g = pulled(a, g);
    Matrix<Complex<N>, m> h;
    for (int i = 0; i < m * m; ++i)
      h.at[i / m][i % m] = {given(row, n * n + n + 2 * i), given(row, n * n + n + 2 * i + 1)};
    h = pulled(lasting(rates.c, seconds), h);
    for (int i = 0; i < n * n; ++i)
      by_a.at[i / n][i % n] = by_a.at[i / n][i % n] + g.at[i / n][i % n] * seconds;
    for (int i = 0; i < m * m; ++i)
      by_c.at[i / m][i % m] = by_c.at[i / m][i % m] + h.at[i / m][i % m] * seconds;
    if constexpr (P::DIPOLAR)
      by_dipolar = by_dipolar + given(row, P::ENTRIES - 1) *
                                    exact_exp(rates.dipolar * seconds) * seconds;
  }
  // The rates are simple enough to differentiate a property at a time.
  using D = Multi<1, N>;
  for (int q = 0; q < P::PROPERTIES; ++q) {
    D moved[P::PROPERTIES];
    for (int o = 0; o < P::PROPERTIES; ++o)
      moved[o] = {tissue[o], {tissue[o] * F(0) + F(o == q)}};
    const typename P::template Rates<D> slope(moved);
    N sum = by_dipolar * slope.dipolar.d[0];
    for (int i = 0; i < n; ++i) {
      sum = sum + by_rest[i] * slope.rest[i].d[0];
      for (int j = 0; j < n; ++j)
        sum = sum + by_a.at[i][j] * slope.a.at[i][j].d[0];
    }
    for (int i = 0; i < m * m; ++i) {
      const auto &g = by_c.at[i / m][i % m];
      const auto &c = slope.c.at[i / m][i % m];
      sum = sum + g.re * c.re.d[0] + g.im * c.im.d[0];
    }
    Parts<N>::split(sum, [&](int part, auto v) {
      env.write_held(p.out + (part * P::PROPERTIES + q) * p.voxels, v);
    });
  }
}

/// Calls run(pass) with the pass that the problem needs, over
/// numbers of type Base.
template <class Base, class Run> int64_t pick(const Problem &p, Run run) {
  const auto for_pools = [&](auto pools) -> int64_t {
    using P = decltype(pools);
    if (p.backward)
      return p.parts == 1 ? run.template gradient<Base, P>()
                          : run.template gradient<Multi<1, Base>, P>();
    switch (p.parts) {
    case 1: return run.template operators<Base, P>();
    case 2: return run.template operators<Multi<1, Base>, P>();
    case 3: return run.template operators<Multi<2, Base>, P>();
    }
    return -1;
  };
  if (p.bound > 1)
    return p.exchanging == 0   ? for_pools(Pools<0, 2>{})
           : p.exchanging == 1 ? for_pools(Pools<1, 2>{})
                               : -1;
  if (p.exchanging == 1)
    return p.bound ? for_pools(Pools<1, 1>{}) : for_pools(Pools<1, 0>{});
  if (!p.bound)
    return -1;
  switch (p.exchanging) { // see `pools_held` in src/mrlang/_pools.py
  case 0: return for_pools(Pools<0, 1>{});
  case 2: return for_pools(Pools<2, 1>{});
  case 4: return for_pools(Pools<4, 1>{});
  }
  return -1;
}

} // namespace mrlang_pools

#endif
