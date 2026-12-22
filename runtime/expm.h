// Exponentials of many small matrices, and their first and second derivatives.
//
// Scaling and squaring around the Taylor polynomial of degree 8, as PyTorch's
// matrix_exp does for matrices this small, but written over the number type:
// with Dual numbers the same code is the derivative along a direction, and
// with Duals of Duals the second one.  PyTorch gets a derivative from the
// exponential of a matrix of twice the size.  The gradient needs nothing more:
// the adjoint of the derivative at X is the derivative at X^H.

#ifndef MRLANG_EXPM_H
#define MRLANG_EXPM_H

#include <type_traits>

#include "common/numbers.h"

namespace mrlang_expm {

using namespace mrlang;

constexpr int LARGEST = 3; // sizes with code of their own

/// `count` matrices of n x n doubles, or complex pairs of them.  With order 1
/// `in` holds the matrices, then the directions; with order 2 the matrices, two
/// directions, and the second along the first (or null).  `out` likewise.
struct Problem {
  const double *in;
  double *out;
  int64_t count;
  int32_t n, order, complex, moves; // whether that last part is given
};

/// How a number is made of plain ones: part `i` of the 2^ORDER of a matrix.
template <class N> struct Parts {
  static constexpr int ORDER = 0;
  using Plain = N;
  template <class F> static MRLANG_HD N make(F part, int at = 0) { return part(at); }
  template <class F> static MRLANG_HD void split(const N &x, F part, int at = 0) { part(at, x); }
  static MRLANG_HD const N &value(const N &x) { return x; }
};
template <class M> struct Parts<Dual<M>> {
  static constexpr int ORDER = Parts<M>::ORDER + 1;
  using Plain = typename Parts<M>::Plain;
  template <class F> static MRLANG_HD Dual<M> make(F part, int at = 0) {
    return {Parts<M>::make(part, at), Parts<M>::make(part, at + (1 << (ORDER - 1)))};
  }
  template <class F> static MRLANG_HD void split(const Dual<M> &x, F part, int at = 0) {
    Parts<M>::split(x.v, part, at);
    Parts<M>::split(x.d, part, at + (1 << (ORDER - 1)));
  }
  static MRLANG_HD const Plain &value(const Dual<M> &x) { return Parts<M>::value(x.v); }
};

template <class F> MRLANG_HD F scaled(F x, double by) { return x * by; }
template <class M> MRLANG_HD Dual<M> scaled(Dual<M> x, double by) {
  return {scaled(x.v, by), scaled(x.d, by)};
}
template <class N> MRLANG_HD Complex<N> scaled(Complex<N> x, double by) {
  return {scaled(x.re, by), scaled(x.im, by)};
}
template <class F> MRLANG_HD F shifted(F x, double by) { return x + by; }
template <class M> MRLANG_HD Dual<M> shifted(Dual<M> x, double by) {
  return {shifted(x.v, by), x.d};
}
template <class N> MRLANG_HD Complex<N> shifted(Complex<N> x, double by) {
  return {shifted(x.re, by), x.im};
}

/// E is a number, or a complex number of them.
template <class E, int n> struct Matrix {
  E at[n][n];

  MRLANG_HD Matrix operator*(const Matrix &b) const {
    Matrix out;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        E sum = at[i][0] * b.at[0][j];
        for (int k = 1; k < n; ++k)
          sum = sum + at[i][k] * b.at[k][j];
        out.at[i][j] = sum;
      }
    return out;
  }
  /// c0 + c1 X + c2 X^2 + c3 X^3
  static MRLANG_HD Matrix cubic(const Matrix *power, double c0, double c1, double c2, double c3) {
    Matrix out;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        out.at[i][j] = scaled(power[0].at[i][j], c1) + scaled(power[1].at[i][j], c2) +
                       scaled(power[2].at[i][j], c3);
        if (i == j)
          out.at[i][j] = shifted(out.at[i][j], c0);
      }
    return out;
  }
};

/// How often to halve a matrix of this norm: what the polynomial leaves out is
/// then below the rounding of double precision.
MRLANG_HD int halvings(double norm) {
  int s = 0;
  for (double left = norm; left > 0.125 && s < 60; left *= 0.5)
    ++s;
  return s;
}

/// X becomes its exponential; halve it `s` times first.
template <class E, int n> MRLANG_HD void exponential(Matrix<E, n> &x, int s) {
  double scale = 1.0;
  for (int i = 0; i < s; ++i)
    scale *= 0.5;
  Matrix<E, n> power[3];
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      power[0].at[i][j] = scaled(x.at[i][j], scale);
  power[1] = power[0] * power[0];
  power[2] = power[1] * power[0];
  const Matrix<E, n> fourth = power[1] * power[1];
  const Matrix<E, n> low = Matrix<E, n>::cubic(power, 1.0, 1.0, 1.0 / 2, 1.0 / 6);
  Matrix<E, n> high = Matrix<E, n>::cubic(power, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      high.at[i][j] = high.at[i][j] + scaled(fourth.at[i][j], 1.0 / 40320);
  x = fourth * high;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      x.at[i][j] = x.at[i][j] + low.at[i][j];
  for (int i = 0; i < s; ++i)
    x = x * x;
}

/// Reads one matrix (or a vector of them), exponentiates and writes it.  Env
/// reads and writes a plain number and has the largest of its lanes.
template <class N, int n, bool COMPLEX, class Env> MRLANG_HD void one(const Problem &p, Env env) {
  using P = Parts<N>;
  using F = typename P::Plain;
  constexpr int PARTS = 1 << P::ORDER, EACH = COMPLEX ? 2 : 1;
  const auto number = [&](int entry) {
    return P::make([&](int part) {
      return part == PARTS - 1 && part > 0 && !p.moves ? F{} : env.read(p, part, entry);
    });
  };
  const auto write = [&](const N &x, int entry) {
    P::split(x, [&](int part, const F &v) { env.write(p, part, entry, v); });
  };
  double norm = 0.0;
  const auto larger = [&](const F *row) {
    const double sum = env.largest(row, n * EACH);
    norm = sum > norm ? sum : norm;
  };
  if constexpr (COMPLEX) {
    Matrix<Complex<N>, n> x;
    for (int i = 0; i < n; ++i) {
      F row[2 * n];
      for (int j = 0; j < n; ++j) {
        const int entry = 2 * (i * n + j);
        x.at[i][j] = {number(entry), number(entry + 1)};
        row[2 * j] = P::value(x.at[i][j].re), row[2 * j + 1] = P::value(x.at[i][j].im);
      }
      larger(row);
    }
    exponential(x, halvings(norm));
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        write(x.at[i][j].re, 2 * (i * n + j)), write(x.at[i][j].im, 2 * (i * n + j) + 1);
  } else {
    Matrix<N, n> x;
    for (int i = 0; i < n; ++i) {
      F row[n];
      for (int j = 0; j < n; ++j) {
        x.at[i][j] = number(i * n + j);
        row[j] = P::value(x.at[i][j]);
      }
      larger(row);
    }
    exponential(x, halvings(norm));
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        write(x.at[i][j], i * n + j);
  }
}

/// Calls f.template operator()<N, n, COMPLEX>() for the problem's.
template <class F, template <class, int, bool> class Run, class... A>
int64_t pick(const Problem &p, A... args) {
  const auto by_size = [&](auto number, auto complex) -> int64_t {
    using N = decltype(number);
    constexpr bool COMPLEX = decltype(complex)::value;
    switch (p.n) {
    case 1: return Run<N, 1, COMPLEX>::run(p, args...);
    case 2: return Run<N, 2, COMPLEX>::run(p, args...);
    case 3: return Run<N, 3, COMPLEX>::run(p, args...);
    }
    return -1;
  };
  const auto by_field = [&](auto number) -> int64_t {
    return p.complex ? by_size(number, std::true_type{}) : by_size(number, std::false_type{});
  };
  switch (p.order) {
  case 0: return by_field(F{});
  case 1: return by_field(Dual<F>{});
  case 2: return by_field(Dual<Dual<F>>{});
  }
  return -1;
}

} // namespace mrlang_expm

#endif
