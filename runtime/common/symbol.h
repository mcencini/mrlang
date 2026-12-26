// What a Fourier transform makes of functions of finite differences: a number an
// entry of the spectrum, worked out where it is used.  See src/mrlang/_infimal.py.

#ifndef MRLANG_COMMON_SYMBOL_H
#define MRLANG_COMMON_SYMBOL_H

#include "complex.h"

#include <type_traits>

namespace mrlang_solvers {

/// With the eigenvalues a and b of two differences' G^H G.
enum { SYMBOL_BOTH, SYMBOL_SHARE, SYMBOL_REST };

constexpr int SYMBOL_AXES = 8;

/// Mirrors `_infimal._Problem`.
template <class T> struct Symbol {
  const T *tables; // axis after axis, what each of its entries adds to a, then to b
  int64_t shape[SYMBOL_AXES], size;
  double a, b; // what every entry has
  int32_t rank, kind, threads;

  /// a b / (a + b), a / (a + b) or 1 / (a + b), and zero where the sum is.
  template <int KIND> MRLANG_HD static T of(T a, T b) {
    const T sum = a + b, over = sum > 0 ? T(1) / (sum > 0 ? sum : T(1)) : T(0);
    return KIND == SYMBOL_BOTH ? a * b * over : KIND == SYMBOL_SHARE ? a * over : over;
  }

  /// The sums for the row of the last axis with this number.
  MRLANG_HD const T *row(int64_t i, T &x, T &y) const {
    x = T(a), y = T(b);
    const T *end = tables + size;
    const T *last = end -= 2 * shape[rank - 1];
    for (int k = rank - 2; k >= 0; --k) {
      const int64_t j = i % shape[k];
      i /= shape[k];
      end -= 2 * shape[k];
      x += end[j], y += end[shape[k] + j];
    }
    return last;
  }
};

/// f(an integral constant) for the kind of `s`.
template <class S, class F> void of_kind(const S &s, F f) {
  if (s.kind == SYMBOL_BOTH)
    f(std::integral_constant<int, SYMBOL_BOTH>{});
  else if (s.kind == SYMBOL_SHARE)
    f(std::integral_constant<int, SYMBOL_SHARE>{});
  else
    f(std::integral_constant<int, SYMBOL_REST>{});
}

} // namespace mrlang_solvers

#endif
