// The update of Adam: BART's adam_update_apply (src/iter/iter6_ops.c) with the
// bias of the moments corrected as PyTorch does,
//
//   m += (1 - b1) (g - m);  v = b2 v + (1 - b2) w^2;  x -= step m / (scale sqrt(v) + eps)
//
// for real numbers in either precision; a complex array is one of twice as many.
// w is g, or for numbers that a constraint ties together their common size.
//
// The update, the projection onto the constraint and, where the objective is
// 1/2 <x, N x> - <x, b> + lam/2 |x|^2, the last step of its gradient are one
// pass.  The backends run it over numbers, over runs of an array whose moments
// are in half precision, and over the groups that a ball ties together.

#ifndef MRLANG_COMMON_ADAM_H
#define MRLANG_COMMON_ADAM_H

#include <limits>

#include "halves.h"
#include "ops.h"

namespace mrlang_solvers {

template <class T> struct Moments {
  T b1, b2, step, scale, eps, low, high; // b1 is one less beta1
  MRLANG_HD T first(T m, T g) const { return m + b1 * (g - m); }
  MRLANG_HD T second(T v, T square) const { return b2 * v + (T(1) - b2) * square; }
  /// x moved, `root` being that of v, and brought between the bounds.
  MRLANG_HD T moved(T x, T m, T root) const {
    const T y = x - step * m / (root * scale + eps);
    return y < low ? low : y > high ? high : y;
  }
};

/// At step t = 1, 2, ...
template <class T>
Moments<T> moments(double beta1, double beta2, double step, double eps, int64_t t,
                   double low = -HUGE_VAL, double high = HUGE_VAL) {
  const double first = 1 - std::pow(beta1, t), second = 1 - std::pow(beta2, t);
  return {T(1 - beta1), T(beta2), T(step / first), T(1 / std::sqrt(second)),
          T(eps),       T(low),   T(high)};
}

/// The gradient: an array, or `Fit`, q = N x being one, q - b + lam x.
template <class T, bool Fit> struct Gradients {
  const T *q, *b;
  T lam;
  MRLANG_HD T operator()(int64_t i, T x) const {
    if constexpr (Fit)
      return q[i] - b[i] + lam * x;
    else
      return q[i];
  }
};

/// Every number by itself.  Tied: with a size `w` that the host has made.
template <class T, bool Fit, bool Tied = false> struct Adam {
  static constexpr int In = 0, Out = 0;
  T *x, *m, *v;
  Gradients<T, Fit> slope;
  const T *w;
  Moments<T> by;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const T a = slope(i, x[i]), size = Tied ? w[i] : a;
    m[i] = by.first(m[i], a);
    v[i] = by.second(v[i], size * size);
    x[i] = by.moved(x[i], m[i], std::sqrt(v[i]));
  }
};

/// Both moments in half precision, of the second one its root (halves.h).  In
/// single precision and between two steps v grows by a thousandth at most, which
/// a half cannot always hold: so its root is rounded up or down by chance, and
/// right on average.  And none becomes zero that was not, being divided by.
struct Rounding {
  uint32_t t;
  MRLANG_HD float root(float r, int64_t i) const {
    uint32_t h = uint32_t(i) * 0x9e3779b9u + t * 0x85ebca6bu;
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h ^= h >> 12;
    // Half a unit in the last place of a number between 1 and 2 is 2^-11.
    return r * (1.0f + (float(int32_t(h)) * 0x1p-32f) * 0x1p-10f);
  }
  /// `r` in units of its run
  static MRLANG_HD uint16_t kept(float r) {
    constexpr float least = 0x1p-14f;
    return narrow(r > 0 && r < least ? least : r);
  }
};

/// The numbers a ball of `radius` ties together: C parts of an entry, and the
/// entries that `at` joins.  They share a second moment, so there is one a group.
template <class T, int C, bool Fit> struct Tied {
  T *x, *m, *v;
  Gradients<T, Fit> slope;
  Moments<T> by;
  T radius;
  Layout at;
  MRLANG_HD T within(T size2) const {
    constexpr T least = std::numeric_limits<T>::min();
    const T size = std::sqrt(size2);
    const T f = radius / (size > least ? size : least);
    return f < T(1) ? f : T(1);
  }
};

} // namespace mrlang_solvers

#endif
