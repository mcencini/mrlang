// The passes of L-BFGS over real numbers of type T; what is remembered of earlier
// steps may be in half precision, in a unit of the array's own.
//
// The two loops of BART's `lbfgs` (src/iter/italgos.c) walk over a pair of the
// history at a time, once for a product and once for an update.  Here the loops
// run over numbers (Chen, Wang and Zhou, Large-scale L-BFGS using MapReduce, NIPS
// 2014): one pass makes the products of the gradient with the whole history, and
// one sums the direction.  So a step reads every pair twice instead of four times,
// and a card is asked twice instead of once a pair.

#ifndef MRLANG_COMMON_LBFGS_H
#define MRLANG_COMMON_LBFGS_H

#include <utility>

#include "halves.h"

namespace mrlang_solvers {

template <class T> struct Kept {
  T *p;
  MRLANG_HD T operator[](int64_t i) const { return p[i]; }
  MRLANG_HD void put(int64_t i, T a) const { p[i] = a; }
};

struct Rough {
  uint16_t *p;
  float unit, per; // per = 1 / unit
  /// For numbers no larger than `most`.
  static Rough of(uint16_t *p, double most) {
    const float unit = most > 1e-30 ? float(most / 65504) : 1.0f;
    return {p, unit, 1 / unit};
  }
  MRLANG_HD float operator[](int64_t i) const { return unit * widen(p[i]); }
  MRLANG_HD void put(int64_t i, float a) const { p[i] = narrow(per * a); }
};

/// a += f b
template <class T> struct Along {
  static constexpr int In = 0, Out = 0;
  T *a;
  const T *b;
  T f;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { a[i] += f * b[i]; }
};

/// x = from + f d
template <class T> struct Reach {
  static constexpr int In = 0, Out = 0;
  T *x;
  const T *from, *d;
  T f;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { x[i] = from[i] + f * d[i]; }
};

/// <g, d> and |g|^2
template <class T> struct Slopes {
  static constexpr int In = 0, Out = 2;
  const T *g, *d;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const T a = g[i];
    s[0] += S(a) * S(d[i]);
    s[1] += S(a) * S(a);
  }
};

/// old = g
template <class T, class H> struct Put {
  static constexpr int In = 0, Out = 0;
  const T *g;
  H old;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { old.put(i, g[i]); }
};

/// The pair of a step: s = t d and y = g - old, which is where y goes.  <s, y> and
/// |y|^2 of what is remembered, not of what was meant.
template <class T, class H> struct Remember {
  static constexpr int In = 0, Out = 2;
  const T *g, *d;
  H s, old, y;
  T t;
  template <class S> MRLANG_HD void operator()(int64_t i, S *o) const {
    const T before = old[i];
    y.put(i, g[i] - before);
    s.put(i, t * d[i]);
    const T a = s[i], b = y[i];
    o[0] += S(a) * S(b);
    o[1] += S(b) * S(b);
  }
};

/// <s_k, g> and <y_k, g> for K pairs
template <class T, class H, int K> struct Against {
  static constexpr int In = 0, Out = 2 * K;
  const T *g;
  H s[K], y[K];
  template <class S> MRLANG_HD void operator()(int64_t i, S *o) const {
    all(i, o, S(g[i]), std::make_integer_sequence<int, K>());
  }
  template <class S, int... k>
  MRLANG_HD void all(int64_t i, S *o, S a, std::integer_sequence<int, k...>) const {
    ((o[2 * k] += S(s[k][i]) * a, o[2 * k + 1] += S(y[k][i]) * a), ...);
  }
};

/// d = c from + sum_k a_k s_k + b_k y_k;  with Last also <g, d> and |d|^2
template <class T, class H, int K, bool Last> struct Aim {
  static constexpr int In = 0, Out = Last ? 2 : 0;
  const T *from, *g;
  T *d;
  T c;
  H s[K + 1], y[K + 1];
  T a[K + 1], b[K + 1];
  template <class S> MRLANG_HD void operator()(int64_t i, S *o) const {
    const T v = sum(i, std::make_integer_sequence<int, K>());
    if constexpr (Last) {
      o[0] += S(g[i]) * S(v);
      o[1] += S(v) * S(v);
    }
    d[i] = v;
  }
  template <int... k> MRLANG_HD T sum(int64_t i, std::integer_sequence<int, k...>) const {
    return ((c * from[i]) + ... + (a[k] * s[k][i] + b[k] * y[k][i]));
  }
};

} // namespace mrlang_solvers

#endif
