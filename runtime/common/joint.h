// Steps on groups of entries that share a number: one rule for all of them, on a processor
// and on a card.
//
// Such a step adds up something over the entries of a group, makes one or two factors of the
// sums, and does something to each entry with them.  A shrinkage adds up squares, its
// derivative at a point p those of p and the products with it.  What a step is stands here,
// once; how the groups are walked, each device says for all steps: `grouped` in
// cpu/solvers.cpp, a run of groups at a time, and `k_grouped` in cuda/solvers.cu, a thread for
// each group.
//
// A step G has
//   Two                whether it has two sums, or one, .x
//   point              an array that both loops read, or `NoPoint`
//   add(s, j, p)       the sums s with entry j, where the point is p
//   settle(s, by)      the factors.  by: of the threshold at the group's place, see Layout
//   put(j, c, p)       what the factors c do to entry j
//   gain(s, by)        what the group adds to a scalar, where one is asked for

#ifndef MRLANG_COMMON_JOINT_H
#define MRLANG_COMMON_JOINT_H

#include <limits>

#include "differences.h"
#include "passes.h"

namespace mrlang_joint {

using namespace mrlang_solvers;

struct NoPoint {
  MRLANG_HD cx operator[](int64_t) const { return {0, 0}; }
};

// --- how an entry is read -----------------------------------------------------------------

template <class W> struct Entry {
  W w;
  MRLANG_HD cx operator()(int64_t j) const { return w[j]; }
};
/// ... and put into `to` on the way
template <class W> struct Noted {
  W w;
  cx *to;
  MRLANG_HD cx operator()(int64_t j) const { return to[j] = w(j); }
};

// --- what is done with the factors --------------------------------------------------------

/// z = c z
struct Taken {
  cx *z;
  MRLANG_HD void operator()(int64_t j, real c, cx) const { z[j] = c * z[j]; }
};
/// z = (1 - c) z
struct Left {
  cx *z;
  template <class C> MRLANG_HD void operator()(int64_t j, C c, cx) const {
    z[j] = each_by(less(1, 1, c), z[j]);
  }
};
/// z = (1 - c) u,  u = c u
struct Apart {
  cx *z, *u;
  template <class C> MRLANG_HD void operator()(int64_t j, C c, cx) const {
    const cx a = u[j];
    z[j] = each_by(less(1, 1, c), a);
    u[j] = each_by(c, a);
  }
};
/// z = c.x z + c.y p
struct Leant {
  cx *z;
  MRLANG_HD void operator()(int64_t j, cx c, cx p) const {
    const cx b = z[j];
    z[j] = {c.x * b.x + c.y * p.x, c.x * b.y + c.y * p.y};
  }
};
/// f(entry, c), whatever the point is
template <class F> struct Told {
  F f;
  template <class C> MRLANG_HD void operator()(int64_t j, C c, cx) const { f(j, c); }
};

// --- the steps ----------------------------------------------------------------------------

/// c = t / max(|w|, t), so that shrinking w by t leaves (1 - c) w.  With `Pairs` an entry is
/// two real numbers, each with a c of its own.
template <class W, class F, bool Pairs = false> struct Shrink {
  static constexpr bool Two = Pairs;
  W w;
  F f;
  real t;
  NoPoint point = {};

  MRLANG_HD cx add(cx s, int64_t j, cx) const {
    const cx a = w(j);
    if constexpr (Pairs)
      return {s.x + a.x * a.x, s.y + a.y * a.y};
    else
      return {s.x + square<real>(a), 0};
  }
  static MRLANG_HD real part(real m, real own) {
    constexpr real SMALLEST = std::numeric_limits<real>::min();
    const real length = sqrt(m), least = own > SMALLEST ? own : SMALLEST;
    return own / (length > least ? length : least);
  }
  MRLANG_HD cx settle(cx s, cx by) const {
    return {part(s.x, t * by.x), Pairs ? part(s.y, t * by.y) : real(0)};
  }
  MRLANG_HD void put(int64_t j, cx c, cx p) const {
    if constexpr (Pairs)
      f(j, c, p);
    else
      f(j, c.x, p);
  }
  static MRLANG_HD real gain(cx, cx) { return 0; }
};

/// The derivative of a shrinkage by t at the point p, applied to w: c.x w + c.y p, see `Bend`.
/// `lift`: t where p is what the shrinkage returned, else 0.  Its gain is the derivative by t
/// of Re <w, the shrunk p>.
template <class P, class W, class F> struct Lean {
  static constexpr bool Two = true;
  P point;
  W w;
  F f;
  real t, lift;
  bool rest;

  MRLANG_HD cx add(cx s, int64_t j, cx a) const {
    return {s.x + square<real>(a), s.y + dot<real>(a, w(j))};
  }
  MRLANG_HD cx settle(cx s, cx by) const {
    const real length = sqrt(s.x);
    const Bend bend(s.x, s.y, length, length + by.x * lift, by.x * t, rest);
    return {bend.m, bend.d};
  }
  MRLANG_HD void put(int64_t j, cx c, cx p) const { f(j, c, p); }
  MRLANG_HD real gain(cx s, cx by) const {
    const real length = sqrt(s.x);
    return length > 0 && length + by.x * lift > by.x * t ? -by.x * s.y / length : real(0);
  }
};

template <class W, class F> Shrink<W, F> shrinking(W w, F f, double t) {
  return {w, f, static_cast<real>(t)};
}
template <class W, class F> Shrink<W, F, true> shrinking_pairs(W w, F f, double t) {
  return {w, f, static_cast<real>(t)};
}
template <class P, class W, class F>
Lean<P, W, F> leaning(P p, W w, F f, double t, double lift, bool rest) {
  return {p, w, f, static_cast<real>(t), static_cast<real>(lift), rest};
}

} // namespace mrlang_joint

#endif
