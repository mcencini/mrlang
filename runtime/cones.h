// The row of a table that fits a voxel best: the largest |<d, s>| of all rows d, and the
// first of those that are equal (`NEAREST` in formula.h).
//
// The convention, and the search that scores every row, are BlochSim's
// (src/blochsim/_match.cu, src/blochsim/estimators/_dictionary.py), which already
// keeps only the best one so far and never the scores of a voxel with all.  As
// there and in Cauley et al., "Fast group matching for MR fingerprinting
// reconstruction" (MRM 2015), signals that are alike stand in a group with one signal
// for all of them.  What differs is how groups are left out.  Cauley leaves out those
// whose signal scores some fraction below the best one, which may lose the best row.
// Here a group is left out where none of its rows can win, so the answer is that of
// the search through all.  The bound is the triangle inequality for angles (cone trees:
// Ram and Gray, "Maximum inner-product search using cone trees", KDD 2012): where the
// group's signal c makes the angle a with the voxel, its rows are at most r from c and
// the best row so far is at b, no row of it is nearer than a - r, so it is needed
// only if a <= b + r, which is
//
//   |<c, s>|  >=  |s| cos(b + r)  =  B cos r - sqrt(|s|^2 - B^2) sin r
//
// with B the best score so far.  That holds for real and complex signals, as the angle
// between lines does not see a sign or a phase.  GROUP groups have a cone in the same way.
// It takes rows of norm one; others are all scored.

#ifndef MRLANG_CONES_H
#define MRLANG_CONES_H

#include "formula.h"

#include <cfloat>

#ifndef MRLANG_HD
#ifdef __CUDACC__
#define MRLANG_HD __host__ __device__ __forceinline__
#else
#define MRLANG_HD inline __attribute__((always_inline))
#endif
#endif

namespace mrlang_formula {

constexpr int GROUP = 64; // rows of a group, and groups looked at together

/// What `Table::turns` holds of a NEAREST table, one after another.  A signal is `n`
/// numbers T: K real parts, and with `parts` 2 the imaginary ones.  GROUP signals are
/// (n, GROUP) on the host, and (GROUP, n) on a card, so that a thread reads a signal from
/// one place.
template <class T> struct Cones {
  int64_t groups, panels, wide; // multiples of GROUP: rows, groups and panels
  int32_t K, parts, n;
  const T *rows;    // (groups, GROUP signals)
  const T *centres; // (panels, GROUP signals): one for each group
  const T *tops;    // (wide, GROUP signals): one for each panel
  const T *reach;   // (2, panels * GROUP): cos r, below; sin r, above
  const T *spans;   // as `reach`, of the panels
  const int32_t *order; // (groups, GROUP): which row it is; the last one fills up

  MRLANG_HD Cones(const T *from, int64_t count, int32_t n, int32_t parts)
      : groups((count + GROUP - 1) / GROUP), panels((groups + GROUP - 1) / GROUP),
        wide((panels + GROUP - 1) / GROUP), K(n / parts), parts(parts), n(n), rows(from),
        centres(rows + groups * GROUP * n), tops(centres + panels * GROUP * n),
        reach(tops + wide * GROUP * n), spans(reach + 2 * panels * GROUP),
        order(reinterpret_cast<const int32_t *>(spans + 2 * wide * GROUP)) {}

  /// CPU exhaustive search on a packed tile needs only rows and their order.
  Cones(const T *packed, const int32_t *indices, int64_t count, int32_t k, int32_t parts)
      : groups((count + GROUP - 1) / GROUP), panels(0), wide(0), K(k), parts(parts),
        n(k * parts), rows(packed), centres(nullptr), tops(nullptr), reach(nullptr),
        spans(nullptr), order(indices) {}

  MRLANG_HD explicit Cones(const Table &t)
      : Cones(reinterpret_cast<const T *>(t.turns), t.rows,
              narrow(t.shape) == NEAREST_PAIRED ? t.inputs / 2 : t.inputs,
              narrow(t.shape) == NEAREST_COMPLEX ? 2 : 1) {}

  /// Numbers of all of them.
  MRLANG_HD int64_t size() const {
    return (groups + panels + wide) * GROUP * n + 2 * (panels + wide) * GROUP + groups * GROUP;
  }
};

/// What a card holds of a table for images in double precision, in which it computes 32 to 64
/// times slower: the rows, one after another in the order of `cones`, and those cones in
/// single precision, of rows of which the longest has norm one.
struct Twice {
  const double *rows;
  Cones<float> cones;

  MRLANG_HD Twice(const double *from, int64_t count, int32_t n, int32_t parts)
      : rows(from),
        cones(reinterpret_cast<const float *>(from + (count + GROUP - 1) / GROUP * GROUP * n),
              count, n, parts) {}
  MRLANG_HD explicit Twice(const Table &t)
      : Twice(reinterpret_cast<const double *>(t.turns), t.rows,
              narrow(t.shape) == NEAREST_PAIRED ? t.inputs / 2 : t.inputs,
              narrow(t.shape) == NEAREST_COMPLEX ? 2 : 1) {}

  /// Doubles for all of it.
  MRLANG_HD int64_t size() const {
    return cones.groups * GROUP * cones.n + (cones.size() + 1) / 2;
  }
};

template <class T> struct Limits { // a card has no std::numeric_limits
  static constexpr T STEP = FLT_EPSILON, MOST = FLT_MAX;
  static constexpr int POWER = FLT_MAX_EXP - 2;
};
template <> struct Limits<double> {
  static constexpr double STEP = DBL_EPSILON, MOST = DBL_MAX;
  static constexpr int POWER = DBL_MAX_EXP - 2;
};

/// What rounding may do to a score, over the voxel's norm: a sum of n products is off
/// by n units of it at most, and so is that of the row it is compared with.
template <class T> MRLANG_HD T slack(int numbers) { return T(numbers + 4) * Limits<T>::STEP; }

/// The scores that the groups have to reach, for a voxel whose best score is `best`.
template <class T> struct Needed {
  T along, across, less;

  MRLANG_HD Needed(T best, T norm2, T error) {
    const T rest = norm2 - best * best;
    along = best;
    across = std::sqrt((rest > T(0) ? rest : T(0)) + T(8) * error * norm2);
    less = T(4) * error * std::sqrt(norm2);
  }
  MRLANG_HD T operator()(T cosine, T sine) const {
    return along * cosine - across * sine - less;
  }
};

/// A power of two that brings a number near one: scores are squares, and those of a
/// small image are none in single precision.
template <class T> MRLANG_HD T near_one(T largest) {
  constexpr int MOST = Limits<T>::POWER;
  if (!(largest > T(0) && largest <= Limits<T>::MOST))
    return T(1);
  const int e = -std::ilogb(largest); // std::frexp would write to a card's stack
  return std::ldexp(T(1), e < MOST ? e : MOST);
}

/// Whether the square of a norm is of something, and a number.
template <class T> MRLANG_HD bool something(T norm2) {
  return norm2 > T(0) && norm2 <= Limits<T>::MOST;
}

} // namespace mrlang_formula

#endif
