// The atom of a dictionary that fits each voxel best: the largest |<d, s>| of all
// atoms d of norm one, and the first of those that are equal.
//
// The convention, and the search that scores every atom, are BlochSim's
// (src/blochsim/_match.cu, src/blochsim/estimators/_dictionary.py), which already
// keeps only the best atom so far and never the scores of a voxel with all atoms.  As
// there and in Cauley et al., "Fast group matching for MR fingerprinting
// reconstruction" (MRM 2015), atoms that are alike stand in a group with one signal
// for all of them.  What differs is how groups are left out.  Cauley leaves out those
// whose signal scores some fraction below the best one, which may lose the best atom.
// Here a group is left out where none of its atoms can win, so the answer is that of
// the search through all.  The bound is the triangle inequality for angles (cone trees:
// Ram and Gray, "Maximum inner-product search using cone trees", KDD 2012): where the
// group's signal c makes the angle a with the voxel, its atoms are at most r from c and
// the best atom so far is at b, no atom of it is nearer than a - r, so it is needed
// only if a <= b + r, which is
//
//   |<c, s>|  >=  |s| cos(b + r)  =  B cos r - sqrt(|s|^2 - B^2) sin r
//
// with B the best score so far.  That holds for real and complex signals, as the angle
// between lines does not see a sign or a phase.  GROUP groups have a cone in the same way.

#ifndef MRLANG_DICTIONARY_H
#define MRLANG_DICTIONARY_H

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define MRLANG_HD __host__ __device__ __forceinline__
#else
#define MRLANG_HD inline __attribute__((always_inline))
#endif

namespace mrlang_dictionary {

constexpr int GROUP = 64; // atoms of a group, and groups looked at together

/// Mirrored by _Problem in _dictionary.py.  T is float or double.  A signal is `K`
/// numbers, or with `parts` 2 the real parts of K and then the imaginary ones.
template <class T> struct Problem {
  // On the host (groups, parts, K, GROUP); on a card (groups, GROUP, parts, K), so that
  // a thread reads an atom from one place.
  const T *atoms;
  const T *centres;     // of GROUP groups at a time, laid out alike
  const T *reach;       // (2, groups up to a multiple of GROUP): cos r, below; sin r, above
  const T *tops;        // of GROUP * GROUP groups at a time: one for each panel of `centres`
  const T *spans;       // as `reach`, of the panels
  const T *over;        // (groups, GROUP): one over the norm that the atom had
  const int32_t *order; // (groups, GROUP): which atom it is; the last one fills up
  T *image;             // (outer, K, inner), complex or real
  int32_t *place;       // (outer, inner): where the atom stands in `atoms`, or null
  int32_t *index;       // (outer, inner): which atom it is, or null
  T *scale;             // (outer, inner) as the image: <d, s> / |d|, or null
  int64_t outer, inner, groups;
  int64_t first; // where atom 0 stands, for a voxel that no atom fits better
  int32_t K, parts, paired; // paired: whether the image is complex
  int32_t project;          // the image becomes scale x atom
  int32_t known;            // `place` is given, and nothing is searched
  int32_t whole;            // 1: every atom is scored, -1: never, 0: where that is faster
};

/// Mirrored by _Atoms in _dictionary.py: what is made of the atoms, for the host.
template <class T> struct Atoms {
  const T *given; // (count, K), complex with parts 2
  int64_t count, groups;
  int64_t first; // made, too
  int32_t K, parts;
  T *atoms, *centres, *reach, *tops, *spans, *over;
  int32_t *order;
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
/// by n units of it at most, and so is that of the atom it is compared with.
template <class T> MRLANG_HD T slack(int numbers) {
  return T(numbers + 4) * Limits<T>::STEP;
}

/// The scores that the groups have to reach, for a voxel whose best score is `best`.
template <class T> struct Needed {
  T along, across, less;

  MRLANG_HD Needed(T best, T norm2, T error) {
    const T rest = norm2 - best * best;
    along = best;
    across = std::sqrt((rest > T(0) ? rest : T(0)) + T(8) * error * norm2);
    less = T(4) * error * std::sqrt(norm2);
  }
  MRLANG_HD T operator()(T cosine, T sine) const { return along * cosine - across * sine - less; }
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

/// Of a voxel whose atom is known: what was asked for.  `d(k)` is a number of the atom.
template <class T, class D>
MRLANG_HD void finish(const Problem<T> &p, int64_t voxel, int32_t place, const D &d) {
  const int64_t o = voxel / p.inner, i = voxel % p.inner;
  const int each = p.paired ? 2 : 1;
  T *const image = p.image + each * (o * p.K * p.inner + i);
  const int64_t step = each * p.inner;
  if (p.place && !p.known)
    p.place[voxel] = place;
  if (p.index)
    p.index[voxel] = p.order[place];
  if (!p.scale && !p.project)
    return;
  T re = 0, im = 0;
  for (int k = 0; k < p.K; ++k) {
    const T a = d(k), x = image[k * step], y = p.paired ? image[k * step + 1] : T(0);
    re += a * x, im += a * y;
    if (p.parts == 2) {
      const T b = d(p.K + k);
      re += b * y, im -= b * x;
    }
  }
  if (p.scale) {
    p.scale[each * voxel] = re * p.over[place];
    if (p.paired)
      p.scale[2 * voxel + 1] = im * p.over[place];
  }
  if (!p.project)
    return;
  for (int k = 0; k < p.K; ++k) {
    const T a = d(k), b = p.parts == 2 ? d(p.K + k) : T(0);
    image[k * step] = a * re - b * im;
    if (p.paired)
      image[k * step + 1] = a * im + b * re;
  }
}

} // namespace mrlang_dictionary

#endif
