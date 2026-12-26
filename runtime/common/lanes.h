// The number type of code that works on one problem or on several at once.
//
// Code written for a type T runs with T = float on one problem, as a card's
// threads do, and with T = Lanes<W> on W problems of one size side by side,
// one in each lane of a vector register.  Where the problems differ in what
// they do, `select` chooses per lane and `any_lane` asks whether one is left.

#ifndef MRLANG_COMMON_LANES_H
#define MRLANG_COMMON_LANES_H

#include "complex.h"

#include <cmath>

namespace mrlang {

/// f in every lane.
template <class T> MRLANG_HD T all(float f) { return T{} + f; }

MRLANG_HD bool any_lane(bool m) { return m; }
MRLANG_HD float select(bool m, float a, float b) { return m ? a : b; }
MRLANG_HD float root(float a) { return std::sqrt(a); }
MRLANG_HD float size(float a) { return std::fabs(a); }

#if defined(__GNUC__) && !defined(__CUDACC__)

template <int W> struct Vector {
  typedef float type __attribute__((vector_size(4 * W)));
  typedef int mask __attribute__((vector_size(4 * W)));
};
template <int W> using Lanes = typename Vector<W>::type;

/// Lanes of a register at the instruction level compiled for.
#if defined(__AVX512F__)
constexpr int LANES = 16;
#elif defined(__AVX__)
constexpr int LANES = 8;
#else
constexpr int LANES = 4;
#endif

using Wide = Lanes<LANES>;
using WideMask = Vector<LANES>::mask;

MRLANG_HD bool any_lane(WideMask m) {
  int found = 0;
  for (int i = 0; i < LANES; ++i)
    found |= m[i];
  return found != 0;
}
MRLANG_HD Wide select(WideMask m, Wide a, Wide b) { return m ? a : b; }
MRLANG_HD Wide root(Wide a) {
  for (int i = 0; i < LANES; ++i)
    a[i] = std::sqrt(a[i]);
  return a;
}
MRLANG_HD Wide size(Wide a) { return a < 0 ? -a : a; }

#endif

} // namespace mrlang

#endif
