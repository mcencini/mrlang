// Wavelet transforms of images of any size, in place.
//
// From BART, src/wavelet/wavelet.c: one step along one axis (wavelet_down3 and
// wavelet_up3, with `bandsize` and `coord`) and what it does at the edges.  A
// line of n entries becomes two bands of m = (n + L - 1) / 2 for a filter of
// L taps, a few more than n, so n need not be even.  For the analysis the line
// is continued by its mirror image; the synthesis leaves out what falls
// outside, and gives the line back exactly.
//
// The synthesis is therefore not the adjoint of the analysis.  Both adjoints
// are here too, since gradients need them: that of the synthesis is an
// analysis which continues the line by zeros, that of the analysis a synthesis
// which folds what falls outside back in.  So there are two functions, each
// with or without the mirror.
//
// PERIODIC continues the line by itself instead, into two bands of n / 2 for an
// even n.  The transform is then orthogonal if the filters are.
//
// Unlike BART's, a step works in place.  The coefficients of all levels are
// one array of the image's rank, coarsest band first along each axis, and a
// line is copied before its bands are written over it.  On a card the copy is
// in shared memory, one thread block per line, which runs the templates below.
// On the CPU the compiler writes the lines (LowerWavelet.cpp), and
// cpu/wavelet.cpp says in which order.

#pragma once

#include "common/lanes.h"
#include "common/team.h"

#include <cstdint>

namespace mrlang_wavelet {

using namespace mrlang;

constexpr int MAX_RANK = 8;
constexpr int MAX_TAPS = 16;
constexpr int MAX_LINE = 4096; // on a card: what fits in its shared memory

enum : int { SYNTHESIS = 1, MIRROR = 2, PERIODIC = 4 };

/// One axis at one level.  The low band is written at 0, the high one at
/// `high`; `extent` is the part of the array that is transformed.
struct Step {
  int64_t axis, n, high;
  int64_t extent[MAX_RANK];
};

struct Bank { // low-pass, then high-pass filter, `taps` each
  float f[2 * MAX_TAPS];
};

/// Entry k or k + 1.  A filter read at a place that is only known at run time is
/// copied to the thread's stack first, and that is memory of the card.
MRLANG_HD float tap(const Bank &bank, int k, int odd) { return odd ? bank.f[k + 1] : bank.f[k]; }

MRLANG_HD int band(int n, int taps, int mode) {
  return mode & PERIODIC ? n / 2 : (n + taps - 1) / 2;
}

/// c[j] = sum_r f[r] x[2 j + 1 - r].  `x` has room for `taps` entries on
/// either side.
template <int TAPS, class T, class Team, class Put>
MRLANG_TEAM void analysis(const Team &team, T *x, int n, const Bank &bank, int mode, Put put) {
  team.each(TAPS, [&](int i) {
    x[-1 - i] = mode & PERIODIC ? x[n - 1 - i] : mode & MIRROR ? x[i] : T{};
    x[n + i] = mode & PERIODIC ? x[i] : mode & MIRROR ? x[n - 1 - i] : T{};
  });
  team.sync();
  team.each(band(n, TAPS, mode), [&](int j) {
    T low{}, high{};
    MRLANG_EACH
    for (int r = 0; r < TAPS; ++r) {
      const T a = x[2 * j + 1 - r];
      low = low + bank.f[r] * a;
      high = high + bank.f[TAPS + r] * a;
    }
    put(j, low, high);
  });
}

/// The transpose: x[i] = sum_j f[2 j + 1 - i] c[j].
template <int TAPS, class T, class Team, class Put>
MRLANG_TEAM void synthesis(const Team &team, const T *low, const T *high, int n, const Bank &bank,
                           int mode, Put put) {
  const int m = band(n, TAPS, mode);
  auto outside = [&](int i) {
    T sum{};
    MRLANG_EACH
    for (int r = 0; r < TAPS; ++r) { // r = 2 j + 1 - i
      const int j = (i + r - 1) / 2;
      if ((i + r) % 2 && i + r > 0 && j < m)
        sum = sum + bank.f[r] * low[j] + bank.f[TAPS + r] * high[j];
    }
    return sum;
  };
  team.each(n, [&](int i) {
    T sum{};
    const int first = i / 2, odd = 1 - i % 2;
    MRLANG_EACH
    for (int q = 0; q < TAPS / 2; ++q) {
      const int j = first + q < m ? first + q : first + q - m; // m: periodic
      sum = sum + tap(bank, 2 * q, odd) * low[j] + tap(bank, TAPS + 2 * q, odd) * high[j];
    }
    if (mode & MIRROR) {
      if (i < TAPS)
        sum = sum + outside(-1 - i);
      if (n - 1 - i < TAPS)
        sum = sum + outside(2 * n - 1 - i);
    }
    put(i, sum);
  });
}

/// Calls f with the number of taps as a constant.  False: not a length there
/// is code for.
template <class F> bool with_taps(int taps, F f) {
  switch (taps) {
  case 2: f(std::integral_constant<int, 2>{}); return true;
  case 4: f(std::integral_constant<int, 4>{}); return true;
  case 8: f(std::integral_constant<int, 8>{}); return true;
  case 10: f(std::integral_constant<int, 10>{}); return true;
  }
  return false;
}

/// Where line b of a step begins; axes from `rank` on are left out.
MRLANG_HD int64_t line(const Step &s, int rank, const int64_t *stride, int64_t b) {
  int64_t at = 0;
  for (int d = rank - 1; d >= 0; --d)
    if (d != s.axis) {
      at += (b % s.extent[d]) * stride[d];
      b /= s.extent[d];
    }
  return at;
}

inline int64_t lines(const Step &s, int rank) {
  int64_t count = 1;
  for (int d = 0; d < rank; ++d)
    count *= d == s.axis ? 1 : s.extent[d];
  return count;
}

} // namespace mrlang_wavelet
