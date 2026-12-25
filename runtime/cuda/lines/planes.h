// How a flat image that stays in a card's cache (plane.cuh) is laid out:
// how many blocks share a slice, with how many columns each, and whether that pays.
// Asked by the kernel's driver and by the planner (runtime/common/counts.h).

#ifndef MRLANG_LINES_PLANES_H
#define MRLANG_LINES_PLANES_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mrlang::planes {

/// Points of a slice, of all its coefficients, that still stay in the cache.
constexpr size_t MOST = size_t(1) << 19;

/// The places of the working memory that a launch of a pass over flat images fills: some
/// 10 us have to be little beside it.
constexpr size_t LAUNCH = size_t(1) << 22;

/// How many of `count` images that hold so many places each go together.
constexpr size_t together(size_t held, size_t count, size_t places = LAUNCH) {
  const size_t fit = places / held;
  return fit < 1 ? 1 : fit < count ? fit : count;
}

/// Bytes of half-done planes that a card keeps in its cache (6 MiB on an A40), where a
/// slice's blocks take some coils before they meet.
constexpr size_t KEPT = size_t(11) << 19;

/// What two blocks of 256 threads leave of a processor's registers: no third one.
constexpr int TOGETHER = 2;

/// Values of shared memory of a line kernel's block: its table, spread, and a tile of T
/// lines, which leaves room for that but with sixteen lines.
constexpr size_t shared_values(size_t P, size_t T) {
  return P * (T + 2) + (T < 16 ? 0 : P / 16);
}

/// What a line kernel's transform of length `n` costs a point, in steps of a radix of
/// two (transform.h): log2 of its power of two, and for each stage
/// of an odd factor m the m multiply-adds and the twiddle's four, where a step of two
/// takes about four.
inline double steps(int64_t n) {
  const int64_t odd = n / (n & -n);
  const double twos = std::log2(double(n / odd));
  if (odd == 1)
    return std::max(twos, 1.0);
  int64_t outer = odd;
  if (odd > 25) // MRLANG_LINES_ONCE
    for (int64_t a = 3; a < 32; a += 2)
      if (odd % a == 0 && odd <= a * a) {
        outer = a;
        break;
      }
  double all = (outer + 4) / 4.0;
  if (outer != odd)
    all += (odd / outer + 4) / 4.0;
  return twos + all;
}

/// Slices of `items` images of n0 x n1, zero-filled to P0 x P1, with `count`
/// coefficients that a matrix mixes, of so many coils.
struct Slices {
  size_t n0, n1, P0, P1, count, items, coils;
};

/// The blocks of a slice.
struct Laid {
  unsigned K = 0;      // blocks to a slice
  unsigned T0 = 0;     // columns to a block
  unsigned T1 = 0;     // rows of k-space at once
  unsigned turns = 0;  // rows one part after the other
  size_t tile = 0;     // values of shared memory for the lines of either axis
  size_t room = 0;     // bytes of shared memory
  size_t slices = 0;   // on the card at a time
  size_t rounds = 0;   // until all slices had their turn
  size_t some = 1;     // coils between two meetings
  size_t meetings = 0; // pairs of them, all in all
  bool pairs = false;  // two blocks share a processor
  double each = 0;     // a block's steps x points for one coil
  double cost = 0;     // of everything, in such steps of a block

  explicit operator bool() const { return K != 0; }
};

/// A table's values, spread (transform.h, `Roots::place`).
constexpr size_t table(size_t P) { return P - 1 + (P - 1) / 16 + 1; }

/// Two meetings of a slice's blocks, in the steps x points that one of two blocks on a
/// processor does meanwhile: 11 us, and 0.21 us for a thousand of these on an A40.  Alone
/// on its processor a block is twice as fast.  This gives the times of eight cases, 192^2 to
/// 512^2 with 1 and 4 coefficients, within 20 %, ms: 256 x 256^2, 8 coils 10.9 for 10.0,
/// zero-filled 128 x 192^2 6.5 and 6.4, 192 x 256^2 25.3 and 25.9.
constexpr double MEETING = 53e3;

inline Laid laid(const Slices &s, unsigned T) {
  Laid a;
  a.T0 = T;
  const size_t K = (s.n1 + T - 1) / T * s.count;
  size_t rows = (s.P0 + K - 1) / K;
  a.turns = 1;
  // As many lines at a time as of the other axis, or one row's.
  while (rows > 1 && rows * s.count > 8) {
    rows = (rows + 1) / 2;
    a.turns *= 2;
  }
  if (rows > s.P1)
    return {};
  a.T1 = unsigned(rows);
  a.K = unsigned(K);
  const auto lines = [](size_t P, size_t T) { return shared_values(P, T) - (P + P / 16); };
  a.tile = std::max(lines(s.P0, T), lines(s.P1, rows * s.count));
  a.room = 8 * (table(s.P0) + table(s.P1) + a.tile + s.n0 * T);
  a.each = 2 * (double(T * s.P0) * steps(int64_t(s.P0)) +
                double(rows * a.turns * s.count * s.P1) * steps(int64_t(s.P1)));
  return a;
}

/// The layout that takes the least time on a card of so many processors, or none.
/// `held(room)`: the blocks with so many bytes of shared memory that a processor holds.
///
/// All blocks of a slice wait for each other, so what counts is how evenly the
/// processors are filled.  None where they stand idle for more than a fifth of what they
/// could do: passes over all slices are faster then (A40, ms, planes and passes: rank 4, 128 x
/// 128^2, 128 of 168 blocks 16.4 and 14.8; 64 x 192^2, 96 of them 27.5 and 22.0).
template <class Held> Laid best(const Slices &s, size_t processors, Held held) {
  Laid found;
  if (s.count * s.n0 * s.n1 > MOST)
    return found;
  for (unsigned T = 8; T >= 4; T--) {
    Laid a = laid(s, T);
    if (!a)
      continue;
    const size_t most = size_t(std::min(held(a.room), TOGETHER)) * processors;
    a.slices = std::min(most / a.K, s.items);
    if (a.slices == 0)
      continue;
    a.rounds = (s.items + a.slices - 1) / a.slices;
    if (5 * s.items * a.K < 4 * a.rounds * most)
      continue;
    a.pairs = a.slices * a.K > processors;
    const size_t half = 8 * s.P0 * s.n1 * s.count * a.slices;
    a.some = std::clamp<size_t>(KEPT / half, 1, s.coils);
    a.meetings = a.rounds * ((s.coils + a.some - 1) / a.some);
    a.cost = double(a.meetings) * MEETING +
             double(a.rounds * s.coils) * a.each * (a.pairs ? 1.0 : 0.5);
    if (!found || a.cost < found.cost)
      found = a;
  }
  return found;
}

} // namespace mrlang::planes

#endif
