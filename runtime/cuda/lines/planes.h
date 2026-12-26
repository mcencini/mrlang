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
/// 10 us have to be little beside it, and the more images the oftener the function of the
/// middle comes from the cache.  A40, with 2^22, 2^23 and 2^24 places, ms: an iteration of CG,
/// 128 x 256^2, 6 coils, rank 4 58.7, 56.7, 56.3; 20 x 384^2, 8 coils 3.51, 3.37, 3.29.
constexpr size_t LAUNCH = size_t(1) << 23;

/// How many of `count` images that hold so many places each go together.
constexpr size_t together(size_t held, size_t count, size_t places = LAUNCH) {
  const size_t fit = places / held;
  return fit < 1 ? 1 : fit < count ? fit : count;
}

/// What two blocks of 256 threads leave of a processor's registers: no third one.
constexpr int TOGETHER = 2;

/// Bytes of shared memory a processor gives its blocks, a little less than there are.
constexpr size_t ROOM = 100 << 10;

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
  // The stages of `length_of`: one up to 7, three of at most 7 each, the two nearest each other.
  int64_t outer = odd, second = 1;
  if (odd > 7) {
    for (int64_t a = 7; outer == odd && a >= 3; a -= 2)
      for (int64_t b = a; outer == odd && b >= 3; b -= 2)
        if (odd % (a * b) == 0 && odd > a * b && odd <= a * b * b)
          outer = a, second = b;
    for (int64_t a = 3; outer == odd && a < 32; a += 2)
      if (odd % a == 0 && odd <= a * a)
        outer = a, second = odd / a;
  }
  double all = 0;
  for (const int64_t m : {outer, second, odd / (outer * second)})
    all += m > 1 ? (m + 4) / 4.0 : 0;
  return twos + all;
}

/// Slices of `items` images of n0 x n1, zero-filled to P0 x P1, with `count`
/// coefficients that a matrix mixes.
struct Slices {
  size_t n0, n1, P0, P1, count, items;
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
  bool pairs = false;  // two blocks share a processor
  double each = 0;     // a block's steps x points for one coil

  explicit operator bool() const { return K != 0; }
};

/// A table's values, spread (transform.h, `Roots::place`).
constexpr size_t table(size_t P) { return P - 1 + (P - 1) / 16 + 1; }

/// The blocks of a slice with T columns each.
inline Laid laid(const Slices &s, size_t T) {
  Laid a;
  a.T0 = unsigned(T);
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
  a.room = 8 * (table(s.P0) + (s.P1 == s.P0 ? 0 : table(s.P1)) + a.tile + s.n0 * T);
  a.each = 2 * (double(T * s.P0) * steps(int64_t(s.P0)) +
                double(rows * a.turns * s.count * s.P1) * steps(int64_t(s.P1)));
  return a;
}

/// Columns of a block: the first that lets a processor hold two blocks.  Half as many blocks
/// wait for each other with 16 as with 8, and a processor with one block idles while it
/// waits.  A40, 8 coils, ms with 16, 8, 6 and 4 columns, and by passes:
///
///     512 x 64^2   2.0    2.4     -      -      2.4
///     512 x 96^2   4.3    4.0     -      -      5.3
///     256 x 128^2  2.7    3.1     -      -      4.6
///     192 x 192^2  6.4 *  4.6     -      -      8.2
///     256 x 256^2   -    10.9    14.1   16.6   19.2
///     64 x 384^2    -    14.3 *  9.9     -     12.4
///     20 x 512^2    -     7.0 *   -      5.6    6.5     (* one block a processor)
///
/// 12, 7 and 5 are slower than 8 wherever 8 fits: columns are read in parts of 64 or 32
/// bytes.
#ifndef MRLANG_PLANE_COLUMNS /* a test may name one */
#define MRLANG_PLANE_COLUMNS 16, 8, 6, 4
#endif
constexpr size_t COLUMNS[] = {MRLANG_PLANE_COLUMNS};

/// The layout on a card of so many processors, or none.  `held(room)`: the blocks with so
/// many bytes of shared memory that a processor holds.
///
/// All blocks of a slice wait for each other, so what counts is how evenly the
/// processors are filled.  None where they stand idle for more than a fifth of what they
/// could do, or a quarter with two blocks each and no matrix: passes over all slices are
/// faster then (A40, ms, planes and passes: rank 4, 128 x 128^2, 128 of 168 blocks 16.4 and
/// 14.8; 64 x 192^2, 96 of them 27.5 and 22.2; zero-filled 192 x 256^2, 64 of 84 25.4 and 23.9,
/// 129 of 168 23.2).
template <class Held> Laid best(const Slices &s, size_t processors, Held held) {
  if (s.count * s.n0 * s.n1 > MOST)
    return {};
  const auto on = [&](size_t T, int blocks) -> Laid {
    Laid a = laid(s, T);
    if (!a || held(a.room) < blocks)
      return {};
    const size_t most = size_t(blocks) * processors;
    a.slices = std::min(most / a.K, s.items);
    if (a.slices == 0)
      return {};
    a.rounds = (s.items + a.slices - 1) / a.slices;
    const size_t idle = blocks == TOGETHER && s.count == 1 ? 4 : 5; // one part in so many
    if (idle * s.items * a.K < (idle - 1) * a.rounds * most)
      return {};
    a.pairs = a.slices * a.K > processors;
    return a;
  };
  for (const size_t T : COLUMNS)
    if (T < 16 || (s.P0 & (s.P0 - 1)) == 0) // slower with a factor of 3 (96^2)
      if (const Laid a = on(T, TOGETHER))
        return a;
  return on(8, 1);
}

} // namespace mrlang::planes

#endif
