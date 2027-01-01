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
/// 10 us have to be little beside it, and the more images the oftener maps, image and function
/// come from the cache.  A40, with 2^23 and 2^24 places, ms: an iteration of CG, 128 x 256^2,
/// 6 coils, rank 4 55.8 and 55.4, 256 x 256^2, 8 coils 25.1 and 25.4; 20 x 384^2, 8 coils
/// 3.39 and 3.29.  2^22 took 2 to 4 % longer than 2^23, with slices ahead of coils.
constexpr size_t LAUNCH = size_t(1) << 23;

/// Planes across the rows of the memory that go as one: a sector of the cache, which holds a
/// place of each.  By itself a plane would have the card read four times what it takes.
constexpr size_t BESIDE = 4;

/// The coils and the items (slices or frames) of a launch.
struct Batch {
  size_t coils, items;
};

/// Blocks that a launch of the last pass should have at least, each with a few columns of
/// one image and all its coils: a card holds some 170 to 260 at a time, and stands half
/// idle with fewer.
constexpr size_t BLOCKS = 256;

/// How the images of `count` coefficients go together, each `wide` columns and `held`
/// places between the passes: all coils, which then read an image once and add up in the
/// cache, but only beside items enough for the blocks; then as many items as fit.
constexpr Batch together(size_t held, size_t count, size_t wide, size_t coils, size_t items,
                         size_t places = LAUNCH) {
  const auto fit = [places](size_t held, size_t of) {
    const size_t n = places / held;
    return n < 1 ? size_t(1) : n < of ? n : of;
  };
  const size_t blocks = count * ((wide + 7) / 8);
  const size_t wanted = (BLOCKS + blocks - 1) / blocks;
  const size_t some = fit(held * count * (wanted < items ? wanted : items), coils);
  return {some, fit(held * count * some, items)};
}

/// What two blocks of 256 threads leave of a processor's registers: no third one.
constexpr int TOGETHER = 2;

/// Historical estimate for offline counts without a target.
constexpr size_t ROOM = 100 << 10;

/// Bytes a block may have where a kernel asks for more than 48 KiB: Volta and later.
constexpr size_t OPT_IN = 99 << 10;

/// Shared-memory residency estimate used by both the cost model and
/// column staging. A cooperative launch still needs the kernel-specific
/// occupancy check. A zero optional limit supplies no additional bound.
struct Capacity {
  int shared = int(ROOM);
  int optin = 0;
  int blocks = 0;

  int held(double bytes, double reserved) const {
    if (!(bytes >= 1) || !(reserved >= 0) || shared <= 0 ||
        (optin > 0 && bytes > optin))
      return 0;
    const int resident = int(double(shared) / (bytes + reserved));
    return blocks > 0 ? std::min(blocks, resident) : resident;
  }
};

/// Values of shared memory of a line kernel's block: its table, spread, and a tile of T
/// lines, which leaves room for that but with sixteen lines.
constexpr size_t shared_values(size_t P, size_t T) {
  return P * (T + 2) + (T < 16 ? 0 : P / 16);
}

/// The second axis of a volume cut in two, for three trips through the card's memory in
/// place of five (cube.cuh): W values of it with the rows, S beside the first axis.
struct Cut {
  unsigned W = 0, S = 0;
  constexpr explicit operator bool() const { return W != 0; }
};

/// Places of a volume's readout that go through all coils together (strips.cuh): so many
/// that what waits between two passes is no more than one coil's volume, whole pieces of
/// memory.
constexpr size_t piece(size_t nx, size_t coils) {
  const size_t whole = nx / coils / 8 * 8, least = whole < 8 ? 8 : whole;
  return least < nx ? least : nx;
}

/// Columns beside each other in the pass along the first axis: a sector of the cache.
constexpr size_t CUT_COLUMNS = 4;

/// How many where a block's shared memory allows it: with P points along its axis and S
/// lines beside, two sectors for one.
constexpr size_t cut_columns(size_t P, size_t S, size_t most) {
  return 8 * shared_values(P, S * 2 * CUT_COLUMNS) <= most ? 2 * CUT_COLUMNS : CUT_COLUMNS;
}

/// None where the second axis has no such factors, a block would need more than the `most`
/// bytes it may have, or the volume is so small that its launches do not fill a card.
constexpr Cut cut_of(size_t P0, size_t P1, size_t P2, size_t most, size_t least = size_t(1) << 20) {
  if (P0 * P1 * P2 < least)
    return {};
  for (unsigned S : {8u, 10u})
    for (unsigned W : {16u, 24u, 32u})
      if (P1 == size_t(S) * W && 8 * shared_values(P0, S * CUT_COLUMNS) <= most &&
          8 * shared_values(P2, W) <= most)
        return {W, S};
  return {};
}

/// The same for a chain that turns back in the middle and has weights between the last
/// axis and the two others: wave encoding, whose readout is several times as long.  So
/// fewer rows fit a block, and either of the others may be the one that is cut: `axis`.
struct ChainCut {
  unsigned W = 0, S = 0, axis = 1;
  constexpr explicit operator bool() const { return W != 0; }
};

constexpr ChainCut chain_cut_of(size_t P0, size_t P1, size_t P2, size_t most, size_t least = size_t(1) << 20) {
  if (P0 * P1 * P2 < least)
    return {};
  for (unsigned axis : {1u, 0u})
    for (unsigned S : {8u, 10u, 12u, 16u})
      for (unsigned W : {8u, 16u, 24u})
        if ((axis ? P1 : P0) == size_t(S) * W && 8 * shared_values(axis ? P0 : P1, S * CUT_COLUMNS) <= most &&
            8 * shared_values(P2, W) <= most)
          return {W, S, axis};
  return {};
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
  size_t beside = 1; ///< planes that lie beside each other in the memory and go as one, n1 of all
  size_t columns = 0; // of a block, where somebody asked for so many; 0: as `best` has it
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
  size_t kept = 0;     // rows of a coil's maps of a block's columns with room beside the sum
  bool pairs = false;  // two blocks share a processor
  double each = 0;     // a block's steps x points for one coil

  explicit operator bool() const { return K != 0; }
};

/// A table's values, spread (transform.h, `Roots::place`).
constexpr size_t table(size_t P) { return P - 1 + (P - 1) / 16 + 1; }

/// Bytes of a coil's maps in so many rows of a block's T columns.
constexpr size_t maps(size_t rows, size_t T) { return 8 * rows * T; }

/// The blocks of a slice with T columns each.
inline Laid laid(const Slices &s, size_t T) {
  Laid a;
  a.T0 = unsigned(T);
  const size_t K = (s.n1 + T - 1) / T * s.count;
  size_t rows = (s.P0 * s.beside + K - 1) / K;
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
/// 129 of 168 23.2).  These are rules of what pays: with `Slices::columns` only what fits counts.
template <class Held> Laid best(const Slices &s, size_t processors, Held held) {
  if (s.columns == 0 && s.count * s.n0 * s.n1 > MOST)
    return {};
  const auto on = [&](size_t T, int blocks, bool idles = false) -> Laid {
    Laid a = laid(s, T);
    if (!a || held(a.room) < blocks)
      return {};
    const size_t most = size_t(blocks) * processors;
    a.slices = std::min(most / a.K, s.items);
    if (a.slices == 0)
      return {};
    a.rounds = (s.items + a.slices - 1) / a.slices;
    const size_t idle = blocks == TOGETHER && s.count == 1 ? 4 : 5; // one part in so many
    if (!idles && idle * s.items * a.K < (idle - 1) * a.rounds * most)
      return {};
    a.pairs = a.slices * a.K > processors;
    // All rows, or as many eighths of them as fit: 256^2 lacks 3 of 53 KiB.
    const size_t part = (s.n0 + 7) / 8;
    for (a.kept = s.n0; a.kept > 0; a.kept -= std::min(a.kept, part))
      if (held(a.room + maps(a.kept, T)) >= (a.pairs ? TOGETHER : 1))
        break;
    return a;
  };
  if (s.columns % s.beside != 0)
    return {};
  if (s.columns != 0) { // two blocks or one as the rules have it, or else whatever fits
    for (const bool idles : {false, true})
      for (const int blocks : {TOGETHER, 1})
        if (const Laid a = on(s.columns, blocks, idles))
          return a;
    return {};
  }
  for (const size_t T : COLUMNS)
    if (T % s.beside == 0 && (T < 16 || (s.P0 & (s.P0 - 1)) == 0)) // slower with a factor of 3 (96^2)
      if (const Laid a = on(T, TOGETHER))
        return a;
  return on(8, 1);
}

/// Places of a readout of `nx` that are turned in front of their planes at a time
/// (columns.cuh): as many rounds of slices as one coil's volume has room for, `each` bytes
/// a point of a plane.
constexpr size_t ahead(size_t nx, size_t slices, size_t each) {
  const size_t rounds = 8 * nx / each / slices;
  return std::min(nx, std::max<size_t>(1, rounds) * slices);
}

/// Whether that takes less time than the passes over all of the volume, with maps of `item`
/// bytes a point.  Two numbers are fitted: a coil of the slices under way costs 8 us, however
/// small they are, and a processor does 6900 steps x points in a us; the memory moves 558
/// bytes a ns, and the passes reach four fifths of that.  A40, 8 coils, ms, planes and
/// passes (bench/thin.py):
///
///     16 x 256 x 256   2.4   1.3        64 x 256 x 256   4.4   5.0
///     24 x 256 x 256   5.4   2.0        96 x 256 x 256   8.7   7.4
///     32 x 256 x 256   3.1   2.6       128 x 256 x 256   7.8   9.7
///     40 x 256 x 256   6.1   3.2        64 x 192 x 192   2.6   3.1
///     48 x 256 x 256   6.6   3.8       192 x 192 x 192   7.4  10.3
///
/// Right in 18 of 19 cases, with up to 32 coils; 256 x 40 x 256 is not, 4.0 for 3.3.
inline bool pays(const Slices &s, const Laid &a, size_t coils, size_t item) {
  const double memory = 558, coil = 8.0, work = 6900, launch = 5.2; // bytes a ns, us
  const double points = double(s.n0 * s.n1 * s.items);
  const size_t size = ahead(s.items, a.slices, coils * item + 16);
  const size_t times = (s.items + size - 1) / size;
  const size_t rounds = times * ((size + a.slices - 1) / a.slices);
  const double turned = points * double(32 + 2 * coils * item) / memory / 1e3 + 3 * launch * double(times);
  const double planes = double(rounds * coils) * (coil + a.each * (a.pairs ? 2 : 1) / work);
  const double passes = points * double(coils * (48 + 2 * item)) / memory / 1e3 + 3 * launch * double(coils);
  return turned + planes < 1.25 * passes;
}

} // namespace mrlang::planes

#endif
