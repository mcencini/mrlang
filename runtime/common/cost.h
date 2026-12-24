// What the parts of a schedule cost, counted, not timed: the bytes a convolution
// holds, the lengths worth zero-filling to, when it pays to turn or to scatter an
// image.  Part of the planner: plain C++ on sizes, without arrays, Python or
// MLIR headers.  runtime/python/planner.h is what Python calls.
//
// Which schedule and which kernel run is chosen from the seconds that
// src/mrlang/_choices.py and _schedules.py predict.

#ifndef MRLANG_COMMON_COST_H
#define MRLANG_COMMON_COST_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrlang::cost {

using Shape = std::vector<int64_t>;

constexpr int64_t COMPLEX = 8; // bytes of a complex64 value
constexpr int64_t REAL = 4;

inline int64_t entries(const Shape &shape) {
  int64_t n = 1;
  for (int64_t s : shape)
    n *= s;
  return n;
}

inline void alike(std::size_t a, std::size_t b) {
  if (a != b)
    throw std::invalid_argument("one length for every axis is wanted");
}

// --- memory -------------------------------------------------------------------------

/// Bytes a line kernel keeps between its passes for one volume: the volume after
/// the pass along the first axis that is zero-filled and, with three of them, a
/// quarter of the one after the second (the inner passes go a slab of the first
/// axis at a time: lines.cuh, `slabs()`, four).  On the host only the first of
/// them is a volume; the inner axes go a plane at a time.
inline int64_t between(const Shape &spatial, const Shape &lengths, bool host) {
  alike(spatial.size(), lengths.size());
  std::vector<std::size_t> longer;
  for (std::size_t a = 0; a < spatial.size(); ++a)
    if (lengths[a] > spatial[a])
      longer.push_back(a);
  int64_t held = entries(spatial);
  if (!longer.empty())
    held = held / spatial[longer[0]] * lengths[longer[0]];
  if (longer.size() == 3 && !host)
    held += held / spatial[longer[1]] * lengths[longer[1]] / 4;
  return COMPLEX * held;
}

/// The numbers of a Hermitian matrix that are kept: its upper triangle.
inline int64_t triangle(int64_t rank) { return rank * (rank + 1) / 2; }

/// Bytes the shared schedule (every set at once on the zero-filled grid: the
/// generated line kernels) holds for one coil: all of the packed function, and for
/// each coefficient the volumes after the passes along the outer axes.
inline int64_t shared(const Shape &spatial, int64_t rank, bool real, int64_t storage, bool host,
                      const Shape &lengths) {
  const int64_t function = triangle(rank) * entries(lengths) * (real ? storage : COMPLEX);
  return function + rank * between(spatial, lengths, host);
}

/// Bytes bartorch's schedule holds on the device for one coil (nufft_finufft.c,
/// `open_slots` and `fetch_coset`): `slots` slots of `unit` sets of the packed
/// function, the rest waiting in page-locked host memory, and two volumes at the
/// image's size for each coefficient.  `unit` 2 with `storage` 2 is its pair
/// kernels with a bfloat16 function.
inline int64_t streamed(const Shape &spatial, int64_t rank, bool real, int64_t storage,
                        int64_t unit, int64_t slots) {
  const int64_t v = entries(spatial);
  return slots * unit * triangle(rank) * v * (real ? storage : COMPLEX) + rank * 2 * COMPLEX * v;
}

/// The rule a generated schedule must meet to be a default (Matteo, 2026-12-23:
/// memory first, as bartorch's handmade kernels are): it holds no more than
/// bartorch's schedule for the same problem, or what it holds beyond that is free
/// within the budget, which already leaves the headroom alone.  That it is correct
/// and faster is measured, not counted here.
inline bool accepted(int64_t held, int64_t reference, int64_t budget) {
  return held <= reference || held <= budget;
}

// --- the order of an image ----------------------------------------------------------

/// The most a volume between the passes of a flat image may hold for a thread to
/// keep it to itself (MRLANG_LINES_OWN in lines.cuh).
constexpr int64_t OWN = 5 * 512 * 1024;

/// Whether a solve gains from having `places` flat problems in front of a volume
/// (_layout.py): the planes of all its coefficients fit the cache of a core, there
/// is work for every core, and the applications make up for turning the maps over
/// once and the image there and back.
///
/// Measured on 4 cores, for a voxel of a coil: one application takes 6 ns as a
/// volume and 2 as planes (192^3 with 8 coils; 7 and 2.2 at 256^3 with 4), and
/// turning a volume over 4 to 5.
inline bool turned(int64_t places, const Shape &plane, int64_t coils, int64_t count,
                   int64_t applications, int64_t threads) {
  if (*std::min_element(plane.begin(), plane.end()) < 2 || COMPLEX * entries(plane) * count > OWN)
    return false;
  if (threads > 1 && 3 * places < 2 * threads * ((places + threads - 1) / threads))
    return false;
  const double each = 5.0, gain = 4.0;
  return applications * gain * coils * count > each * (coils + 3 * count);
}

/// Whether coil maps that such a solve wants in another order are gathered a few
/// places at a time from where they lie, and not copied.
///
/// Gathering takes about 2 ns more for a voxel of a coil in every product (4 cores,
/// 256^3 with 4 coils and 192^3 with 8), against 5 for each of `count` coefficients
/// in a whole iteration.  So it is right where it is lost beside them, where the
/// products of a place follow one another (`inside`) and share it, or where a copy
/// would take more than half of the budget.
inline bool scattered(int64_t count, int64_t copy, int64_t budget, bool inside) {
  return inside || 2.0 <= 0.1 * 5.0 * count || 2 * copy > budget;
}

// --- transforms on the CPU ----------------------------------------------------------

/// The transform library: oneMKL (PyTorch's or its own), DUCC0, or another.
enum class Library { OneMkl, BuiltIn, Other };

/// A price for each prime factor.
struct Prime {
  int64_t p;
  double more;
};

/// Nanoseconds a point of a line transform takes on one core inside a kernel's
/// panel, beside the passes' own work: a base and a price for each prime factor.
/// Fitted to oneMKL at 250 even lengths up to 2304 (Xeon, AVX-512), 9 % off on
/// average.  A prime above 13 makes it several times as long.
constexpr double LINE_BASE = 0.78, LINE_FEW_TWOS = 0.06, LINE_LARGE = 6.0;
constexpr Prime LINE[] = {{3, 0.07}, {5, 0.10}, {7, 0.07}, {11, 0.16}, {13, 0.17}};
/// The passes' own work for a point.
constexpr double LINE_OTHER = 0.8;
/// Lengths oneMKL is much slower at than their factors say, measured four times:
/// 768 takes 2.10 ns a point, 784 only 0.87.
constexpr Prime SLOW[] = {{768, 2.1},  {1536, 2.2}, {1944, 1.9}, {2028, 2.0},
                          {2184, 1.9}, {2288, 3.9}, {2304, 1.5}};

/// The same for DUCC0, whose price follows the arithmetic: a base, a price for each
/// prime factor up to 13, and one for a larger one by its size, as it has a general
/// butterfly for those where oneMKL turns to Bluestein.  Fitted to 60 lengths up to
/// 1536 on AMD EPYC 7763 and 9V74, one core and four, 5 % off in the median and 14 %
/// for nine in ten (with oneMKL's prices 12 % and 200 %).
constexpr double BUILT_IN_BASE = 0.64, BUILT_IN_LARGE = 0.056;
constexpr Prime BUILT_IN[] = {{2, 0.11}, {3, 0.22}, {5, 0.29}, {7, 0.37}, {11, 0.46}, {13, 0.84}};

/// What a point of a transform of length `n` costs on the CPU, in ns.
inline double line(int64_t n, Library library) {
  if (n < 1)
    throw std::invalid_argument("a transform has at least one point");
  auto factored = [&n](double cost, const auto &primes) {
    for (const Prime &f : primes)
      for (; n % f.p == 0; n /= f.p)
        cost += f.more;
    return cost;
  };
  if (library == Library::BuiltIn) {
    const double cost = factored(BUILT_IN_BASE, BUILT_IN);
    return n > 1 ? cost + BUILT_IN_LARGE * n : cost;
  }
  if (library == Library::OneMkl)
    for (const Prime &f : SLOW)
      if (f.p == n)
        return f.more;
  int twos = 0;
  for (; n % 2 == 0; n /= 2)
    ++twos;
  const double cost = factored(LINE_BASE + LINE_FEW_TWOS * std::max(0, 4 - twos), LINE);
  return n == 1 ? cost : LINE_LARGE;
}

/// The length an axis of `n` is zero-filled to on the CPU for a convolution, at
/// least `2 n - 1`: the cheapest one, and twice the axis where that is within a
/// tenth of it, as its function can be made by parity.
inline int64_t zero_filled(int64_t n, Library library) {
  auto cost = [library](int64_t p) { return p * (line(p, library) + LINE_OTHER); };
  int64_t best = 2 * n;
  for (int64_t p = 2 * n; p <= 2 * n + std::max<int64_t>(n / 2, 16); p += 2)
    if (cost(p) < cost(best))
      best = p;
  return cost(2 * n) <= 1.1 * cost(best) ? 2 * n : best;
}

/// Nanoseconds of one core for a convolution of one image of one coil a frequency
/// set after the other at the image's own size.  `whole`: the axes that every
/// sample is on the grid of.
inline double by_sets(const Shape &spatial, const std::vector<bool> &whole, Library library) {
  alike(spatial.size(), whole.size());
  double work = 0;
  for (int64_t n : spatial)
    work += line(n, library) + LINE_OTHER;
  const auto split = std::count(whole.begin(), whole.end(), false);
  return 2.0 * entries(spatial) * work * double(int64_t(1) << split);
}

/// The same by zero-filled passes, each shared by all frequencies.
inline double by_lines(Shape sizes, const Shape &lengths, Library library) {
  alike(sizes.size(), lengths.size());
  double total = 0;
  for (std::size_t a = 0; a < sizes.size(); ++a) {
    sizes[a] = lengths[a];
    total += 2.0 * entries(sizes) * (line(lengths[a], library) + LINE_OTHER);
  }
  return total;
}

} // namespace mrlang::cost

#endif
