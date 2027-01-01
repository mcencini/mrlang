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
#include <cmath>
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

/// Slabs of the first axis in which a card takes the inner passes of a volume of
/// `bytes` (lines.cuh, `slabs`): four, but one where the whole is no more than 64 MiB,
/// as launches cost more than they save there (A40, 128^3, one coefficient, 4 coils:
/// 5.3 ms with four, 4.7 with one).
constexpr int64_t inner_slabs(int64_t bytes) { return bytes <= (int64_t(64) << 20) ? 1 : 4; }

/// Bytes a line kernel keeps between its passes for each of `images` volumes: the
/// volume after the pass along the first axis and, of three where the second one gets
/// longer, a slab of the one after that.  On the host only the first of them is a
/// volume; the inner axes go a plane at a time.
inline int64_t between(const Shape &spatial, const Shape &lengths, bool host,
                       int64_t images = 1) {
  alike(spatial.size(), lengths.size());
  int64_t held = lengths.at(0) * (entries(spatial) / spatial[0]);
  if (spatial.size() == 3 && lengths[1] != spatial[1] && !host) {
    const int64_t inner = held / spatial[1] * lengths[1];
    held += inner / inner_slabs(COMPLEX * images * inner);
  }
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
  return function + rank * between(spatial, lengths, host, rank);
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

// --- the function of a normal operator ----------------------------------------------

/// Whether a pattern alike along the readout goes a few places of it at a time through
/// all coils on a processor (cuda/lines/columns.cuh).  4 cores, random lines, against
/// whole transforms, ms and MiB added: 12 coils of 32 x 432 x 496 597 and 104 to 249 and
/// 62, 8 of 192^3 235 and 55 to 189 and 74, 6 of 24 x 250 x 1024 209 and 49 to 146 and
/// 49; with smaller coil images there is nothing to gain: 12 of 90 x 128 x 128 52 and 22
/// to 56 and 13, 8 of 40 x 64 x 64 2.7 and 1 to 3.9 and 2.
/// On a card (`card`) smaller ones gain too.  A40, whole transforms to this, ms: 16 coils
/// of 160 x 96 x 64 3.70 to 2.41, 12 of 96 x 96 x 224 5.40 to 3.55, 2 of 128 x 192 x 384
/// 4.21 to 3.21, 6 of 96 x 64 x 224 1.86 to 1.60, but one of 224 x 144 x 160 1.21 to 1.46;
/// the peak is the same within 22 MiB.  With many coils still smaller ones: 8 of
/// 64 x 64 x 80 0.63 to 0.43, but 2 of 128 x 96 x 64 0.40 to 0.42.
inline bool columned(int64_t coils, const Shape &image, bool card) {
  const int64_t least = !card ? 256 : coils < 8 ? 48 : 16;
  return COMPLEX * coils * entries(image) >= least << 20;
}

/// Whether maps kept as k-space kernels are made inside the kernel of a regular pattern on
/// a processor (cuda/lines/made.cuh) and not once, in full, beside it.  4 cores, kernels of
/// 24, ms of one normal, in full to inside: 8 coils of 16 x 216 x 248 12.5 to 7.0 at an
/// acceleration of 4 and 9.8 to 14.9 at 2, 32 of them 48 to 15 and 47 to 54, 12 of 96^3
/// 25.4 to 9.8 and 19.8 to 22.0; and the maps in full are as large as the coil images.
inline bool made_inside(int64_t coils, const Shape &image) {
  return COMPLEX * coils * entries(image) >= 32 << 20;
}

/// Whether a function, a normal's weights, is large: it is then kept as bfloat16 and may
/// stay in host memory.  One of a few MiB (a stack's plane: 0.1 MiB) gains nothing
/// from either.
inline bool large(int64_t bytes) { return bytes > 16 << 20; }

/// Whether a real function across `rank` coefficients at so many places is worth
/// keeping as bfloat16 on a card, as bartorch keeps its sets (`to_bf16` in
/// src/csrc/substitute/nufft_finufft.c).  The x pass reads the function once for every
/// coil, so it is half of that traffic too.
inline bool narrow(int64_t places, int64_t rank) {
  return large(REAL * places * triangle(rank));
}

/// How many units of a function kept on the host, `unit` bytes each, a card holds at a
/// time: two, one of them on its way, where a solve still fits beside them.  With a
/// basis of rank 4 its four vectors and the working volume take what four slots of the
/// pairs do.  Asked for an eighth, the pairs at 256^3 went without in a solve with 8 GB
/// free, whose first arrays were there already: 404 against 357 ms on the A40, for 640
/// MiB.
inline int slots(int64_t unit, int64_t budget) { return unit <= budget / 6 ? 2 : 1; }

/// The number of axes (the first of `lengths`) whose two parities are gridded apart
/// when the function is made on a grid of `lengths`: the fewest for which the plan's
/// fine grid, `up` times the grid per axis, stays within a sixteenth of the budget.  A
/// fold doubles the griddings, which is what the time goes into where samples are many
/// (64^3, rank 4, 6 samples a voxel: 1.7 s unfolded, 4.8 s with three folds), so none
/// is taken that memory does not ask for.  With few samples the griddings are the
/// smaller part and folding is next to free: A40, 192^3, rank 4, 0.2 samples a voxel:
/// 1.87 s and a peak of 3464 MiB unfolded, 2.01 s and 1285 MiB with three folds.  CPU,
/// 128^3, rank 4, one sample a voxel: 2.6, 3.0 and 4.6 s, 1338, 1113 and 1071 MiB with
/// 0, 1 and 3 folds; with 0.3, 2.2 to 2.3 s for any.  bartorch always makes its sets at
/// the image's size.
inline int folds(const Shape &spatial, const Shape &lengths, const std::vector<bool> &whole,
                 double up, int64_t samples, int64_t budget) {
  int64_t fine = COMPLEX;
  for (int64_t n : lengths)
    fine *= int64_t(up * n);
  for (std::size_t a = 0; a < std::min(whole.size(), spatial.size()); ++a)
    if (whole[a])
      fine *= 2 * spatial[a];
  const double free = 2.5 * double(entries(spatial));
  int found = 0;
  while (found < int(lengths.size()) &&
         (fine > budget / 16 || double(samples) * double(2 << found) <= free)) {
    fine /= 2;
    ++found;
  }
  return found;
}

/// Along how many axes of a volume `count` devices should divide the function by
/// parity, `item` bytes a number of it and `maps` those of all the coil maps: a device
/// then holds a part of the function and the maps of that many devices, for the same
/// work in all but the passes that the parts of an axis no longer share.
///
/// One axis costs no transform (two of n for one of 2n along z), and is divided where
/// it leaves a device with less.  Radial, rank 4, 8 coils, 64x160x128, one CPU core:
/// 2.85 s whole, 3.48 s in two parts, 6.24 s in four.  So more only where what is left
/// does not fit half of the budget, or where memory comes first (`lean`).
inline int divided(const Shape &spatial, int64_t rank, bool real, int64_t item, int64_t count,
                   int64_t maps, int64_t budget, bool lean) {
  const int64_t function = item * triangle(rank) * 8 * entries(spatial);
  int splits = 0;
  while (splits < 3 && count % (int64_t(2) << splits) == 0) {
    const int64_t parts = int64_t(2) << splits;
    if (function / parts <= maps * (parts / 2) / count)
      break; // the maps of more devices weigh more than what goes
    const int64_t unit = int64_t(1) << (3 - splits);
    if (splits && !lean && streamed(spatial, rank, real, item, unit, 1) <= budget / 2)
      break;
    ++splits;
  }
  return splits;
}

/// The solver's vectors of so many small frames go together on a card.  A40, 200 planes
/// of 192^2, 16 coils, 57 at a time against all, ms and MiB for a solve: conjugate
/// gradients 227, 128 and 191, 225; FISTA 242, 116 and 207, 175; ADMM 230, 283 and
/// 195, 281.  Volumes stay one by one: 16 of 192^3, 2040, 1161 for 2375, 3456.
constexpr int64_t MODEST = 256 << 20;

// --- one kernel or several ----------------------------------------------------------

/// Whether a signal model's Jacobian and its adjoint may run apart from the encoding
/// between them on a card, for images of so many points together: where those before and
/// after fit an eighth of the memory there is.  A trial says whether they do.
///
/// One kernel holds no images, but every coil loads them through the matrix again and
/// adds its answer to every map.  A40, 192^3, 4 coils, 4 coefficients of 3 maps: 135 ms
/// and 3074 MiB in one kernel; apart 113 ms and 3344 MiB with the same transform, 77 ms
/// and 3992 MiB with cuFFTDx, which the one kernel does not have.  Without zero-filling, 8
/// coils, one kernel and apart, ms: T1, 40 images of 256^2, 4.44 and 0.75; R2* and field, 8
/// echoes of 64 x 192^2, 44.0 and 15.4: the encoding alone goes through the passes.
inline bool model_apart(int64_t points, int64_t budget) {
  return 2 * COMPLEX * points <= budget / 8;
}

/// Whether images with a pattern each and the same maps, `points` of all coils of one, go
/// through the kernel of one image after the other, and not through one for all of them,
/// which a card does with its library's transform and arrays for all coils' images.  A40,
/// a fit of 8 echoes, 8 coils, 192^3: 9.9 s together, 3.3 s apart.  Four threads, 16 places
/// of 32^2, 64^2, 96^2 and 128^2, 8 coils, s for a fit, together and apart: 0.28, 0.37;
/// 1.09, 1.04; 3.8, 4.1; 20.3, 11.8.
inline bool series_apart(bool card, int64_t points) { return card || points >= 1 << 21; }

/// Whether several sets of maps run apart from what lies between them on a card, for coil
/// images of so many points, all coefficients of a basis together.
///
/// One kernel adds up the sets as it loads, a coil after the other; apart all coils go
/// together, and the images of all coils lie between.  A40, 2 sets, 4 coefficients, in one
/// kernel and apart, ms and MiB: random points of 256^2, 16 coils, 2.48, 4 and 1.29, 4;
/// spokes 3.01, 4 and 1.11, 64; 128^3, 8 coils, 42.2, 128 and 38.1, 1024; 192^3 158, 432
/// and 131, 3456.
inline bool sets_apart(int64_t points, int64_t budget) {
  return 2 * COMPLEX * points <= std::min<int64_t>(MODEST, budget / 8);
}

/// Whether segments along the readout go through one operator, with `samples` of a coil
/// and so many voxels along `axes` axes: its normal is a transform a segment and a matrix
/// a pair, whatever the samples; the chains take two NUFFTs a segment.  4 CPU cores, ms,
/// chains and one operator: 192^2, 8 coils, 1.33 samples a voxel, 4 segments 20 to 29 and
/// 8 to 12, 12 segments 87 to 95 and 56 to 101; 256^2, 12 coils, 8 segments, 0.06 a voxel
/// 44 and 100; 96^3, 6 coils, 6 segments, 1.3 a voxel 1791, 107 MiB and 637, 1619 MiB.
/// The functions, whose making the third product has paid for, may take an eighth of the
/// memory there is.
///
/// A card grids faster than it reads the matrices.  In ns a segment (a coefficient of a
/// basis counts as one) and coil, the pair of NUFFTs takes 0.50 for a point of the
/// upsampled grid and 0.12 for a sample; the other way 0.38 for a point of the doubled
/// grid and 0.02 more for every segment.  From four normals on an A40, 8 coils, 6
/// segments, chains and one operator, ms: 192^2, 4 samples a voxel, a basis of 5, 11.2
/// and 35.4; 256^2, 3 a voxel, 18.0 and 63.0; and 128^3, 4 coils, 1 a voxel, 41.5 and 201.
/// By these one operator needs 9 samples a voxel for 4 segments in a plane, 23 in a
/// volume.
///
/// That holds where a matrix of so many segments has a pass of its own.  Where a block
/// holds a line of all of them, it goes between a transform and its adjoint, and the scores
/// of both ways decide, `chains` and `one` in seconds (0: not known).  A40, ms, chains and
/// one operator: 256^2, 8 coils, 6 segments 3.99 and 0.93, 2 segments with a basis of 4 2.99
/// and 1.20; 128^3, 4 coils, 6 segments 61.3 and 27.3.  Above it, 4 segments with a basis of
/// 4 at 256^2 16.4 and 14.2, 6 with one of 5 at 192^2 11.1 and 14.3.
inline bool segments_stacked(int64_t segments, int64_t samples, int64_t voxels, int64_t axes,
                             int64_t budget, bool card, double chains, double one) {
  const int64_t function = 4 * segments * segments * (voxels << axes);
  if (function > budget / 8)
    return false;
  if (card && one > 0)
    return one < chains;
  if (!card)
    return double(samples) >= 0.1 * segments * voxels;
  const double upsampled = std::pow(1.25, axes) * voxels, doubled = double(voxels << axes);
  return doubled * (0.38 + 0.02 * segments) < 0.50 * upsampled + 0.12 * samples;
}

/// The same for Cartesian segments, whose largest images have so many points for each:
/// while their stack stays in the cache.  4 CPU cores, the normal: 4 coils, 32^2, 8
/// segments (0.25 MiB) 0.2 ms against 0.8 ms for the chains; 8 coils, 192^2, 2 segments
/// (4.5 MiB) 4.7 against 1.7 ms, and 8 segments 12.6 against 5.3; 48x64x64, 8 segments,
/// 105 against 29 ms.
///
/// A card runs the stack in fewer trips to its memory.  A40, ms and MiB, one operator and
/// chains: 192^3, 8 coils, 6 segments 86.5, 1608 and 189, 1624, 2 segments 29.3, 1176 and
/// 61.3, 1392; 128^3, 6 segments 23.5, 706 and 52.5, 786; 256^3, 4 coils, 4 segments 59.1,
/// 2586 and 140, 2574.  Under a budget that the images of all coils do not fit it was not
/// measured.
inline bool segments_in_cache(int64_t segments, int64_t points, int64_t budget, bool card) {
  return COMPLEX * segments * points <= (card ? budget : int64_t(1) << 20);
}

// --- the order of an image ----------------------------------------------------------

/// The most a volume between the passes of a flat image may hold for a thread to
/// keep it to itself, whatever the processor (`own_volume` of caches.h).
constexpr int64_t OWN = 5 * 512 * 1024;

/// Whether a solve gains from having `places` flat problems in front of a volume
/// (_layout.py): there is work for every core, and the applications make up for
/// turning the maps over once and the image there and back.
///
/// Measured on 4 cores, for a voxel of a coil: one application takes 6 ns as a
/// volume and 2 as planes (192^3 with 8 coils; 7 and 2.2 at 256^3 with 4), and
/// turning a volume over 4 to 5.  Planes of all coefficients that no core's cache
/// holds gain less, 5.0 against 2.6 at 320^2 and rank 4; CG with 8 iterations and 8
/// coils: 16 x 320^2 3.0 to 1.4 s, 12 x 432 x 496 5.4 to 3.4 s, 386 and 320 MiB.
inline bool turned(int64_t places, const Shape &plane, int64_t coils, int64_t count,
                   int64_t applications, int64_t threads) {
  if (*std::min_element(plane.begin(), plane.end()) < 2)
    return false;
  if (threads > 1 && 3 * places < 2 * threads * ((places + threads - 1) / threads))
    return false;
  const double each = 5.0, gain = COMPLEX * entries(plane) * count > OWN ? 2.0 : 4.0;
  return applications * gain * coils * count > each * (coils + 3 * count);
}

/// Whether a solve on a card copies the coil maps, `copy` bytes, once into the order of the
/// planes that stay in its cache, and not a few places at a time in every product: from
/// three products on, and where the copy and two images take an eighth at most of what may
/// go for speed alone.  A40, 8 coils: FISTA at 256^3 18.2 to 13.7 ms with 402 to 1682 MiB,
/// ADMM at 192^3 53.5 to 39.0 ms with 298 to 784; a small card keeps the smaller peak.
inline bool copied_on_card(int64_t applications, int64_t copy, int64_t points, int64_t spare) {
  return applications >= 3 && 8 * (copy + 2 * COMPLEX * points) <= spare;
}

/// Whether a solve on a card turns the coil maps into that order where they lie, and back at
/// its end.  Both together cost what turning them in some two products does.  A40, FISTA
/// with 8 coils at 256^3, ms an iteration: 17.2 to 14.0 in 5 iterations, 20.0 to 13.5 in 30.
inline bool lent_on_card(int64_t applications) { return applications >= 4; }

// --- solves taken apart (parts.h) ----------------------------------------------------

/// Points of an image that a card has at a time.  A40, 256^3, 8 coils, whole
/// volume against 2^22 points, ms an iteration and MiB beside the data:
/// conjugate gradients 35.3, 528 to 28.4, 544; with rank 4 157.7, 2208 to 124.7,
/// 1538; FISTA with wavelets in the plane 38.8, 412 to 32.4, 515, and with maps
/// and data in host memory 149.3, 512 to 43.5, 419.  ADMM with total variation:
/// 360.8, 784 whole; 2^20, 2^21, 2^22 and 2^23 points: 302.6, 248; 288.9, 368;
/// 275.9, 608; 274.9, 1088.  The least memory within 5 % of the fastest.  Of all
/// coefficients together: a stack of rank 4, 128 x 256^2, 6 coils, 32, 16 and 4 slices
/// 69.6, 736; 69.8, 496; 72.6, 316.
constexpr int64_t FULL = 1 << 21;

/// Places for each thread of a processor.  With 4 threads, whole volume against
/// 16 places, seconds for 30 products and MiB added at the peak:
/// conjugate gradients 256^3, 4 coils: 3.4, 516 to 2.6, 196; 128^3, 8 coils,
/// rank 4: 3.8 to 5.1, 407 to 3.8 to 4.0, 215; FISTA with wavelets in the plane,
/// 256^3: 5.1, 404 to 5.0 to 5.3, 184; 128^3, rank 4: 5.4, 369 to 5.0, 205.
/// 4 places are slower by a fifth in some, 32 hold more and gain nothing.  With
/// a regular pattern and short transforms (fold.cuh), 12 coils, ms and MiB an
/// iteration of 30: 40 x 270 x 310 54 and 153 to 30 and 32, 32 x 432 x 496 115
/// and 261 to 72 and 104.
constexpr int64_t AT_ONCE = 4;

/// A solver's vectors that are left whole on a processor: total variation at
/// 96^3 holds 24 MiB in place of 42 and takes 50 ms an iteration for 41.
constexpr int64_t SMALL = 64 << 20;

/// `size` of `count` made larger until parts of one size cover it: 57 of 64 places
/// would be solved for twice, nearly all of them (A40, 64 x 192^2: 87.6 ms an
/// iteration for 49.6).
inline int64_t even(int64_t count, int64_t size) {
  size = std::clamp<int64_t>(size, 1, count);
  const int64_t parts = (count + size - 1) / size;
  return (count + parts - 1) / parts;
}

/// How many places along the readout, planes of so many coils and coefficients, a
/// solve that holds `vectors` arrays like the image has at a time; 0: all of them.
/// `asked`: 0, or so many.
inline int64_t places_at_once(bool card, int64_t places, const Shape &plane, int64_t coils,
                              int64_t count, double vectors, int64_t applications,
                              int64_t threads, int64_t budget, int64_t asked) {
  if (asked > 0)
    return std::min(asked, places);
  const int64_t flat = entries(plane);
  if (card) {
    const double one = COMPLEX * double(flat) * (coils + count * (vectors + 2));
    const int64_t full = std::max<int64_t>(1, (FULL / count + flat - 1) / flat);
    return even(places, std::min(full, int64_t(budget / one)));
  }
  const int64_t size = AT_ONCE * threads;
  const bool small = vectors * COMPLEX * places * count * flat < SMALL;
  return size >= places || small || !turned(places, plane, coils, count, applications, threads)
             ? 0
             : size;
}

/// Places at a time for fits of a signal model on a card (_fits.py), where a turn is many small
/// steps beside the products: half of FULL points of one image, half of the places at most.
/// A40, 8 echoes and coils, 192^3, seconds and MiB of a fit with 8, 16, 24, 48 and all
/// places: 4.99, 1080; 3.88, 1211; 3.58, 1519; 3.32, 2447; 13.2, 5940.
inline int64_t fits_at_once(int64_t places, int64_t flat, int64_t coils, int64_t count,
                            double vectors, int64_t budget) {
  const double one = COMPLEX * double(flat) * (coils + count * (vectors + 2));
  const int64_t full = std::max<int64_t>(1, (FULL / 2 + flat - 1) / flat);
  return even(places, std::min({full, (places + 1) / 2, int64_t(double(budget) / one)}));
}

/// `size` of `count` made smaller, by a half at most, until parts of one size solve for the
/// fewest twice: 8 volumes go 2 at a time and not 3, which are 9.
inline int64_t apart_evenly(int64_t count, int64_t size) {
  int64_t best = size;
  const auto twice = [&](int64_t s) { return (count + s - 1) / s * s - count; };
  for (int64_t s = size - 1; 2 * s >= size && s > 0; --s)
    best = twice(s) < twice(best) ? s : best;
  return best;
}

/// How many frames, phases or contrasts of so many entries (_items.py); 0: all of them.
/// `whole`: several are one product too; small ones fill a kernel, or a processor's
/// threads, together, and on a card as many as `budget` bytes hold, if it is above zero.
/// `brought`: weights are brought together for every part, as those of
/// the places of a volume are (cut.h); on a processor few enough of them stay in its caches.
/// 2 threads, 10 iterations of conjugate gradients with 8, 16 places: 192 x 144 x 128, 8
/// coils 822, 990 ms; 128^3, 8 coils 432, 467; 64 x 128^2, rank 3, 6 coils 467, 474.
inline int64_t items_at_once(bool card, int64_t items, int64_t each, bool whole, bool brought,
                             double vectors, int64_t threads, int64_t asked, int64_t budget = 0) {
  if (!card && asked <= 0 && vectors * COMPLEX * items * each < SMALL)
    return 0;
  if (!whole)
    return 1;
  const int64_t full = card ? FULL : threads << 18;
  int64_t size = asked > 0 ? asked : (full + each - 1) / each;
  if (card && asked <= 0)
    size = std::max(size, int64_t(MODEST / (vectors * COMPLEX * each)));
  // The vectors of all do not fit: so many as do beside the whole image, which goes out.
  if (card && asked <= 0 && budget > 0 && vectors * COMPLEX * items * each > double(budget)) {
    const double left = double(budget) - double(COMPLEX * items * each);
    size = std::min(size, int64_t(std::max(left, 0.0) / ((vectors + 2) * COMPLEX * each)));
  }
  if (!card && asked <= 0 && brought)
    size = std::min(size, AT_ONCE * threads);
  size = even(items, size);
  if (!card && asked <= 0)
    size = apart_evenly(items, size);
  return size < items ? size : 0;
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
/// average.  A prime above 13 makes it several times as long.  Up to 127 the runtime
/// has passes of its own for those (runtime/cpu/fft.cpp, `PrimePlan`), priced by the size
/// of the factor: 136, 248, 496, 620 and 708 on such a Xeon, 5 to 25 % off.
constexpr double LINE_BASE = 0.78, LINE_FEW_TWOS = 0.06, LINE_LARGE = 6.0;
constexpr double PRIME_BASE = 2.0, PRIME_MORE = 0.04;
constexpr int64_t PRIME_MOST = 127;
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
  if (n == 1)
    return cost;
  int64_t largest = 1;
  for (int64_t p = 17; n > 1 && p <= PRIME_MOST; p += 2)
    for (; n % p == 0; n /= p)
      largest = p;
  return n == 1 ? std::min(LINE_LARGE, PRIME_BASE + PRIME_MORE * largest) : LINE_LARGE;
}

/// Preferred padded lengths for a convolution by line kernels. This is
/// a performance shortlist, not all the radices the transform supports.
/// The cap matches mrlang_lines_takes in cuda/lines/support.cu.
constexpr int64_t LINE_LIMIT = 1024;
inline int64_t line_length(int64_t need) {
  if (need <= 0 || need > LINE_LIMIT)
    return 0;
  int64_t shortest = LINE_LIMIT, fast = LINE_LIMIT;
  for (int64_t odd : {1, 3, 5, 7, 9, 15, 21, 25})
    for (int64_t n = 4 * odd; n <= LINE_LIMIT; n *= 2)
      if (n >= need) {
        shortest = std::min(shortest, n);
        if (odd <= 3)
          fast = std::min(fast, n);
        break;
      }
  return 8 * fast <= 9 * need ? fast : shortest;
}

/// One grid for both Cartesian circulants and nonuniform convolutions.
/// Unchanged axes need no padding. A single missing length rules out
/// the entire grid. Check the cap before forming 2*n-1.
inline Shape line_grid(Shape spatial, const std::vector<bool> &whole, bool available) {
  alike(spatial.size(), whole.size());
  for (std::size_t a = 0; a < spatial.size(); ++a) {
    auto &n = spatial[a];
    if (n <= 0)
      return {};
    if (!whole[a]) {
      if (!available || n > LINE_LIMIT / 2)
        return {};
      n = line_length(2 * n - 1);
    }
  }
  return spatial;
}

/// With an odd centered transform, cuFFT callbacks are underestimated
/// for primes above 13 (40 x 255 x 255 took 11.1 ms for 7.6 predicted).
inline bool line_callbacks(const Shape &spatial, bool even) {
  if (even)
    return true;
  for (int64_t n : spatial) {
    if (n <= 0)
      return false;
    for (int p : {2, 3, 5, 7, 11, 13})
      while (n % p == 0)
        n /= p;
    if (n != 1)
      return false;
  }
  return true;
}

/// A padded grid competes against the fastest admissible unpadded
/// kernel, allowing the measured margin for a cache-resident grid.
inline bool longer_grid(double plain, double callbacks, double padded, bool cached,
                        double outside, double inside) {
  return padded <= (cached ? inside : outside) * std::min(plain, callbacks);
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
