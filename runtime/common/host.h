// What an operator does on a processor, counted from its factors, and the time that
// takes: the host's side of counts.h and card.h.  Part of the planner.
//
// A card is one worker with one memory.  A processor differs in five things that
// decide which way is fastest, and each is a count here, not a size:
//
// - Where the data are.  What a trip reads was last touched some bytes ago, and comes
//   from the core's own cache, the shared one or the memory by that distance (Mattson
//   et al. 1970, stack distances; as a function of it the rate is Bryant and
//   O'Hallaron's memory mountain).  All threads share the last two: the rates are
//   measured with all of them at work.
// - Who shares the work.  A loop goes over the threads along its first axis only
//   (compiler/lib/Dialect/MRI/DevicePasses.cpp, mri-parallelize-outer-loops), a
//   transform by whole images or by lines (runtime/cpu/fft.cpp, `transform`), a line
//   kernel by images, panels or planes (lines.cuh, `side_by_side`).  Three coils on
//   four threads leave one idle; one coil leaves three.  What that costs is asked of
//   the processor: where two threads share a core, or one can use most of the memory's
//   bandwidth, much less than three quarters are lost.
// - How long a line is.  The library's price of a point depends on the prime factors of
//   the length (`cost::line`): 310 and 496, both with a 31, cost oneMKL four times what
//   320 and 512 do, and the runtime's own passes for such lengths about twice.
// - Whether pages are new.  An array above what the C library keeps for itself is given
//   back and asked for again in every call, and the system clears each page of it.
//   Compiled code keeps more for itself, and what is beyond that comes in pages of 2
//   MiB, which take one fault where 512 were.
// - Regions.  Threads meet at the end of every parallel loop.

#ifndef MRLANG_COMMON_HOST_H
#define MRLANG_COMMON_HOST_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "caches.h"
#include "counts.h"

namespace mrlang::host {

using cost::COMPLEX;
using cost::entries;
using cost::Shape;
using counts::Kind;
using counts::Link;
using counts::Operator;

/// What glibc's malloc keeps between calls: arrays up to this size at most
/// (M_MMAP_THRESHOLD_MAX), and twice that of them together (M_TRIM_THRESHOLD).
constexpr double KEPT = 32 << 20;
/// What compiled code keeps of its temporaries (runtime/cpu/scratch.cpp).
constexpr double STORE = 256 << 20;
constexpr double LINE = 64; // bytes of a cache line
/// MRLANG_LINES_PANEL of lines.cuh.
constexpr double PANEL = 256 * 1024;
constexpr double ANY = std::numeric_limits<double>::infinity();

/// How the lines of a transform lie: along the memory, across it, or within an image
/// that one call transforms along all its axes.
enum Lie { ALONG, ACROSS, WITHIN };

struct Moved {
  double bytes, far; // and the bytes gone over since they were last touched
};
struct Lines {
  double points;
  int64_t length;
  int lie; // `Lie`
};

/// One parallel loop over data, or one transform.
struct Trip {
  std::vector<Moved> moved;
  std::vector<Lines> lines;
  double mixed = 0;            // products of a matrix across coefficients
  int64_t rank = 1;            // how many of those there are
  double turned = 0;           // numbers gathered into lines and put back
  double pieces = ANY;         // what the threads can share at most
  int64_t regions = 1;
  std::vector<double> filled; // bytes of each array PyTorch makes for it
  std::vector<double> held;   // and of each the compiled code makes
  bool panels = false;        // a line kernel's
};

// --- a processor --------------------------------------------------------------------

/// (bytes gone over, bytes a second), smallest first
using Curve = std::vector<std::pair<double, double>>;

inline double between(const Curve &sizes, double far) {
  const auto at = std::lower_bound(sizes.begin(), sizes.end(), std::pair(far, 0.0));
  if (at == sizes.begin())
    return sizes.front().second;
  if (at == sizes.end())
    return sizes.back().second;
  const auto &[a, x] = *(at - 1);
  const auto &[b, y] = *at;
  const double part = std::log(far / a) / std::log(b / a);
  return std::pow(x, 1.0 - part) * std::pow(y, part);
}

/// What a processor does by itself, with all its threads at work.
struct Processor {
  Curve moving;
  /// Nanoseconds a point for each that `cost::line` gives one core, by how the lines
  /// lie.
  double along = 1, across = 1, within = 1;
  /// The same as `moving` and `along` with one thread at work.
  Curve moving_alone;
  double along_alone = 1;
  double fresh = 1;  // bytes a second in pages the system has to clear
  double region = 0; // seconds a loop costs that has next to nothing to do
  int64_t threads = 1;
  cost::Library library = cost::Library::OneMkl;
  bool wide = true; // registers of 256 bits or more: not Arm's

  /// How many threads working alone do what `busy` do: as many while each has a core
  /// to itself, then what all of them do, in proportion.
  double share(int64_t busy) const {
    const double most = std::max(along_alone / along, 1.0);
    return double(busy) <= std::nearbyint(most) ? std::min(double(busy), most)
                                                : double(busy) / threads * most;
  }
  /// Bytes a second from what was last touched `far` bytes ago, with `busy` threads at
  /// work.
  double rate(double far, int64_t busy) const {
    const double together = between(moving, far);
    return busy >= threads ? together
                           : std::min(share(busy) * between(moving_alone, far), together);
  }
  /// Of the arithmetic all threads do in a second, what `busy` do.
  double speed(int64_t busy) const { return share(busy) / share(threads); }

  /// The threads at work on `pieces`, and for which part of the work.
  std::vector<std::pair<double, int64_t>> shifts(double pieces) const {
    if (threads == 1 || pieces >= 64.0 * threads)
      return {{1.0, threads}};
    const int64_t all = std::max<int64_t>(int64_t(std::nearbyint(pieces)), 1);
    const int64_t rest = all % threads;
    std::vector<std::pair<double, int64_t>> found;
    if (all != rest)
      found.push_back({double(all - rest) / all, threads});
    if (rest)
      found.push_back({double(rest) / all, rest});
    return found;
  }
};

/// How many times what a probe takes the same takes in real operators, what a product
/// takes (`product`), and a number turned over in units of a transform's work.
struct Reached {
  double moving, along, across, within, mixed, paired, turned, region, fresh, huge;
};

/// What a product in a line kernel costs by the number of coefficients, against four,
/// which fill a register: compiled loops over 2 or 3 leave part of it empty.  3 and 4
/// from bench/timings-cpu.jsonl.gz, the others from one Xeon.
inline double by_rank(int64_t rank) {
  switch (rank) {
  case 2:
    return 2.0;
  case 3:
    return 1.75;
  case 5:
    return 0.8;
  case 6:
    return 1.3;
  case 8:
    return 1.2;
  default:
    return 1.0;
  }
}
/// And of any product where registers are narrow, against what they move.
constexpr double NARROW = 0.18;

/// Nanoseconds in which one thread moves a cache line that it has at hand, over the
/// `share` threads that work: like products, that takes the clock and the registers'
/// width, not the FFT library.
inline double at_hand(const Processor &m, double share) {
  return 1e9 * LINE / m.moving_alone.at(0).second / share;
}

/// Nanoseconds of a product with all threads at work.
inline double product(const Trip &t, const Processor &m) {
  double share = m.share(m.threads);
  // Products of a line kernel wait for each other, so that a second thread on a core
  // finds more to do than beside the library's transforms.
  if (t.panels)
    share = std::sqrt(share * m.threads);
  const double unit = at_hand(m, share);
  if (!m.wide)
    return NARROW * unit;
  return unit * (t.panels ? by_rank(t.rank) : 1.0);
}

/// Bytes of new pages, small and huge ones: of the arrays that the C library and those
/// that the compiled code's store do not keep from call to call.
inline std::pair<double, double> cleared(const std::vector<Trip> &trips) {
  double all = 0, small = 0, room = 0, huge = 0;
  std::vector<double> held;
  for (const Trip &t : trips) {
    for (double size : t.filled) {
      all += size;
      small += size <= KEPT ? size : 0;
    }
    held.insert(held.end(), t.held.begin(), t.held.end());
  }
  std::sort(held.begin(), held.end());
  for (double size : held)
    (room + size <= STORE ? room : huge) += size;
  return {all - (small <= 2 * KEPT ? small : 0), huge};
}

/// The time the trips take.
inline double seconds(const std::vector<Trip> &trips, const Processor &m, const Reached &k) {
  const double price[] = {m.along * k.along, m.across * k.across, m.within * k.within};
  double total = 0;
  for (const Trip &t : trips) {
    double ns = product(t, m) * t.mixed * (t.panels ? k.paired : k.mixed);
    ns += m.along * t.turned * k.turned;
    double work = 0;
    for (const Lines &l : t.lines)
      work += l.points * price[l.lie] * cost::line(l.length, m.library);
    ns += work;
    for (const auto &[part, busy] : m.shifts(t.pieces)) {
      double moved = 0;
      for (const Moved &b : t.moved)
        moved += b.bytes / m.rate(b.far, busy);
      total += part * (1e-9 * ns / m.speed(busy) + k.moving * moved);
    }
    total += t.regions * m.region * k.region;
  }
  const auto [fresh, huge] = cleared(trips);
  return total + (fresh * k.fresh + huge * k.huge) / m.fresh;
}

// --- trips --------------------------------------------------------------------------

/// The factors between two transforms, as one.
struct Loop {
  double ins = 0, outs = 0, beside = 0, mixed = 0;
  Shape shape, last;
  int64_t summed = 1; // entries of the first axis that end in one place
};

inline Loop loop(const std::vector<Link> &chain, std::size_t from, std::size_t to) {
  Loop out;
  if (from == to)
    return out;
  const Shape &first = chain[from].in;
  out.last = chain[to - 1].out;
  out.ins = double(entries(first));
  out.outs = double(entries(out.last));
  for (std::size_t i = from; i < to; ++i) {
    const Link &s = chain[i];
    out.beside += s.beside;
    if (s.products > double(std::max(entries(s.in), entries(s.out))))
      out.mixed += s.products;
  }
  const bool sums = out.last.size() < first.size();
  out.shape = sums ? first : out.last;
  if (sums)
    out.summed = first[0];
  return out;
}

/// A library transform over the last axes, `dims`, of `count` images, as `transform` in
/// runtime/cpu/fft.cpp shares it: images whole where that keeps the threads busy, else
/// an axis at a time.
inline void transform(std::vector<Trip> &found, const Shape &dims, int64_t count, bool across,
                      double whole, int64_t threads) {
  const int64_t points = count * entries(dims);
  const int64_t rounds = (count + threads - 1) / threads;
  if (dims.size() > 1 && threads > 1 && 4 * rounds * threads > 5 * count) {
    transform(found, Shape(dims.begin() + 1, dims.end()), count * dims[0], across, whole, threads);
    transform(found, {dims[0]}, points / dims[0], true, whole, threads);
    return;
  }
  // The first axis finds the array where the pass before has left it, the others what a
  // thread has just had in its hands.
  const double each = double(COMPLEX * entries(dims) * std::min(threads, count));
  const double some = std::min(each, whole);
  Trip t;
  t.moved.push_back({2.0 * COMPLEX * points, whole});
  for (std::size_t j = 0; j < dims.size(); ++j) {
    const int64_t n = dims[dims.size() - 1 - j];
    if (j)
      t.moved.push_back({2.0 * COMPLEX * points, some});
    if (n > 1)
      t.lines.push_back({double(points), n, dims.size() > 1 ? WITHIN : across ? ACROSS : ALONG});
  }
  if (dims.size() > 1)
    t.pieces = double(count);
  found.push_back(std::move(t));
}

/// Transforms that leave the last axis alone: one place of it after the other, of which
/// a cache line holds several.  So a line comes to the core once for each of them, all
/// but the first time from where the last place left it.
inline Trip scattered(const Link &s, int64_t threads) {
  const double points = s.points(), size = COMPLEX * points;
  std::vector<int> axes(s.axes);
  std::sort(axes.begin(), axes.end());
  Trip t;
  if (axes.size() == 1) { // many neighbours handed over at once (`lines` there)
    t.moved = {{2 * size, size}};
    t.lines = {{points, s.length(axes[0]), ACROSS}};
    return t;
  }
  double one = 1;
  for (int a : axes)
    one *= double(s.length(a));
  const double again = LINE / COMPLEX - 1, near = LINE * one * threads;
  t.moved = {{2 * size, size}, {2 * again * size, std::min(near, size)}};
  for (std::size_t j = 1; j < axes.size(); ++j)
    t.moved.push_back({2 * size, COMPLEX * one * threads});
  for (int a : axes)
    t.lines.push_back({points, s.length(a), ACROSS});
  return t;
}

/// The trips of the plain kernel: each loop over all there is, each transform over all
/// images.
inline std::vector<Trip> plain(const Operator &op, int64_t threads) {
  const auto &chain = op.chain;
  double big = 0;
  for (const Link &s : chain)
    if (s.transform)
      big = std::max(big, s.points());
  if (!big)
    throw std::invalid_argument("an operator without a transform");
  const double whole = COMPLEX * big;
  std::vector<Trip> found;
  for (std::size_t i = 0; i < chain.size();) {
    if (const Link &s = chain[i]; s.transform) {
      ++i;
      if (*std::max_element(s.axes.begin(), s.axes.end()) < -1) {
        found.push_back(scattered(s, threads));
        continue;
      }
      const int d = -*std::min_element(s.axes.begin(), s.axes.end());
      const Shape lead(s.in.begin(), s.in.end() - d), dims(s.in.end() - d, s.in.end());
      transform(found, dims, entries(lead), false, COMPLEX * s.points(), threads);
      continue;
    }
    const std::size_t from = i;
    while (i < chain.size() && !chain[i].transform)
      ++i;
    const Loop s = loop(chain, from, i);
    const double far = whole + s.beside;
    Trip t;
    t.moved = {{COMPLEX * s.ins, far}, {COMPLEX * s.outs, far}, {s.beside, far}};
    // The last loop fills the answer.  The first, a matrix or a change of size takes an
    // array of its own; masks go in place.
    const bool ends = i == chain.size();
    const bool own = !ends && (from == 0 || s.outs != s.ins || s.mixed);
    (ends ? t.filled : t.held).assign(ends || own ? 1 : 0, COMPLEX * s.outs);
    t.mixed = s.mixed;
    t.pieces = double(s.shape.at(0));
    if (s.summed > 1 || s.shape.size() > s.last.size()) {
      t.regions = s.summed;
      t.pieces = double(s.shape.at(1));
      t.moved.push_back({COMPLEX * s.outs * s.summed, COMPLEX * s.outs});
    }
    found.push_back(std::move(t));
  }
  return found;
}

/// What the generated line kernel's trips are counted from.
struct Case {
  int64_t images, items, coils, count, threads;
  Shape small, P;
  double function, ends; // bytes read for every image: the function, and the maps
  double mixed;          // products of a matrix, of all images
  bool same;             // the volume is transformed at its own size
};

/// Flat images, each the business of one thread from the first pass to the last: only
/// what all share leaves its cache.
inline std::vector<Trip> apart(const Case &c, int64_t pieces, bool summed) {
  const double v = double(entries(c.small)), V = double(entries(c.P));
  const double count = double(c.count), images = double(c.images);
  const double between = double(c.P[0] * c.small[1]);
  const double own = COMPLEX * between * count * c.threads;
  const double maps = c.coils * c.ends / 2;
  // An item's image is read for every coil, in between are its volumes.
  const double image = COMPLEX * v * count;
  const double far = image * c.items + maps + c.function * c.items;
  const double near = own + image * c.threads;
  Trip t;
  t.moved = {
      {COMPLEX * v * count * images, c.coils > 1 ? near : far}, // the image
      {c.ends * images, maps + own},
      {2 * COMPLEX * v * count * images, near}, // the answer added to
      {c.function * images, c.function * c.items + own},
      {6 * COMPLEX * between * count * images, own},
  };
  if (!c.same)
    t.moved.push_back({4 * COMPLEX * V * count * images, std::min(own, c.threads * PANEL)});
  const int lie = c.same ? WITHIN : ALONG;
  t.lines = {{2 * between * count * images, c.P[0], lie}, {2 * V * count * images, c.P[1], lie}};
  t.mixed = c.mixed;
  t.turned = c.same ? 0.0 : 2 * (v + between) * count * images;
  t.rank = c.count;
  t.pieces = double(pieces);
  t.filled = {image * c.items};
  t.panels = true;
  std::vector<Trip> trips{std::move(t)};
  if (summed && !c.same && c.threads > 1) { // a sum for each thread
    const double out = COMPLEX * v * count * c.items;
    const double parts = double(std::min(c.threads, pieces) - 1);
    Trip sum;
    sum.moved = {{3.0 * out * parts, out * (parts + 1)}};
    trips.push_back(std::move(sum));
  }
  return trips;
}

/// The trips of the generated line kernel (lines.cuh, the host's side).
inline std::vector<Trip> lines(const Operator &op, int64_t threads) {
  const auto &chain = op.chain;
  const std::size_t d = std::size_t(op.spatial);
  const Shape &long_ = op.long_shape(), &image = op.image();
  if (image.size() < d || long_.size() < d || d < 2)
    throw std::invalid_argument("line kernels transform images or volumes");
  Case c;
  c.threads = threads;
  c.count = 1;
  for (const counts::Factor &f : op.factors)
    if (f.kind == Kind::Matrix)
      c.count = std::max({c.count, f.in.at(f.axis()), f.out.at(f.axis())});
  auto lead = [&](const Shape &shape) {
    return std::max<int64_t>(entries(Shape(shape.begin(), shape.end() - d)) / c.count, 1);
  };
  c.images = lead(long_); // of a coil and an item
  c.items = lead(image);
  c.coils = std::max<int64_t>(c.images / c.items, 1);
  c.P.assign(long_.end() - d, long_.end());
  c.small.assign(image.end() - d, image.end());
  c.same = c.small == c.P;
  // Bytes the function and the maps take, read once for every image.
  std::size_t from = 0, to = 0;
  bool one = false;
  for (std::size_t i = 0; i < chain.size(); ++i)
    if (chain[i].transform) {
      if (!one)
        from = to = i + 1;
      else
        to = i;
      one = true;
    }
  double beside = 0;
  for (const Link &s : chain)
    beside += s.beside;
  Loop inside;
  if (to > from) { // more than one transform, with loops and transforms in between
    for (std::size_t i = from; i < to; ++i)
      if (!chain[i].transform) {
        inside.beside += chain[i].beside;
        if (chain[i].products > double(std::max(entries(chain[i].in), entries(chain[i].out))))
          inside.mixed += chain[i].products;
      }
  }
  beside -= inside.beside;
  const double images = double(c.images), count = double(c.count);
  c.function = inside.beside / images;
  c.ends = beside / images;
  c.mixed = inside.mixed;
  const Shape &P = c.P;
  const double v = double(entries(c.small)), V = double(entries(P));
  const double between = double(P[0] * (entries(c.small) / c.small[0])); // after the first pass
  const double own = COMPLEX * between * count;
  if (d == 2) {
    const std::pair<int64_t, bool> ways[] = {
        {c.items > 1 || c.coils == 1 ? c.items : 0, false}, {c.items * c.coils, true}};
    for (const auto &[pieces, summed] : ways) {
      // At their own size also beyond a core's cache (lines.cuh, `planes_in_turn`).
      if (!pieces || (!c.same && own > double(own_volume(threads, c.count))))
        continue;
      bool good = threads == 1
                      ? c.same
                      : 3 * pieces >= 2 * threads * ((pieces + threads - 1) / threads);
      if (c.same && (summed || c.coils == 1)) // some threads may find none
        good = 2 * pieces >= threads;
      if (summed && !c.same && c.items * v > 4 * between)
        good = false;
      if (good)
        return apart(c, pieces, summed);
    }
    if (c.same) // lines.cuh hands those to the plain kernel
      return plain(op, threads);
  }
  // The threads inside one image after the other: the first axis by panels of
  // neighbouring lines, the rest a plane at a time (flat images: by panels).
  const double everything = own + c.function + c.ends;
  const double panels = std::max(v / c.small[0] * COMPLEX * P[0] / PANEL, 1.0);
  const double in = v * count, out = between * count;
  Trip first;
  first.moved = {{COMPLEX * in + c.ends / 2, everything * c.coils}, {COMPLEX * out, everything}};
  first.lines = {{out, P[0], ALONG}};
  first.turned = in + out;
  first.pieces = panels * count;
  first.regions = c.count;
  Trip last = first;
  last.moved = {{COMPLEX * out, own + c.function}, {2 * COMPLEX * in + c.ends / 2, everything}};
  const double each = V / P[0] * COMPLEX * count * threads;
  Trip inner;
  inner.moved = {{2 * COMPLEX * out, own + c.function},
                 {c.function, c.function * std::max<int64_t>(c.items, 1) + own},
                 {double(2 + 2 * (d - 1)) * COMPLEX * V * count, d == 3 ? each : threads * PANEL}};
  inner.lines = {{2 * V * count, P[d - 1], d == 3 ? WITHIN : ALONG}};
  if (d == 3)
    inner.lines.push_back({2 * V * count, P[1], WITHIN});
  inner.mixed = inside.mixed / images;
  inner.pieces =
      d == 3 ? double(P[0]) : std::max(double(P[0] * P[1]) * COMPLEX * count / PANEL, 1.0);
  last.filled = {COMPLEX * v * count * c.items}; // the answer
  std::vector<Trip> trips{std::move(first), std::move(inner), std::move(last)};
  for (Trip &t : trips) {
    for (Moved &b : t.moved)
      b.bytes *= images;
    for (Lines &l : t.lines)
      l.points *= images;
    t.mixed *= images;
    t.turned *= images;
    t.regions *= c.images;
    t.rank = c.count;
    t.panels = true;
  }
  return trips;
}

// --- coils at a time ----------------------------------------------------------------

/// How many coils a call of a compiled kernel takes, of which each passes through
/// `each` bytes (slabs.h): `whole` bytes run whole, of more about `target` at a time.
inline int64_t coils_at_once(int64_t each, int64_t coils, int64_t threads, int64_t whole,
                             int64_t target) {
  if (each * coils <= whole)
    return coils;
  return std::min(coils, std::max({target / each, threads, int64_t(1)}));
}

/// How many calls take how many coils, `some` at a time.
inline std::vector<std::pair<int64_t, int64_t>> groups(int64_t coils, int64_t some) {
  std::vector<std::pair<int64_t, int64_t>> found;
  if (coils >= some && some > 0)
    found.push_back({coils / some, some});
  if (some > 0 && coils % some)
    found.push_back({1, coils % some});
  return found;
}

} // namespace mrlang::host

#endif
