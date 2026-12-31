// Which factors of a product can run a slab of the leading axis at a time (the
// coils, typically), and in how large slabs they do.  Part of the planner: plain
// C++ on shapes.  How a factor acts on a slab is the operator's to say
// (`Factor::absent` and `present`); what is free, and which compiled kernels there
// are, is asked by src/mrlang/_stream.py, which also runs the slabs.

#ifndef MRLANG_COMMON_SLABS_H
#define MRLANG_COMMON_SLABS_H

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "caches.h"
#include "cost.h"

namespace mrlang::slabs {

using cost::COMPLEX;
using cost::entries;
using cost::Shape;

/// Maps kept as k-space kernels are all made, once, up to this many bytes: what a
/// cache holds.  Beyond it a coil at a time, which takes a card little longer (A40,
/// 32 coils of 128^3, rank 4: 150 ms against 146 a normal product, and 512 MiB of
/// maps less).
constexpr int64_t ALL_MADE = 32 << 20;

/// What a factor is, or is the adjoint of.  `Corner`: zeros behind an image, as a
/// convolution wants them.  `Mixes`: a matrix across the leading axis (the maps of
/// slices excited together, which take the slices to the coils).  `View`: the same
/// memory under other axes.  `Sum`: products side by side, whose results are added up.
enum class Kind { Other, Multiply, Transform, Corner, Mixes, View, Sum };

/// The leading axis after a factor: it does not go slab by slab, or the axis is
/// gone, or it is there.
enum After { NEVER = -1, GONE = 0, THERE = 1 };

struct Factor {
  Kind kind = Kind::Other;
  bool adjoint = false;
  Shape in, out;       // of the factor as it stands in the product
  int absent = NEVER;  // `After` where its input does not carry the axis
  int present = NEVER; // and where it does
  int axes = 0;        // how many of the last a transform goes over

  bool transforms() const { return kind == Kind::Transform; }
  /// Maps that give every image a leading axis, and those that sum it away.
  bool makes() const {
    return (kind == Kind::Multiply && !adjoint && in.size() < out.size()) ||
           ((kind == Kind::Mixes || kind == Kind::Sum) && absent == THERE);
  }
  bool sums() const { return kind == Kind::Multiply && adjoint && out.size() < in.size(); }
};

/// Entries of an array less its leading axis.
inline int64_t each(const Shape &shape) {
  int64_t n = 1;
  for (std::size_t a = 1; a < shape.size(); ++a)
    n *= shape[a];
  return n;
}

/// `MRLANG_FOLD_CACHE` of fold.cuh.
constexpr int64_t FOLD_CACHE = 512 * 1024;

/// Bytes the CPU's kernels of a regular pattern hold (fold.cuh): for each thread the
/// places of the image that fall on some short lines, before and after, and those
/// lines.  A plane at a time where the plane is innermost, else as many places along
/// the readout as a core's cache holds, 16 at least.  `planes`: what each of the
/// folds goes over.
inline int64_t fold_volumes(const std::vector<Shape> &planes, bool innermost, int64_t threads) {
  int64_t plane = 1;
  for (const Shape &n : planes)
    plane = std::max(plane, entries(n));
  return threads * (innermost ? 4 * COMPLEX * plane
                              : std::max(FOLD_CACHE, 3 * COMPLEX * 16 * plane));
}

/// And with a convolution along the readout: a set of so many short lines, whole
/// readouts, of so many coils for each thread.
inline int64_t fold_sums(int64_t lines, int64_t readout, int64_t coils, int64_t threads) {
  return threads * std::min<int64_t>(coils, 16) * lines * readout * COMPLEX;
}

/// What a plan in slabs depends on beside the factors.
struct Case {
  bool card = false;
  int64_t threads = 1;
  bool gridding = false;    // a trajectory, or places of the grid: all threads work
                            // on one coil
  bool divides = false;     // a slab has to divide the axis: a library's plan is made
                            // for one batch
  bool walks = false;       // one line kernel loops over the entries itself
  int64_t volumes = 0;      // bytes it keeps between its passes, then
  int64_t made = 0;         // bytes an entry adds: maps made from k-space kernels
  int64_t weights = 0;      // bytes of an entry of the weights that stay on the host
  bool given = false;       // the input stays there too
  bool locked = false;      // what crosses is page-locked, or nothing does
  bool fused = false;       // the core is one compiled kernel, with its answer here
  int64_t slab = 0;         // set by hand, or 0
  int64_t streams = 0;      // set by hand, or 0
  int64_t whole = 32 << 20;  // bytes up to which it runs whole if that fits
  int64_t target = 16 << 20; // bytes of the largest array of a slab, beyond
};

struct Slabs {
  int64_t slab = 1, count = 1; // entries of one, and how many there are
  int streams = 1;
  int64_t working = 0; // bytes, the expected peak beyond what is resident
  int64_t wanted = 0;  // with all the memory there could be
  const char *why = "";
};

/// `post @ core @ pre` with `core` separable along an axis of `count` entries: its
/// input is sliced or shared by the slabs, and its output is summed over the slabs
/// or laid out along the axis.  Factors in order of application.
struct Cut {
  std::vector<Factor> core;
  int begin = 0, end = 0;  // the core among all factors
  int first = 0, last = 0; // of those the ones that take a slab of their weights:
                           // the others are pointwise and go into every slab whole
  int64_t count = 1;
  bool sliced = false, summed = false;

  /// Elements of the largest array a slab of one entry passes through.
  int64_t per_entry() const {
    int64_t most = 0;
    for (std::size_t i = 0; i < core.size(); ++i) {
      if (i > 0 || sliced)
        most = std::max(most, each(core[i].in));
      if (i + 1 < core.size() || !summed)
        most = std::max(most, each(core[i].out));
    }
    return most ? most : 1;
  }

  /// Elements that one compiled kernel of the core holds for each entry, beside what it
  /// reads and writes: the array a transform works in, or two of them where it goes from
  /// one to a larger one.  The last is the answer itself where that has its size.
  int64_t held() const {
    std::vector<int64_t> arrays;
    for (const Factor &f : core)
      if (f.transforms() && (arrays.empty() || arrays.back() != each(f.in)))
        arrays.push_back(each(f.in));
    if (!summed && !arrays.empty() && arrays.back() == each(core.back().out))
      arrays.back() = 0;
    int64_t most = 0;
    for (std::size_t i = 0; i < arrays.size(); ++i)
      most = std::max(most, arrays[i] + (i ? arrays[i - 1] : 0));
    return most;
  }

  /// Whether the core is a zero-filled convolution, which the compiler writes as
  /// one kernel of line passes.  Zero-filling alone, whose slices are the entries where
  /// the transform behind it mixes them, is none.
  bool zero_filled() const {
    const auto has = [&](auto is) { return std::any_of(core.begin(), core.end(), is); };
    return has([](const Factor &f) { return f.kind == Kind::Corner; }) &&
           has([](const Factor &f) { return f.transforms(); });
  }

  /// Bytes the generated line kernel of such a core keeps between its passes,
  /// whatever the number of entries: the volume after the pass along the first axis
  /// and, in 3-D, a quarter of the one after the second (`cost::between`).  On the
  /// CPU the inner axes go a plane at a time, one a thread (`pass_planes`).
  int64_t volumes(bool card, int64_t threads) const {
    if (!zero_filled())
      throw std::invalid_argument("not a zero-filled convolution");
    const Factor &fill = *std::find_if(core.begin(), core.end(), [](const Factor &f) {
      return f.kind == Kind::Corner;
    });
    const Shape &small = fill.adjoint ? fill.out : fill.in;
    const Shape &big = fill.adjoint ? fill.in : fill.out;
    const Shape n(small.begin() + 1, small.end()), longer(big.begin() + 1, big.end());
    if (card) { // of the axes that are transformed, for each of the images in front
      const std::size_t d = std::find_if(core.begin(), core.end(), [](const Factor &f) {
                              return f.transforms();
                            })->axes;
      const Shape images(longer.begin(), longer.end() - d);
      return entries(images) *
             cost::between({n.end() - d, n.end()}, {longer.end() - d, longer.end()}, false,
                           entries(images));
    }
    std::size_t filled = 0;
    for (std::size_t a = 0; a < n.size(); ++a)
      filled += n[a] != longer[a];
    if (filled == 0) // every axis taken by parity (eight units in 3-D): nothing is
      return COMPLEX * entries(longer); // zero-filled, the passes run in one volume
    const std::size_t lead = n.size() - filled;
    int64_t images = 1, image = 1, plane = 1;
    for (std::size_t a = 0; a < lead; ++a)
      images *= longer[a];
    for (std::size_t a = lead + 1; a < n.size(); ++a) {
      image *= n[a];
      plane *= longer[a];
    }
    const int64_t one = longer[lead] * image;
    int64_t held = one + threads * plane;
    // Each thread has whole images, and a sum of its own, while they fit its cache
    // (lines.cuh, `planes_apart`).
    if (filled == 2 && COMPLEX * images * one <= own_volume(threads, images))
      held += (threads - 1) * (one + n[lead] * image);
    return COMPLEX * images * held;
  }

  /// Whether slabs hold much less than the whole operator: not where the largest
  /// array is what it returns (samples or images of every coil), nor where the
  /// images it adds up are few beside its input and answer.  Adding up the coils of
  /// a masked series, a compiled kernel never holds the frames (32 coils, 200 x
  /// 256^2, rank 4: 64 MiB of images beside 3.2 GiB of samples).  The terms of a sum
  /// each make an array as large as its result.
  bool saves(bool gridding) const {
    const Factor &f = core.front(), &l = core.back();
    if (!summed && l.kind == Kind::Sum)
      return true;
    if (!summed)
      return per_entry() > 2 * each(l.out);
    return gridding || 8 * entries(l.in) > entries(f.in) + entries(l.out);
  }

  /// How to run in slabs with `budget` bytes.
  Slabs plan(const Case &of, int64_t budget) const {
    Slabs s;
    const bool host = of.weights || of.given;
    s.streams = of.card && host && of.locked && of.streams != 1 ? 2 : 1;
    const int64_t per = COMPLEX * per_entry();
    int64_t staged = of.weights;
    if (of.given)
      staged += COMPLEX * each(core.front().in);
    staged *= s.streams; // a buffer each
    // Two arrays are live between the steps of one that is not fused.  On a card cuFFT
    // works in an area as large as what it transforms.  A sum adds up its terms in one
    // array more.
    const bool area = std::any_of(core.begin(), core.end(), [&](const Factor &f) {
      return (of.card && f.transforms()) || f.kind == Kind::Sum;
    });
    const int64_t one =
        (of.fused ? COMPLEX * held() : (area ? 3 : 2) * per) + staged + of.made;
    // A card runs in slabs that stay small whatever is free.
    int64_t small = std::max<int64_t>(1, of.target / per);
    // Each slab of coils reads the whole image, or writes it and adds it to that of the
    // others.  Where a kernel's own arrays are much smaller, the transforms of a regular
    // pattern being short, that is most of the time: it takes as many entries as have
    // arrays of the size of six images, in fours, which a thread takes at once
    // (ShareReads.cpp).  A40, 32 x 432 x 496, one line in 8, samples to image by 12, 3
    // and 1 calls of the 12 coils: 8.0 ms and 1730 MiB, 4.4 and 1790, 3.5 and 1892.
    // Not where an entry holds half an image or more, its map made from a kernel
    // included: 256^3, 6 coils, rank 4 on the grid, 1024 MiB instead of 525 and no faster.
    const int64_t image = entries(summed ? core.back().out : core.front().in);
    if (of.card && !of.gridding && (summed || !sliced) && held() > 0 &&
        2 * (COMPLEX * held() + of.made) <= COMPLEX * image) {
      const int64_t some = 6 * image / held();
      small = std::max(small, some < 4 ? some : some / 4 * 4);
    }
    const int64_t most = of.card && per * count > of.whole ? std::min(count, small) : count;
    s.wanted = of.walks ? of.volumes : one * most;
    const bool whole = of.walks && !of.slab && of.made * count <= ALL_MADE;
    if (of.slab) {
      s.slab = std::clamp<int64_t>(of.slab, 1, count);
      s.why = "slab size set by hand";
    } else if (whole) {
      // bartorch's pair kernels take every coil in one call for the same reason
      // (paired.cu): the volumes held are those of one entry however many there are,
      // and a unit of the function that is one call adds into the answer.  A40,
      // 192^3, rank 4, 4 coils, four units: 115 ms and 2006 MiB whole against 136 ms
      // and 2438 MiB a coil at a time.
      s.slab = count;
      s.why = "one line kernel walks the entries itself";
    } else if (of.walks) {
      // Making a map takes a write of a volume, little beside its transforms, and a
      // line kernel has all threads, or the card, at work on one coil.
      s.slab = 1;
      s.why = "coil maps made from their kernels a coil at a time";
    } else if (one * count <= budget &&
               (per * count <= of.whole || !(of.card || of.made || saves(of.gridding)))) {
      s.slab = count;
      s.why = "fits the budget whole";
    } else if (one * count <= budget) {
      // It would fit, but on a card a smaller working set was measured faster as well
      // as leaner (RTX 4060, 48 coils of 512 x 512: 4.6 ms in slabs of 12 MiB against
      // 7.1 ms whole at 96 MiB).  On a CPU it is as fast (4 cores, 16 coils of 96^3
      // along a trajectory, rank 4: adjoint 2.2 s and 666 MiB whole, 2.4 s and 135 MiB
      // a coil at a time; samples on the grid, 160^3, 6 coils, rank 4: 0.77 s and 1614
      // MiB in slabs of 4, 1.0 s and 569 MiB).
      s.slab = small;
      // A compiled kernel gives every thread a coil of its own; gridding has them all
      // at one (32 coils of 200 x 256^2 on a mask, adjoint: 19.3 s a coil at a time,
      // 4.9 s whole).
      if (!of.card && !of.gridding)
        s.slab = std::max(s.slab, of.threads);
      s.slab = std::min(s.slab, count);
      s.why = "a smaller working set is as fast as the whole operator";
    } else {
      s.slab = std::clamp<int64_t>(budget / std::max<int64_t>(one, 1), 1, count);
      if (of.card) // nor larger than where there is room
        s.slab = std::min(s.slab, small);
      s.why = one <= budget ? "the largest slab within the budget"
                            : "one entry at a time; even that exceeds the budget";
    }
    if (of.divides)
      while (count % s.slab)
        --s.slab;
    s.count = (count + s.slab - 1) / s.slab;
    s.working = whole ? of.volumes : of.walks ? of.volumes + s.slab * of.made : one * s.slab;
    return s;
  }
};

/// Check the declared axis transitions before using a compiler loop to
/// index builders. Outside [first,last) the factors run unmodified.
inline bool admitted(const std::vector<Factor> &order, int64_t begin, int64_t end,
                     int64_t first, int64_t last, int64_t count, bool sliced, bool summed) {
  if (begin < 0 || begin > first || first >= last || last > end ||
      end > int64_t(order.size()) || count <= 1 || (sliced && first != begin) ||
      (!summed && last != end))
    return false;
  for (int64_t i = first; i < last; ++i) {
    const auto &f = order[i];
    const bool present = i != first || sliced;
    const bool after = i + 1 != last || !summed;
    if ((present ? f.present : f.absent) != int(after) ||
        (present && (f.in.empty() || f.in.front() != count)) ||
        (after && (f.out.empty() || f.out.front() != count)))
      return false;
  }
  return true;
}

/// The cut of a product, or null where nothing of it goes slab by slab.
inline std::unique_ptr<Cut> find(const std::vector<Factor> &order) {
  const int all = int(order.size());
  auto any = [&](int from, int to) {
    return std::any_of(order.begin() + from, order.begin() + to,
                       [](const Factor &f) { return f.transforms(); });
  };
  // Where a separable run may start: at a factor that creates a leading axis, or at
  // the input if it carries one already.  Views in the middle may bring another axis to
  // the front, that of the coils on the way back from items laid out along their data.
  std::vector<std::pair<int, bool>> starts;
  for (int i = 0; i < all; ++i)
    if (order[i].makes())
      starts.push_back({i, false});
  if (all && !order[0].in.empty())
    starts.insert(starts.begin() + !starts.empty(), {0, true});
  const std::size_t known = starts.size();
  for (int i = 1; i < all; ++i)
    if (order[i - 1].kind == Kind::View && order[i].present != NEVER && !order[i].in.empty() &&
        (order[i - 1].present == NEVER || order[i - 1].in.at(0) != order[i].in.at(0)))
      starts.push_back({i, true});

  std::unique_ptr<Cut> found;
  for (std::size_t at = 0; at < starts.size(); ++at) {
    const auto [start, present] = starts[at];
    if (at >= known && found && any(found->begin, found->end))
      break; // these only where nothing else has the transforms in it
    bool there = present;
    int stop = start;
    while (stop < all) {
      const int after = there ? order[stop].present : order[stop].absent;
      if (after == NEVER)
        break;
      there = after == THERE;
      ++stop;
      if (!there) // the axis has been summed away
        break;
    }
    if (stop == start)
      continue;
    // Pointwise factors in front of something that is not separable (the ramps of a
    // frequency set before its transform of a single volume): slabs of those save
    // nothing, the transform holds the volume whole.
    if (stop < all && std::all_of(order.begin() + start, order.begin() + stop,
                                  [](const Factor &f) { return f.in == f.out || f.kind == Kind::View; }))
      continue;
    // A matrix across the axis alone (a signal model's before its encoding) holds
    // nothing beside what it reads and writes.
    if (std::any_of(order.begin() + start, order.begin() + stop,
                    [](const Factor &f) { return f.kind == Kind::Mixes; }) &&
        std::all_of(order.begin() + start, order.begin() + stop, [](const Factor &f) {
          return f.kind == Kind::Mixes || f.kind == Kind::Multiply || f.kind == Kind::View;
        }))
      continue;
    if (at >= known && !any(start, stop))
      continue;
    const int64_t count = present ? order[start].in.at(0) : order[start].out.at(0);
    int begin = start, end = stop;
    auto light = [&](int from, int to) { // weights and views
      return std::all_of(order.begin() + from, order.begin() + to, [](const Factor &f) {
        return f.kind == Kind::Multiply || f.kind == Kind::View;
      });
    };
    if (count > 1) {
      if (found && at < known) {
        // Maps in front of the coils' (segments): they go into every coil, as in the
        // kernel of the whole operator.
        if (any(stop, all) || !light(0, start) || !(there || light(stop, all)))
          continue;
        // The samples of the coils are laid out one behind the other; that is only
        // better than slabs with a transform in them if the first one has none.
        if (there && any(found->begin, found->end))
          continue;
        begin = 0;
        if (!there)
          end = all;
      } else if (!there && light(stop, all) &&
                 std::any_of(order.begin() + stop, order.end(),
                             [](const Factor &f) { return f.sums(); })) {
        // The segments' maps after the coils', on the way back: into every coil too,
        // and the slabs add up one image, not one a segment.
        end = all;
      }
      found = std::make_unique<Cut>();
      found->core.assign(order.begin() + begin, order.begin() + end);
      found->begin = begin;
      found->end = end;
      found->first = start;
      found->last = stop;
      found->count = count;
      found->sliced = present;
      found->summed = !there;
      if (!any(end, all))
        break;
      // An axis that ends before the way back (segments, summed on the samples)
      // leaves half an operator behind: see if another goes on to the end.
    }
  }
  return found;
}

} // namespace mrlang::slabs

#endif
