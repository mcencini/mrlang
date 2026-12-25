// Which schedule the normal operator of samples off the grid takes on a card.  Part of
// the planner: plain C++ on sizes and a machine's speeds.
//
// `A^H A` is a convolution, and there are many ways to run one: a frequency set after
// the other, all of them on the zero-filled grid with the passes they share, that grid
// in units (axes taken by parity, or the first axis dealt out in turn), bartorch's
// pair and octet kernels by hand, the doubled grid with library transforms.  They
// differ in time and in what they hold on the card.  For each this counts
//
// - the seconds, from the passes of the product that would run (counts.h) and the
//   machine's speeds (card.h), a function kept in host memory crossing behind the
//   work or in front of it,
// - the bytes on the card for one coil: the part of the function that is there, and
//   the volumes between the passes.
//
// The schedules follow bartorch: src/csrc/substitute/nufft_finufft.c for the sets,
// their function in host memory and the slots, src/csrc/ops/paired.cu and octet.cu for
// the shared passes.

#ifndef MRLANG_COMMON_SCHEDULES_H
#define MRLANG_COMMON_SCHEDULES_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "card.h"
#include "cost.h"
#include "counts.h"

namespace mrlang::schedules {

using cost::COMPLEX;
using cost::entries;
using cost::Shape;

/// A leaner schedule is worth this much time.
constexpr double SLOWER = 1.05;
/// The part of a turn in which the function is not read (the passes along the outer
/// axes), and may cross into the only slot there is.  A40, pairs, 256^3, rank 4: 404 ms
/// with one slot, 357 with two, 12 ms a crossing of 27.
constexpr double WAITS = 0.17;

/// The ways, by the names `NUFFT(toeplitz=)` calls them.
enum Way { SETS = 1, GRID = 2, PAIRS = 4, OCTET = 8, LINES = 16 };

struct Schedule {
  Way way = LINES;
  double seconds = 0; // all coils
  int64_t held = 0;   // bytes on the card for one coil
  int splits = 0;     // axes taken by parity: 2^splits units
  int slots = 0;      // units on the card at a time; 0: the whole function is
  int parts = 0;      // of the first axis instead, more than two: as many units
};

/// What is convolved, and what there is to do it with.
struct Case {
  int64_t coils = 1, rank = 1;
  Shape spatial, longer;    // the image, and the lengths its axes are zero-filled to
  std::vector<bool> whole;  // axes along which the samples lie on the grid
  int64_t storage = 4;      // bytes of a number of the function
  bool real = true;
  int has = SETS | GRID | LINES;
  std::vector<int> fast;    // by the number of axes taken by parity: whether kernels
                            // with the vendor's transform inside take that form
  std::vector<std::pair<int, bool>> parts; // numbers of units more than two that the
                            // frequencies along the first axis may be dealt out to, in
                            // turn, and whether those kernels take that form.  A unit
                            // is a grid shorter than the image there, which the image
                            // wraps around, and what it holds shares the passes along
                            // the other two axes.  Four units by the parity of two
                            // axes transform twice along the first instead.
  std::vector<int> slots{2, 1}; // units of a function in host memory that the card may
                                // hold at a time
  Shape octet;              // the grid of that kernel, or none
  int64_t on_host_from = 16 << 20; // bytes of a function from which it stays there
  int64_t together = 16 << 20;     // of the coil images that are taken at once
};

/// The product a convolution is, in order of application: maps, a ramp for the axes
/// taken by parity, zero-filling from `small` to `big`, transform, function, and back.
inline counts::Operator convolution(int64_t coils, int64_t rank, const Shape &small,
                                    const Shape &big, bool ramp, int64_t item) {
  using counts::Factor;
  using counts::Kind;
  Shape one{coils}, whole{coils}; // the axes in front, of the maps and of the images
  if (rank > 1) {
    whole.push_back(rank);
    one.push_back(1);
  }
  auto with = [](Shape a, const Shape &b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  const Shape image = with(whole, small), grid = with(whole, big);
  std::vector<Factor> chain;
  Factor maps;
  maps.kind = Kind::Maps;
  maps.in = Shape(image.begin() + 1, image.end());
  maps.out = image;
  maps.weights = 1;
  maps.item = COMPLEX;
  maps.held = with(one, small);
  chain.push_back(maps);
  if (ramp) { // half a frequency further along those axes
    Factor f;
    f.in = f.out = image;
    f.weights = 2;
    f.item = COMPLEX;
    f.held = Shape(small.end() - (small.size() > 2 ? 2 : 1), small.end());
    chain.push_back(f);
  }
  if (big != small) {
    Factor f;
    f.kind = Kind::Pad;
    f.in = image;
    f.out = grid;
    chain.push_back(f);
  }
  Factor transform;
  transform.kind = Kind::Transform;
  transform.in = transform.out = grid;
  for (std::size_t a = whole.size(); a < grid.size(); ++a)
    transform.axes.push_back(int(a));
  chain.push_back(transform);
  const std::size_t there = chain.size();
  Factor function;
  function.in = function.out = grid;
  function.weights = 3;
  function.item = item;
  function.held = big;
  if (rank > 1) {
    function.kind = Kind::Matrix;
    function.axes = {1};
    function.packed = true;
    function.held = with({cost::triangle(rank)}, big);
  }
  chain.push_back(function);
  for (std::size_t i = there; i-- > 0;) {
    Factor back = chain[i];
    back.adjoint = true;
    chain.push_back(std::move(back));
  }
  return counts::Operator(std::move(chain));
}

/// The time of `units` turns, for each of which `unit` bytes come from host memory and
/// `work` seconds go by: with two slots the next unit crosses meanwhile, with one it
/// waits for the last reader of the one before.
inline double crossed(double work, int64_t unit, int64_t units, int slots, double crossing) {
  const double way = double(unit) / crossing;
  if (slots > 1)
    return units * std::max(work, way);
  return units * (work + std::max(0.0, way - WAITS * work));
}

/// The schedules a case has, with their time and memory on a card.
inline std::vector<Schedule> found(const Case &c, const card::Machine &given) {
  const card::Machine m = given.complete();
  card::Machine quick = m;
  quick.lines = m.fast;
  const Shape &n = c.spatial;
  const int d = int(n.size());
  const int64_t v = entries(n), triangle = cost::triangle(c.rank);
  const int64_t number = c.real ? cost::REAL : COMPLEX; // of a function kept in full
  const bool gridded = std::find(c.whole.begin(), c.whole.end(), true) != c.whole.end();
  std::vector<Schedule> out;

  // One unit for all coils: a coil at a time in 3-D.
  auto lines = [&](const Shape &shape, bool ramp, const card::Machine &on, int64_t item) {
    const int64_t one = d == 3 ? 1 : c.coils;
    return double(c.coils / one) *
           card::seconds(counts::lines(convolution(one, c.rank, n, shape, ramp, item)), on);
  };
  // Coils in slabs that stay small (_stream.SLAB_TARGET).
  auto plain = [&](const Shape &shape, bool ramp, int64_t some) {
    return double(c.coils) / some *
           card::seconds(counts::plain(convolution(some, c.rank, n, shape, ramp, number)), m);
  };
  auto at_once = [&](int64_t points) {
    return std::min(c.coils, std::max<int64_t>(1, c.together / (COMPLEX * c.rank * points)));
  };
  auto volumes = [&](const Shape &shape) { return c.rank * cost::between(n, shape, false); };
  auto streamed = [&](Schedule s, double each, int64_t unit, int64_t units, int64_t beside) {
    for (int slots : c.slots) {
      s.seconds = crossed(each, unit, units, slots, m.crossing);
      s.held = slots * unit + beside;
      s.slots = slots;
      out.push_back(s);
    }
  };

  if (c.has & SETS) {
    const int64_t some = at_once(v);
    int64_t count = 1;
    bool ramp = false;
    for (bool w : c.whole)
      if (!w) {
        count *= 2;
        ramp = true;
      }
    const double each = plain(n, ramp, some);
    const int64_t unit = number * triangle * v, beside = 2 * COMPLEX * c.rank * v * some;
    if (count > 1 && count * unit > c.on_host_from)
      streamed({SETS}, each, unit, count, beside);
    else
      out.push_back({SETS, count * each, count * unit + beside});
  }
  if (c.has & GRID) {
    Shape big = n;
    for (int a = 0; a < d; ++a)
      big[a] *= c.whole[a] ? 1 : 2;
    const int64_t b = entries(big), some = at_once(b);
    out.push_back({GRID, plain(big, false, some),
                   number * triangle * b + 2 * COMPLEX * c.rank * b * some});
  }
  if (c.has & PAIRS) {
    Shape shape = n;
    shape.back() *= 2;
    const int64_t unit = 2 * c.storage * triangle * v;
    const double each = lines(shape, true, quick, c.storage);
    if (4 * COMPLEX * triangle * v > c.on_host_from)
      streamed({PAIRS}, each, unit, 4, volumes(shape));
    else
      out.push_back({PAIRS, 4 * each, 4 * unit + volumes(shape)});
  }
  if (c.has & OCTET && !c.octet.empty()) {
    const Shape &g = c.octet;
    out.push_back({OCTET, lines(g, false, quick, cost::REAL),
                   cost::REAL * entries(g) + COMPLEX * g[0] * n.at(2) * (n[1] + g.at(1))});
  }
  if (c.has & LINES) {
    for (int splits = 0; splits <= (gridded ? 0 : d); ++splits) {
      Shape shape = c.longer;
      std::copy(n.begin(), n.begin() + splits, shape.begin());
      const int64_t unit = c.storage * triangle * entries(shape);
      const bool fast = splits < int(c.fast.size()) && c.fast[splits];
      const double each = lines(shape, splits > 0, fast ? quick : m, c.storage);
      if (splits)
        streamed({LINES, 0, 0, splits}, each, unit, int64_t(1) << splits, volumes(shape));
      else
        out.push_back({LINES, each, unit + volumes(shape)});
    }
    for (const auto &[parts, fast] : c.parts) {
      Shape shape = c.longer;
      shape[0] = 2 * n[0] / parts;
      const int64_t unit = c.storage * triangle * entries(shape);
      const double each = lines(shape, true, fast ? quick : m, c.storage);
      streamed({LINES, 0, 0, 1, 0, parts}, each, unit, parts, volumes(shape));
    }
  }
  return out;
}

/// The rule: what holds more than `room` is out, the fastest of the others is taken,
/// and among those within a twentieth of it the leanest.  Where nothing fits, the
/// leanest.  The place in `of`, a pair of seconds and bytes for each.
inline int64_t best(const std::vector<std::pair<double, int64_t>> &of, double room) {
  if (of.empty())
    throw std::invalid_argument("no schedule to choose from");
  double least = std::numeric_limits<double>::infinity();
  for (const auto &[seconds, held] : of)
    if (double(held) <= room)
      least = std::min(least, seconds);
  const bool any = least < std::numeric_limits<double>::infinity();
  std::size_t taken = of.size();
  for (std::size_t i = 0; i < of.size(); ++i) {
    const auto &[seconds, held] = of[i];
    if (any && !(double(held) <= room && seconds <= SLOWER * least))
      continue;
    if (taken == of.size() || held < of[taken].second)
      taken = i;
  }
  return int64_t(taken);
}

} // namespace mrlang::schedules

#endif
