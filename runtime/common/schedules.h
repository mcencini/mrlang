// Which schedule the normal operator of samples off the grid takes on a card.  Part of
// the planner: plain C++ on sizes and a machine's speeds.
//
// `A^H A` is a convolution, and there are many ways to run one: a frequency set after
// the other, all of them on the zero-filled grid with the passes they share, that grid
// in units (axes taken by parity, or the first axis dealt out in turn), the
// doubled grid with library transforms.  They differ in time and in what they hold on
// the card.  For each this counts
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
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "card.h"
#include "cost.h"
#include "counts.h"
#include "host.h"

namespace mrlang::schedules {

using cost::COMPLEX;
using cost::entries;
using cost::Shape;

/// A leaner schedule is worth this much time, by the formula.  A40, 41 encodings, real
/// matrix sizes among them: with 1.05 the choices took 1.5 % more time than the fastest
/// and 1 % less memory in all, since a formula that is off by a few per cent
/// halves volumes that run a tenth faster whole; with 1.02 it is 0.4 % and 0.
constexpr double SLOWER = 1.02;
/// The part of a turn in which the function is not read (the passes along the outer
/// axes), and may cross into the only slot there is.  A40, pairs, 256^3, rank 4: 404 ms
/// with one slot, 357 with two, 12 ms a crossing of 27.
constexpr double WAITS = 0.17;

/// Bytes of the coil images that are taken at once.
constexpr int64_t TOGETHER = 16 << 20;

/// The ways, by the names `NUFFT(toeplitz=)` calls them.
enum Way { SETS = 1, GRID = 2, LINES = 16, GRIDDED = 32 };

struct Schedule {
  Way way = LINES;
  double seconds = 0; // all coils
  int64_t held = 0;   // bytes on the card for one coil
  int splits = 0;     // axes taken by parity: 2^splits units
  int slots = 0;      // units on the card at a time; 0: the whole function is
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
  std::vector<int> slots{2, 1}; // units of a function in host memory that the card may
                                // hold at a time
  double kept = 1;              // of a line kernel's function: a run of every line
};

/// The product a convolution is, in order of application: maps, a ramp for the axes
/// taken by parity, zero-filling from `small` to `big`, transform, function, and back.
inline counts::Operator convolution(int64_t coils, int64_t rank, const Shape &small,
                                    const Shape &big, bool ramp, int64_t item,
                                    double kept = 1) {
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
    if (kept < 1) { // the table of runs is nothing beside it
      function.places = entries(big);
      function.held = {cost::triangle(rank), int64_t(std::ceil(kept * double(entries(big))))};
    }
  }
  chain.push_back(function);
  for (std::size_t i = there; i-- > 0;) {
    Factor back = chain[i];
    back.adjoint = true;
    chain.push_back(std::move(back));
  }
  return counts::Operator(std::move(chain));
}

/// The time of `units` turns of `work` seconds, whose functions of `unit` bytes each are
/// in host memory, with `slots` of them on the card at a time.  Every application goes
/// through them the other way round (`_Crossing.turns` in _nufft.py), so it finds those
/// on the card that the one before used last, and the others cross.  With two slots a
/// unit crosses while the one before works, with one it waits for that one's last
/// reader.  A40, 192^3 and 256^3 in two units, one slot, 4 and 8 coils: 1.8 and 4.5 ms
/// of waiting an application, 1.7 and 4.0 to 4.4 by this.
inline double crossed(double work, int64_t unit, int64_t units, int slots, double crossing) {
  const double way = double(unit) / crossing;
  const double waits = std::max(0.0, way - (slots > 1 ? 1.0 : WAITS) * work);
  return units * work + std::max<int64_t>(units - slots, 0) * waits;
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
  auto lines = [&](const Shape &shape, bool ramp, const card::Machine &on, int64_t item,
                   double kept) {
    const int64_t one = d == 3 ? 1 : c.coils;
    return double(c.coils / one) *
           card::seconds(counts::lines(convolution(one, c.rank, n, shape, ramp, item, kept),
                                       d == 3 ? int64_t(on.processors) : 0, on.resources),
                         on);
  };
  // Coils in slabs that stay small (_stream.SLAB_TARGET).
  auto plain = [&](const Shape &shape, bool ramp, int64_t some) {
    return double(c.coils) / some *
           card::seconds(counts::plain(convolution(some, c.rank, n, shape, ramp, number)), m);
  };
  auto at_once = [&](int64_t points) {
    return std::min(c.coils, std::max<int64_t>(1, TOGETHER / (COMPLEX * c.rank * points)));
  };
  auto volumes = [&](const Shape &shape) { return c.rank * cost::between(n, shape, false, c.rank); };
  auto streamed = [&](Schedule s, double each, int64_t unit, int64_t units, int64_t beside) {
    const double begun = s.seconds;
    for (int slots : c.slots) {
      s.seconds = begun + crossed(each, unit, units, slots, m.crossing);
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
    if (count > 1 && cost::large(count * unit))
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
  if (c.has & LINES) {
    for (int splits = 0; splits <= (gridded ? 0 : d); ++splits) {
      Shape shape = c.longer;
      std::copy(n.begin(), n.begin() + splits, shape.begin());
      const double kept = splits < d ? c.kept : 1; // where lines are zero-filled
      const auto unit = int64_t(kept * double(c.storage * triangle * entries(shape)));
      const bool fast = splits < int(c.fast.size()) && c.fast[splits];
      const double each = lines(shape, splits > 0, fast ? quick : m, c.storage, kept);
      if (splits)
        streamed({LINES, card::GENERATED, 0, splits}, each, unit, int64_t(1) << splits, volumes(shape));
      else
        out.push_back({LINES, card::GENERATED + each, unit + volumes(shape)});
    }
  }
  return out;
}

// --- no convolution -----------------------------------------------------------------

/// What gridding costs against speeds that are known: a point of the kernel, to grid
/// and to read back, and the transform of the fine grid with what lies around it.
struct Gridding {
  double place, around;
};
/// Against the arithmetic of the line kernels.  A40, 256^3, 6 coils, rank 4 and none,
/// 0.1 to 3 samples a voxel (77 to 2949 ms, bench/gridded_or_toeplitz.py): within 3 %
/// with 1.26 around cuFFT's transform; our own (cuda/lines/grid.cuh) takes 0.85 of that.
constexpr Gridding ON_CARD{1 / 0.265, 1.07};
/// Against `host::at_hand`.  Four cores, 64^3 to 128^3: 0.24 ns a point; 1.4, 4.3 and
/// 13.7 ms for the grids of 80, 120 and 160.
constexpr Gridding ON_HOST{0.55, 1.4};

/// `A^H A` as a transform to the samples and one back, for every coefficient of every
/// coil, with one fine grid and one coil's samples at a time.
struct Samples {
  int64_t coils = 1, rank = 1;
  Shape spatial;
  int64_t count = 0;
  double tolerance = 1e-3, upsampling = 1.25;

  /// FINUFFT's width of the kernel for a tolerance.
  double width() const {
    return std::ceil(std::log(1 / tolerance) /
                     (3.14159265358979 * std::sqrt(1 - 1 / upsampling)));
  }
  /// The grid as FINUFFT and cuFINUFFT make it (`finufft::common::fine_grid_len`): at
  /// least two kernels wide, and of the next even length that 2, 3 and 5 divide to 1.
  /// 170 = 2 * 5 * 17 is none, and a transform of that many costs far more than of 180.
  Shape fine() const {
    Shape grid;
    for (int64_t n : spatial) {
      const double least = std::max(std::ceil(upsampling * double(n)), 2 * width());
      grid.push_back(even235(int64_t(least)));
    }
    return grid;
  }
  static int64_t even235(int64_t n) {
    for (n += n % 2;; n += 2) {
      int64_t left = n;
      for (int64_t p : {2, 3, 5})
        while (left % p == 0)
          left /= p;
      if (left == 1)
        return n;
    }
  }
  int64_t held() const { return COMPLEX * entries(fine()) + 2 * COMPLEX * count; }
  counts::Operator transform() const {
    counts::Factor f;
    f.kind = counts::Kind::Transform;
    f.in = f.out = fine();
    for (std::size_t a = 0; a < spatial.size(); ++a)
      f.axes.push_back(int(a));
    return counts::Operator({std::move(f)});
  }
  /// `transform`: seconds of that one, `place`: of the unit a point is counted in.
  double seconds(double transform, double place, const Gridding &g) const {
    const double points = double(count) * std::pow(width(), double(spatial.size()));
    return 2.0 * coils * rank * (g.around * transform + g.place * points * place);
  }
};

inline double gridded(const Samples &s, const card::Machine &m) {
  return s.seconds(card::seconds(counts::plain(s.transform()), m), 1 / m.lines, ON_CARD);
}
inline double gridded(const Samples &s, const host::Processor &m, const host::Reached &reached) {
  return s.seconds(host::seconds(host::plain(s.transform(), m.threads), m, reached),
                   1e-9 * host::at_hand(m, m.share(m.threads)), ON_HOST);
}

/// The convolution on a processor, a coil at a time: on the zero-filled grid by line
/// kernels, or a frequency set after the other where `longer` is the image's own shape.
inline double convolved(const Samples &s, const Shape &longer, const host::Processor &m,
                        const host::Reached &reached) {
  const auto one = convolution(1, s.rank, s.spatial, longer, false, cost::REAL);
  const bool sets = longer == s.spatial;
  const auto trips = sets ? host::plain(one, m.threads) : host::lines(one, m.threads);
  const double units = sets ? double(int64_t(1) << s.spatial.size()) : 1.0;
  return double(s.coils) * units * host::seconds(trips, m, reached);
}

/// Of the budget, what a function that is on the card whole may take with the volumes of
/// one coil: it stays there while networks and priors run.
constexpr double WHOLE = 0.5;
/// The same for a function in host memory, with one unit of it on the card, and with two.
/// It can do with fewer later.
constexpr double ONE_SLOT = 0.65, TWO_SLOTS = 0.8;

/// Whether two units are more than others can spare: a network ran out of memory beside
/// them (256^3, rank 4, 8 GB, docs/design/networks.md).  A solver that has the card for
/// itself then gets them, and gives them back when it ends.
inline bool lent(const Schedule &s, double budget) {
  return s.slots > 1 && s.held > WHOLE * budget;
}

/// What a solve needs on the card beside a schedule: two of its vectors (the operator's
/// input and output; the others can wait in host memory at a crossing an iteration, see
/// `movable` in _native.py) and two coil maps, one in use and one on its way.
inline int64_t beside(int64_t rank, const Shape &image) {
  return 2 * COMPLEX * (rank + 1) * entries(image);
}

/// The rule: of the schedules that leave a solve what it needs the fastest is taken, and
/// among those within a fiftieth of it the leanest.  Where none does, the leanest.
///
/// For conjugate gradients this is all but the best choice of schedule and vectors in
/// host memory together (by the cost model, 1872 cases of 160^3 to 320^3, 1 to 8
/// coefficients, 4 to 24 GB, an A40's speeds): 1 % slower on average with the generated
/// kernels alone, more than 10 % in 38.  Half of the budget for every schedule, the rule
/// before, was 5 % slower, and more than 10 % in 270.
inline int64_t best(const std::vector<Schedule> &of, double budget, int64_t beside) {
  if (of.empty())
    throw std::invalid_argument("no schedule to choose from");
  auto lean = [&](const Schedule &s) { // the same with one unit at a time
    int64_t held = s.held;
    for (const Schedule &o : of)
      if (o.way == s.way && o.splits == s.splits && o.slots == 1)
        held = std::min(held, o.held);
    return held;
  };
  auto fits = [&](const Schedule &s) {
    if (s.slots == 0)
      return s.held <= WHOLE * budget;
    return s.held <= std::min(TWO_SLOTS * budget, budget - beside) &&
           lean(s) <= ONE_SLOT * budget;
  };
  double least = std::numeric_limits<double>::infinity();
  for (const Schedule &s : of)
    if (fits(s))
      least = std::min(least, s.seconds);
  const bool any = least < std::numeric_limits<double>::infinity();
  std::size_t taken = of.size();
  for (std::size_t i = 0; i < of.size(); ++i) {
    if (any && !(fits(of[i]) && of[i].seconds <= SLOWER * least))
      continue;
    if (taken == of.size() || of[i].held < of[taken].held)
      taken = i;
  }
  return int64_t(taken);
}

} // namespace mrlang::schedules

#endif
