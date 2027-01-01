// What an operator does to memory, counted from its factors.  Part of the planner:
// plain C++ on shapes.
//
// The compiler's choices need one measure that holds for any composition, not a
// formula per kind of scan.  An operator is a chain of factors: transforms, and
// between them factors that work point by point and are fused into one loop.
// Walking the chain gives its passes over memory, each with
//
// - the bytes it reads and writes, with those of the maps and functions in it,
// - the work of the transforms in it (points times log2 of the length),
// - the data in flight, which says whether it stays in the last cache,
// - the calls that start it (kernel launches on a card).
//
// There are two ways to run a chain, and so two walks:
//
// - plain kernels: a library transform over all its axes, and a loop of our own for
//   the factors between two of them;
// - line kernels: a pass per axis, transform inside.  The factors between two
//   transforms sit in the pass beside them, lines known to be zero are left out, and
//   a transform that is undone on the other side of a pointwise factor shares its
//   pass.
//
// This is Halide's division of labour (src/autoschedulers/adams2019,
// cost_model_generator.cpp): counted features of each stage, multiplied by positive
// coefficients that are fitted to timings.  There a small network sets the
// coefficients per stage; here they are a handful of numbers a machine can be asked
// for (machines.h).

#ifndef MRLANG_COMMON_COUNTS_H
#define MRLANG_COMMON_COUNTS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../cuda/lines/planes.h"
#include "cost.h"

namespace mrlang::counts {

using cost::COMPLEX;
using cost::entries;
using cost::Shape;

// --- an operator --------------------------------------------------------------------

/// What a factor is, or is the adjoint of.
enum class Kind { Other, Transform, Pad, Matrix, Maps, Fold, Moves };

/// A factor as src/mrlang/_counts.py describes it.  The shapes are those of the
/// operator itself, not of its adjoint.
struct Factor {
  Kind kind = Kind::Other;
  bool adjoint = false;
  Shape in, out;
  std::vector<int> axes; // of a transform; the one a matrix mixes
  int64_t weights = 0;   // tells the arrays it reads apart; 0 for none
  int64_t item = 0;      // bytes of a number of them
  Shape held;            // their shape
  int64_t places = 0;    // of the table that says where a matrix has entries
  int64_t index = 0;     // bytes of one of those
  bool packed = false;   // a matrix kept as its upper triangle
  int64_t many = 0;      // places that fall on one another in a fold

  const Shape &from() const { return adjoint ? out : in; }
  const Shape &to() const { return adjoint ? in : out; }
  int axis() const { return axes.at(0); }
};

/// A factor that moves data: a transform over axes counted from the last, or a loop.
struct Link {
  bool transform = false;
  Shape in, out;
  std::vector<int> axes;
  double beside = 0; // bytes of maps and functions
  double held = 0;   // those there are, each once
  bool all = false;  // alike for all coils
  bool item = false; // alike for all slices or frames, if there are some
  bool pads = false; // it only fills or crops
  double products = 0;

  int64_t length(int axis) const { return in.at(in.size() + axis); }
  double points() const { return double(entries(in)); }
};

struct Operator {
  std::vector<Factor> factors; // in order of application
  std::vector<Link> chain;
  int spatial = 1; // how many of the last axes the transforms go over

  explicit Operator(std::vector<Factor> of);

  /// Whether there is a transform, and the shape of the data at the first one.
  const Shape *transformed() const {
    for (const Link &s : chain)
      if (s.transform)
        return &s.in;
    return nullptr;
  }
  const Shape &long_shape() const {
    if (const Shape *shape = transformed())
      return *shape;
    throw std::invalid_argument("an operator without a transform");
  }
  const Shape &image() const { return factors.front().from(); }
};

/// Bytes a pointwise factor reads beside the data: its maps or function, once more
/// for every coil that shares them.  What is spread along an axis (a map for all
/// frames) is read again there too, unless it is a line.
inline double read_beside(const Factor &f, int64_t points) {
  if (!f.weights)
    return 0;
  const bool matrix = f.kind == Kind::Matrix;
  const int64_t channels = matrix ? std::max<int64_t>(f.in.at(1), 1) : 1;
  const int64_t held = entries(f.held), bytes = held * f.item;
  if (f.places) // an index for every point, and entries for the sampled ones
    return double(points) / channels / f.places * (f.places * f.index + bytes);
  double wanted = double(points);
  if (matrix) {
    // A triangle packed in the first axis, or a matrix in the first two.
    int64_t all = f.held.at(0);
    if (!f.packed && f.held.size() > 1)
      all *= f.held[1];
    wanted = double(all) * points / channels;
  }
  if (held < wanted / 64 && bytes < 1 << 20)
    return double(bytes); // a line or a matrix: it stays cached
  return wanted * f.item;
}

/// Numbers multiplied: one for a map or a function, one for every coefficient a
/// matrix takes into each it gives.
inline double products(const Factor &f, int64_t points) {
  if (f.kind == Kind::Matrix)
    return double(points) * std::min(f.in.at(f.axis()), f.out.at(f.axis()));
  return f.weights ? double(points) : 0.0;
}

inline Operator::Operator(std::vector<Factor> of) : factors(std::move(of)) {
  if (factors.empty())
    throw std::invalid_argument("an operator without factors");
  int64_t before = 0; // the weights read last
  for (const Factor &f : factors) {
    if (f.kind == Kind::Moves)
      continue;
    Link s;
    s.in = f.from();
    s.out = f.to();
    if (f.kind == Kind::Transform) {
      before = 0;
      s.transform = true;
      for (int a : f.axes) {
        s.axes.push_back(a - int(s.in.size()));
        spatial = std::max(spatial, -s.axes.back());
      }
    } else {
      // `W^H W`: the second reads what the first has just read.
      const int64_t points = std::max(entries(s.in), entries(s.out));
      s.beside = f.weights && f.weights == before ? 0.0 : read_beside(f, points);
      s.held = std::min(s.beside, double(entries(f.held) * f.item + f.places * f.index));
      s.all = f.kind != Kind::Maps;
      // Maps lie behind an axis of coils, a matrix behind one or two of entries.
      const int64_t lead = s.all && f.kind != Kind::Matrix ? 0 : 1;
      s.item = true;
      for (int64_t a = lead; a + 2 < int64_t(f.held.size()); ++a)
        s.item = s.item && f.held[a] == 1;
      before = f.weights;
      s.pads = f.kind == Kind::Pad;
      s.products = products(f, points);
    }
    chain.push_back(std::move(s));
  }
}

// --- passes -------------------------------------------------------------------------

struct Pass {
  double moved = 0;     // bytes read and written
  double work = 0;      // points x log2(length) of transforms
  double flight = 0;    // bytes of the volumes one call works on
  int64_t calls = 1;    // launches
  bool library = false; // the transform is the library's
  bool apart = false;   // its lines do not lie along the innermost axis at all
  double points = 0;    // products between the transforms: maps, function, matrix
  double folds = 0; // points a fold's kernel takes the time of at the least
  bool meanwhile = false; // read and written while the transforms are at work
  double again = 0;       // bytes that another block of the launch has brought into the cache
  double gathered = 0;    // samples that a transform finds by a table as it loads or stores
  double fill = 1;        // the part of the card that the launch's blocks keep busy
};

/// Voxels below which the one pass of a fold does not fill a card: at 5 x 136 x 156
/// it is 39 blocks for the 84 processors of an A40 (src/tests/bench_epi.py).
constexpr double FOLD_FILLS = 6e5;
/// Points that go through a transform at once where images are many
/// (runtime/cuda/lines/callbacks.cuh, MRLANG_LINES_BATCH).
constexpr int64_t BATCH = 1 << 22;
/// What a card moves for a number read alone: 64 bytes, eight numbers.  A plan over
/// planes jumps from line to line in the image (A40, 192^3, rank 4, 8 coils: 211 ms,
/// where the whole transform took 76).
constexpr double ACROSS = 8;

inline double log2(int64_t n) { return std::log2(double(std::max<int64_t>(n, 2))); }

/// The trips through memory of the library's transform of so many places: one more where
/// a prime above 13 is in the length.  A40, 8 coils there and back, against the length
/// below: 164^3 (41) 6.6 ms more, a trip along each axis is 6.3; 134^3 (67) 3.4 of 3.4,
/// 40 x 255 x 255 (17) 1.7 of 2.6, 40 x 262 x 256 (131) 1.2 of 1.3; 135^3 (5) nothing.
inline int64_t library_trips(int64_t n) {
  for (int64_t p : {2, 3, 5, 7, 11, 13})
    while (n % p == 0)
      n /= p;
  return n > 1 ? 2 : 1;
}

using planes::steps;

/// The passes of the plain kernel, each one call for all there is.
inline std::vector<Pass> plain(const Operator &op) {
  std::vector<Pass> found;
  const auto &chain = op.chain;
  for (std::size_t i = 0; i < chain.size();) {
    Pass p;
    if (const Link &s = chain[i]; s.transform) {
      const double v = s.points();
      p.flight = COMPLEX * v;
      p.library = true;
      p.apart = std::find(s.axes.begin(), s.axes.end(), -1) == s.axes.end();
      for (int a : s.axes) {
        p.moved = 2 * COMPLEX * v * library_trips(s.length(a));
        p.work = v * log2(s.length(a));
        found.push_back(p);
      }
      ++i;
      continue;
    }
    const double first = double(entries(chain[i].in));
    double beside = 0, last = 0;
    for (; i < chain.size() && !chain[i].transform; ++i) {
      beside += chain[i].beside;
      p.points += chain[i].products;
      last = double(entries(chain[i].out));
    }
    p.moved = COMPLEX * (first + last) + beside;
    p.flight = COMPLEX * std::max(first, last) + beside;
    found.push_back(p);
  }
  return found;
}

/// The normal operator of a regular pattern (runtime/cuda/lines/fold.cuh), if this is
/// one.  Where the axes fold one after the other it is one pass: the image read and
/// written once, the maps read once, and there and back a short transform for every
/// coil.  Where all places fall at once and a transform is left, there are three for
/// every few coils: the image and their maps read and the sums written, the sums
/// transformed there and back, and the image added to.  So it is for the numbers of
/// places that a thread does not hold together (`in_three_any`), transform or none,
/// and where a convolution along the readout goes over the sums, one pass more.  With
/// several sets of folds the convolution goes over the acquired lines, which are fewer
/// yet, between two halves of the one pass (`folded_and_along`).
inline std::optional<Pass> folded(const Operator &op) {
  const Factor &last = op.factors.back();
  int64_t folds = 0, places = 0, sums = 0, sets = 0, acquired = 0;
  double work = 0;
  bool transforms = false, convolved = false;
  for (auto f = op.factors.rbegin(); f != op.factors.rend(); ++f) {
    if (f->kind == Kind::Fold && ++folds == 1)
      places = f->many, sums = entries(f->out);
    else if (f->kind == Kind::Fold && folds == 2)
      sets = f->many, acquired = entries(f->out);
    convolved |= f->kind == Kind::Pad;
    if (f->kind == Kind::Transform) {
      transforms |= f->axes.front() + 1 < int(f->out.size()); // else the convolution's own
      // After the first fold the data is as short as it gets before a transform.
      for (int a : f->axes)
        work += entries(f->out) * steps(f->out.at(a));
    }
  }
  if (folds < 2 || last.kind != Kind::Maps)
    return {};
  const int64_t image = entries(op.image()), held = entries(last.out);
  const double maps = read_beside(last, held);
  Pass p;
  p.points = 2.0 * held;
  p.work = work;
  const int64_t together[] = {2, 3, 4, 5, 6, 8, 9, 10, 12, 16}; // MRLANG_FOLDS_AT_ONCE
  const bool held_together =
      std::find(std::begin(together), std::end(together), places) != std::end(together);
  if (convolved)
    p.points += double(sums);
  if (!convolved && (folds > 2 || (!transforms && held_together))) {
    if (folds > 2) // the phases of the second fold, on the short lines
      p.points += 2.0 * sums;
    p.moved = double(2 * COMPLEX * image) + maps;
    p.folds = p.points * std::max(1.0, FOLD_FILLS / image);
  } else if (folds > 2) {
    const int64_t coils = held / image;
    const int64_t some = std::min(coils, std::max<int64_t>(places * sets, 4));
    const int64_t times = (coils + some - 1) / some;
    p.points += 2.0 * sums + double(acquired);
    p.moved = double(3 * COMPLEX * image * times) + 2 * maps + 4 * double(COMPLEX * acquired);
    p.calls = 3 * times;
    p.folds = p.points;
  } else {
    const int64_t coils = held / image;
    int64_t some = std::max<int64_t>(places / 2, 1); // fold.cuh, at_a_time
    some = std::min({coils, places < 4 ? 1 : some, held_together ? coils : int64_t(16)});
    const int64_t times = (coils + some - 1) / some;
    p.moved = double(3 * COMPLEX * image * times) + 2 * maps +
              (convolved ? 6 : 4) * double(COMPLEX * held / places);
    p.calls = ((transforms ? 3 : 2) + convolved) * times;
    p.folds = p.points;
  }
  p.flight = p.moved;
  return p;
}

/// The volumes a line kernel takes one after the other: the entries of the axes in
/// front of the transforms, but for those a matrix mixes.
inline int64_t volumes(const Operator &op) {
  const Shape &shape = op.long_shape();
  int64_t mixed = 1, all = 1;
  for (const Factor &f : op.factors)
    if (f.kind == Kind::Matrix)
      mixed = std::max({mixed, f.in.at(f.axis()), f.out.at(f.axis())});
  for (int a = 0; a + op.spatial < int(shape.size()); ++a)
    all *= shape[a];
  return std::max<int64_t>(all / mixed, 1);
}

/// The launches of a pass over flat images whose first axis has so many places by then,
/// and how many of them go over the coils of one image: neighbours go together,
/// coils, then slices and frames (lines.cuh, `together`).
struct Launches {
  int64_t coils = 1, items = 1;
  int64_t all() const { return coils * items; }
};
inline Launches launches(const Operator &op, int64_t places) {
  const int64_t all = volumes(op);
  const size_t wide = op.image().back();
  const size_t mixed = entries(op.long_shape()) /
                       (all * op.long_shape().back() * op.long_shape().end()[-2]);
  const size_t coils = std::max<int64_t>(op.long_shape().front(), 1);
  const size_t items = std::max<size_t>(size_t(all) / coils, 1);
  const auto some = planes::together(places * wide, mixed, wide, coils, items);
  return {int64_t((coils + some.coils - 1) / some.coils),
          int64_t((items + some.items - 1) / some.items)};
}

/// The passes of the generated line kernel, a volume at a time.
inline std::vector<Pass> lines(const Operator &op) {
  if (const auto one = folded(op))
    return {*one};
  // Flat images: neighbouring blocks read the same image, maps and function, which a
  // launch then takes from the card's memory once, and so with the sum over the coils.
  const Launches flat =
      op.spatial == 2 ? launches(op, op.long_shape().end()[-2]) : Launches{};
  struct Row {
    double in = 0, out = 0, work = 0, beside = 0, products = 0;
  };
  std::vector<Row> found;
  Row waiting;                  // what goes into the pass that comes next
  std::map<int, int64_t> filled; // what is read of the axes that a transform to come
                                 // finds longer
  int last = 0;                 // the axis of the pass before; none is 0
  const auto &chain = op.chain;
  for (std::size_t i = 0; i < chain.size(); ++i) {
    const Link &s = chain[i];
    if (!s.transform) {
      const int rank = int(s.in.size());
      if (s.pads)
        for (int a = -rank; a < 0; ++a)
          if (s.out[rank + a] > s.in[rank + a])
            filled[a] = s.in[rank + a];
      Row &where = found.empty() ? waiting : found.back();
      where.beside += op.spatial == 2 ? std::min(s.beside, s.held * (s.all ? flat.coils : 1) *
                                                               (s.item ? flat.items : 1))
                                      : s.beside;
      where.products += s.products;
      continue;
    }
    std::map<int, int64_t> crop, done;
    for (std::size_t j = i + 1; j < chain.size() && !chain[j].transform; ++j)
      if (chain[j].pads) {
        const Link &c = chain[j];
        const int rank = int(c.in.size());
        for (int a = -rank; a < 0; ++a)
          if (c.out[rank + a] < c.in[rank + a])
            crop[a] = c.out[rank + a];
      }
    auto points = [&] {
      int64_t n = entries(s.in);
      for (const auto &[a, k] : filled)
        if (!done.count(a))
          n = n / s.length(a) * k;
      for (const auto &[a, k] : done)
        n = n / s.length(a) * k;
      return double(n);
    };
    std::vector<int> order(s.axes);
    std::sort(order.begin(), order.end());
    const auto at = std::find(order.begin(), order.end(), last);
    const bool meet = at != order.end(); // undone around the factors in between
    if (meet) {
      order.erase(at);
      std::reverse(order.begin(), order.end());
      order.insert(order.begin(), last);
    }
    bool shares = meet;
    for (int a : order) {
      const double into = points();
      filled.erase(a);
      const double work = points() * steps(s.length(a));
      if (const auto c = crop.find(a); c != crop.end())
        done[a] = c->second;
      if (shares) {
        found.back().out = points();
        found.back().work += work;
      } else {
        found.push_back({into, points(), work, waiting.beside, waiting.products});
        waiting = {};
      }
      shares = false;
      last = a;
    }
  }
  const int64_t all = volumes(op);
  if (op.spatial == 2) {
    const double image = double(entries(op.image()) * flat.coils);
    if (op.factors.front().kind == Kind::Maps)
      found.front().in = std::min(found.front().in, image);
    if (op.factors.back().kind == Kind::Maps)
      found.back().out = std::min(found.back().out, 2 * image);
  }
  const std::size_t outer = op.spatial > 2 ? found.size() - 1 : 0;
  std::vector<Pass> passes;
  for (std::size_t i = 0; i < found.size(); ++i) {
    const Row &r = found[i];
    Pass p;
    const auto inside = int64_t(COMPLEX * std::max(r.in, r.out)) / all;
    p.calls = op.spatial == 2 ? flat.all()
                              : all * (i > 0 && i < outer ? cost::inner_slabs(inside) : 1);
    p.moved = COMPLEX * (r.in + r.out) + r.beside;
    p.work = r.work;
    p.flight = (COMPLEX * std::max(r.in, r.out) + r.beside) / p.calls;
    p.points = r.products;
    passes.push_back(p);
  }
  return passes;
}

/// What a processor of a card does in a kernel that keeps a plane in the cache, beside
/// what it does in a pass of a line kernel (A40: 9.7e9 of 1.31e10 steps x points a second).
constexpr double IN_PLANES = 0.74;
/// Device limits travel separately from calibrated rates. The default
/// reproduces the offline model for estimates with no live device.
struct Resources {
  planes::Capacity capacity = {};
  int reserved = 0;
  int per_block = 0;

  int held(double bytes) const { return capacity.held(bytes, reserved); }
  size_t available() const {
    const int limit = capacity.optin > 0 ? capacity.optin : int(planes::OPT_IN);
    return size_t(std::max(0, std::min(limit, capacity.shared - reserved)));
  }
};

/// The one pass of a flat normal operator whose slices stay in the cache of a card with so
/// many processors (runtime/cuda/lines/plane.cuh), if that is how it runs: `lines` are its
/// passes otherwise.
///
/// A coil of the slices under way takes as long as two launches, 11 us on an A40, beside the
/// transforms of a block.  A fit to eight cases, 192^2 to 512^2 with 1 and 4 coefficients,
/// within 20 %, ms: 256 x 256^2, 8 coils 10.9 for 10.0, zero-filled 128 x 192^2 6.5 and 6.4.  It
/// does not say what the 11 us are.  Not the two meetings of the blocks: with two or three
/// coils between them 192 x 192^2 took 7 and 16 % more, as their half-done planes, 3.4 MiB,
/// no longer stay in the cache beside the maps that are read meanwhile.
inline std::optional<Pass> plane(const Operator &op, const std::vector<Pass> &lines,
                                 int64_t processors, Resources resources = {}) {
  if (processors <= 0 || op.spatial != 2 || lines.size() != 3)
    return {};
  const Link *first = nullptr;
  double points = 0, beside = 0;
  for (const Link &s : op.chain) {
    if (s.transform && !first)
      first = &s;
    points += s.products;
    beside += s.beside;
  }
  const Shape &image = op.image(), &wide = first->in;
  if (image.size() < 2 || first->axes.size() != 2)
    return {};
  const int64_t n0 = image[image.size() - 2], n1 = image.back();
  const int64_t P0 = wide[wide.size() - 2], P1 = wide.back();
  int64_t count = 1;
  for (const Factor &f : op.factors)
    if (f.kind == Kind::Matrix)
      count = std::max(count, f.in.at(f.axis()));
  const int64_t items = entries(image) / (n0 * n1 * count);
  if (items < 1) // the matrix runs over something that is not in the image, as segments are
    return {};
  const int64_t coils = entries(wide) / (P0 * P1 * count * items);
  if (items * coils < 2)
    return {};
  const planes::Slices s{size_t(n0), size_t(n1), size_t(P0), size_t(P1), size_t(count), size_t(items)};
  const auto a = planes::best(s, size_t(processors),
                              [&](size_t room) { return resources.held(double(room)); });
  if (!a)
    return {};
  Pass p;
  p.meanwhile = true;
  p.moved = 2 * COMPLEX * double(entries(image)) + beside;
  p.calls = 2 * int64_t(a.rounds) * coils;
  p.work = double(a.rounds * coils) * a.each * double(processors) / IN_PLANES * (a.pairs ? 2 : 1);
  return p;
}

/// The same for a volume whose pattern is alike along its last axis, the readout, if that is
/// how it runs (runtime/cuda/lines/columns.cuh, `columned_ahead`): a few places at a time,
/// image and maps, are turned in front of their planes, taken through the cache, and the
/// result is turned back.
inline std::vector<Pass> ahead(const Operator &op, const std::vector<Pass> &lines,
                               int64_t processors, Resources resources = {}) {
  const Factor &maps = op.factors.front();
  if (processors <= 0 || op.spatial != 3 || lines.size() != 3 || maps.kind != Kind::Maps ||
      op.factors.back().kind != Kind::Maps || op.image().size() != 3)
    return {};
  double beside = 0; // the weights'
  for (const Link &s : op.chain) {
    if (s.pads || (s.transform && s.axes != std::vector<int>{-3, -2}))
      return {};
    beside += s.all ? s.beside : 0;
  }
  for (const Factor &f : op.factors)
    if (f.kind == Kind::Matrix)
      return {};
  const Shape &image = op.image();
  const int64_t n0 = image[0], n1 = image[1], nx = image[2], coils = op.long_shape().front();
  const planes::Slices s{size_t(n0), size_t(n1), size_t(n0), size_t(n1), 1, size_t(nx)};
  const auto a = planes::best(s, size_t(processors),
                              [&](size_t room) { return resources.held(double(room)); });
  if (!a || !planes::pays(s, a, size_t(coils), size_t(maps.item)))
    return {};
  const double points = double(n0 * n1 * nx), read = double(coils * maps.item) * points;
  const int64_t size = planes::ahead(nx, a.slices, coils * maps.item + 2 * COMPLEX);
  const int64_t times = (nx + size - 1) / size;
  const int64_t rounds = times * ((size + a.slices - 1) / a.slices);
  Pass turns, p;
  turns.moved = 4 * COMPLEX * points + 2 * read;
  turns.flight = turns.moved;
  turns.calls = 3 * times;
  p.meanwhile = true;
  p.moved = 2 * COMPLEX * points + read + beside;
  p.calls = 2 * rounds * coils;
  p.work = double(rounds * coils) * a.each * double(processors) / IN_PLANES * (a.pairs ? 2 : 1);
  return {turns, p};
}

/// The three passes of such a volume with a temporal basis, if all its coils go together
/// (runtime/cuda/lines/strips.cuh): for a piece of the readout the image is read once and
/// the answer written once, and each coil's map is read once for all coefficients.
inline std::vector<Pass> strips(const Operator &op, const std::vector<Pass> &lines) {
  const Factor &maps = op.factors.front();
  if (op.spatial != 3 || lines.size() != 3 || maps.kind != Kind::Maps ||
      op.factors.back().kind != Kind::Maps || op.image().size() != 4)
    return {};
  for (const Link &s : op.chain)
    if (s.pads || (s.transform && s.axes != std::vector<int>{-3, -2}))
      return {};
  const Shape &image = op.image();
  const Shape across{image[0] * (image[0] + 1) / 2, image[1], image[2], 1};
  if (image[0] < 2 || std::none_of(op.factors.begin(), op.factors.end(),
                                   [&](const Factor &f) { return f.held == across; }))
    return {}; // no matrix across coefficients, one for all of the readout
  const int64_t nx = image.back(), coils = op.long_shape().front();
  if (coils < 2)
    return {};
  const double points = double(entries(image)), read = double(coils * maps.item) * points / image[0];
  const int64_t places = planes::piece(nx, coils), pieces = (nx + places - 1) / places;
  const int64_t some = std::max<int64_t>(1, std::min(coils, nx / places));
  const int64_t calls = pieces * ((coils + some - 1) / some);
  std::vector<Pass> three = lines;
  for (std::size_t i = 0; i < 3; ++i) {
    if (i != 1)
      three[i].moved = COMPLEX * (coils + 1) * points + read;
    three[i].calls = calls;
    three[i].flight = three[i].moved / double(calls);
  }
  return three;
}

/// The three passes of a volume that is transformed at the image's own size, for the five of
/// `lines`, if that is how it runs (runtime/cuda/lines/cube.cuh): the second axis goes with
/// the two others.
inline std::vector<Pass> cube(const Operator &op, const std::vector<Pass> &lines,
                              Resources resources = {}) {
  if (op.spatial != 3 || lines.size() != 5)
    return {};
  const Shape &wide = op.long_shape();
  for (const Link &s : op.chain)
    if (s.pads)
      return {};
  for (const Factor &f : op.factors)
    if (f.kind == Kind::Matrix)
      return {};
  const auto n = wide.end() - 3;
  if (!planes::cut_of(size_t(n[0]), size_t(n[1]), size_t(n[2]), resources.available()))
    return {};
  // The ends as they are, and the middle one, whose slabs are whole volumes; each takes a
  // part of the work of the passes left out.
  std::vector<Pass> three = {lines[0], lines[2], lines[4]};
  three[1].calls = lines[0].calls;
  three[1].flight = three[1].moved / double(three[1].calls);
  three[1].work = lines[0].work + lines[4].work;
  three[0].work = three[2].work = (lines[2].work + lines[1].work + lines[3].work) / 2;
  return three;
}

/// The passes of the line kernel on a card with so many processors.
inline std::vector<Pass> lines(const Operator &op, int64_t processors, Resources resources = {}) {
  std::vector<Pass> passes = lines(op);
  if (const auto one = plane(op, passes, processors, resources))
    return {*one};
  if (auto two = ahead(op, passes, processors, resources); !two.empty())
    return two;
  if (auto three = strips(op, passes); processors > 0 && !three.empty())
    return three;
  if (auto three = cube(op, passes, resources); processors > 0 && !three.empty())
    return three;
  return passes;
}

/// How callbacks.cuh goes over an operator: the points of an image, the images there
/// are, those in a batch, the coefficients a matrix mixes, and the part of the
/// spectra kept between the transforms.
struct Batches {
  int64_t volume = 1, items = 1, batch = 1, mixed = 1;
  double kept = 1;

  explicit Batches(const Operator &op) {
    const Shape &shape = op.long_shape(), &image = op.image();
    const int d = op.spatial;
    for (int a = std::max(int(shape.size()) - d, 0); a < int(shape.size()); ++a)
      volume *= shape[a];
    // As written: the last in the product's order is what counts.
    for (auto f = op.factors.rbegin(); f != op.factors.rend(); ++f)
      if (f->kind == Kind::Matrix) {
        mixed = std::max(mixed, f->in.at(f->axis()));
        if (f->places)
          kept = double(f->held.at(1)) / f->places;
      }
    for (int a = 0; a + d < int(image.size()); ++a)
      items *= image[a];
    items = std::max<int64_t>(items / mixed, 1);
    const int64_t some = std::max<int64_t>(BATCH / volume, 1);
    const int64_t runs = (items + some - 1) / some;
    batch = (items + runs - 1) / runs;
  }
};

/// Bytes the callbacks' kernel holds: the volume its transforms work in, as much again
/// for cuFFT, and the spectra between them, gathered or whole.
inline int64_t callback_volumes(const Operator &op) {
  const Batches b(op);
  const double held = b.mixed == 1 ? 2.0 : b.kept == 1.0 ? 1 + b.mixed : 2 + b.mixed * b.kept;
  return int64_t(double(COMPLEX * b.volume * b.batch) * held);
}

/// Bytes a processor's line kernel holds for images at their own size, of `coils` each: the
/// points of one, with every coefficient that a matrix mixes.  Flat images go a thread each,
/// and in a volume all threads work on one.  Which are few beside a series: 128 images of
/// 80 x 96 with 4 threads 0.2 of the 60 MiB that the library's transform would take.
inline int64_t host_volumes(const Operator &op, int64_t coils, int64_t threads) {
  const Batches b(op);
  const int64_t at_once = op.spatial < 3 ? std::min(threads, b.items * coils) : 1;
  return COMPLEX * b.volume * b.mixed * at_once;
}

/// The passes of the library's transform with everything else inside it
/// (runtime/cuda/lines/callbacks.cuh): those of the transform for every coil and
/// coefficient, what the maps and the function add to its first read and last write,
/// and a matrix's own pass over the samples it is kept at.  `alone`: along readouts the
/// function does not vary along, the two transforms cancel.
///
/// Where the first or the last axis of a transform has an odd length with a prime above
/// 13, the callback there costs the library two more trips.  A40, 8 coils, ms, plain and
/// callbacks: 40 x 255 x 255, all four transforms with one, 8.2 and 11.1 (7.1 and 10.8
/// told here, 6.1 without), 40 x 261 x 261 10.0 and 11.5; a CG of 255^3, four of its
/// six, 1.33 times as long with callbacks (1.37 told here, 0.87 without).  Measured, not
/// explained: even lengths with such a prime gain by callbacks (40 x 262 x 262 7.9 and
/// 5.7, 40 x 238 x 238 8.3 and 2.2, 164^3 18.5 and 14.7), and so do odd ones without
/// (135^3, 225^3).
inline std::vector<Pass> callbacks(const Operator &op, bool alone) {
  const Batches b(op);
  int64_t points = 0;
  for (const Link &s : op.chain)
    if (s.transform)
      points = std::max(points, entries(s.in));
  const int64_t calls = points / (b.volume * b.items) * ((b.items + b.batch - 1) / b.batch);
  Pass one;
  one.flight = double(COMPLEX * b.volume * b.batch);
  std::vector<Pass> found;
  for (const Link &s : op.chain) {
    Pass p = one;
    if (s.transform) {
      const double v = s.points();
      p.calls = calls;
      p.library = true;
      p.apart = std::find(s.axes.begin(), s.axes.end(), -1) == s.axes.end();
      const std::size_t axes = s.axes.size() - (alone ? 1 : 0);
      for (std::size_t j = 0; j < axes; ++j) {
        const int64_t length = s.length(s.axes[j]), trips = library_trips(length);
        const bool called = j == 0 || j + 1 == axes;
        const bool dear = called && trips > 1 && length % 2 == 1;
        p.moved = 2 * COMPLEX * v * (trips + (dear ? 2 : 0));
        p.work = v * log2(s.length(s.axes[j]));
        found.push_back(p);
      }
      continue;
    }
    const double v = double(std::max(entries(s.in), entries(s.out)));
    p.moved = s.beside;
    if (alone && s.products <= v) // the image and the maps are read across their lines
      p.moved = ACROSS * s.beside + (ACROSS - 1) * COMPLEX * v;
    // A matrix reads and writes what the transforms have left there, and those touch
    // the places it is kept at only: they were counted above with whole volumes.
    const bool matrix = s.products > v;
    if (matrix)
      p.moved += (4 * b.kept - 2) * COMPLEX * v;
    p.calls = matrix ? calls / b.mixed : 0;
    p.points = s.products * (matrix ? b.kept : 1.0);
    found.push_back(p);
  }
  return found;
}

} // namespace mrlang::counts

#endif
