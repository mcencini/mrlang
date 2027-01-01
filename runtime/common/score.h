// What the passes of a plan (compose.h) cost a card, counted from the plan itself, so that
// any two plans of one product can be compared.  Part of the planner.
//
// The counts are those of counts.h, which walks an operator's factors and knows a few ways to
// run them.  Here nothing is known but the passes: what each reads, writes and transforms.  The
// time is that of card.h, with the numbers of the machine in use.  A size or a card's name has
// no say.  What cannot be told is no count at all rather than zero.

#ifndef MRLANG_COMMON_SCORE_H
#define MRLANG_COMMON_SCORE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "../cuda/lines/planes.h"
#include "card.h"
#include "compose.h"

namespace mrlang::score {

using compose::Triple;

inline double entries(const Triple &n) { return double(n[0]) * double(n[1]) * double(n[2]); }

/// What is asked of a card beside its speeds (card.h), each unknown where it is 0 or null.
struct Room {
  double processors = 0;
  double reserved = 0; ///< bytes of shared memory a processor keeps for itself with each block
  int64_t (*tile)(int64_t length, int axis) = nullptr; ///< lines of a block
  int64_t most = 0; ///< images of a matrix beyond which each item has launches of its own
  int64_t rows = 0; ///< and how many rows one of them makes, where it has more columns than that
  planes::Capacity capacity = {}; ///< offline estimate unless supplied by the device
};

/// The part of a card that so many blocks keep busy, each with `bytes` of shared memory: all of
/// it if that is not known.
inline double filled(double blocks, double bytes, const Room &room) {
  if (!(room.processors > 0) || !(blocks > 0))
    return 1;
  const int each = room.capacity.held(bytes, room.reserved);
  if (!each)
    return 1;
  return std::min(1.0, blocks / (room.processors * each));
}

/// Entries of a list that has `s` steps along the axes of `n`: none along an axis, one.
inline double held(const Triple &n, const Triple &s) {
  double all = 1;
  for (size_t d = 0; d < 3; ++d)
    all *= s[d] ? double(n[d]) : 1.0;
  return all;
}

/// Bytes that the images of a launch read or write on one side of a pass, those of the memory
/// and those that another image of the launch has brought into the cache.
struct Side {
  double memory = 0, again = 0;
  void take(double bytes, double images, double apart) {
    memory += bytes * apart;
    again += bytes * (images - apart);
  }
};

/// The places of a box that a side of a pass reads or writes: all, or of the axes from `begin` to
/// `end` only so many together, those that a table names.
struct Reach {
  Triple box{};
  int begin = 0, end = 0;
  double many = 0;
  /// Entries of a list that has `s` steps along the axes: none along an axis, one.
  double of(const Triple &s) const {
    double beside = 1, among = 1;
    for (int d = 0; d < 3; ++d)
      if (s[size_t(d)])
        (begin <= d && d < end ? among : beside) *= double(box[size_t(d)]);
    return beside * (begin < end ? std::min(among, many) : 1.0);
  }
};

/// The same of a box `n` whose axes the table is about have the extents `of`.
inline Reach reach(const compose::Table &t, Triple n, const Triple &of, int64_t many) {
  for (int d = t.begin; d < t.end; ++d)
    n[size_t(d)] = of[size_t(d)];
  return {n, t.begin, t.end, double(many)};
}

/// What the two sides of a pass touch, and what lies in the middle.
struct Reached {
  Reach load, store, middle;
};
inline Reached reached(const compose::Pass &p) {
  using compose::Pass;
  if (p.kind == Pass::PICK || p.kind == Pass::FOLD) {
    const Reach grid = reach(p.table, p.in, p.grid, p.table.many),
                samples = reach(p.table, p.in, p.samples, p.table.all);
    const bool picks = p.kind == Pass::PICK;
    return {picks && p.forward ? grid : samples, picks && !p.forward ? grid : samples, grid};
  }
  const auto one = [](const compose::Place &at, const Triple &n) {
    return at.table.many ? reach(at.table, n, at.samples, at.table.all) : Reach{n};
  };
  Reached r{one(p.load, p.in), one(p.store, p.out), Reach{p.in}};
  if (p.kind == Pass::INNER || p.kind == Pass::ROUND) // of the spectrum, all of it
    r.middle.box[size_t(p.axis)] = p.length;
  return r;
}

/// Bytes of a table's lists: the entries, where those of each place begin and, for a pick or a
/// fold, which place that is.  A transform goes over `places`, all there are.
inline double listed(const compose::Table &t) { return 4 * double(t.all + 2 * t.many + 1); }
/// Of a pick that goes sample by sample: the place of each.
inline double places(const compose::Pass &p) {
  double all = 1;
  for (int d = p.table.begin; d < p.table.end; ++d)
    all *= double(p.samples[size_t(d)]);
  // And their order, by which those of one place follow each other (`pass_read`).
  const bool ordered = p.table.most > 1 && double(p.table.all) == all && p.table.end < 3;
  return 4 * all * (ordered ? 2 : 1);
}
inline double listed(const compose::Table &t, const Triple &grid) {
  double places = 1;
  for (int d = t.begin; d < t.end; ++d)
    places *= double(grid[size_t(d)]);
  return 4 * (double(t.all) + places + 1);
}

/// Whether two passes of a launch read or write the same image: of the input, of the output or, if
/// they are of one part, of the working memory.
inline bool alike(const compose::Place &a, const compose::Place &b, bool inside) {
  return a.image == b.image && a.array == b.array && (inside || a.array < 0);
}

/// The arrays that a pass has read, each from an address on: how many bytes of it.
using Seen = std::vector<std::pair<const void *, double>>;

/// Those of `bytes` from `data` on that were not read yet.  Weights may begin at one address and
/// step differently, such as one number of a map beside the map.
inline double fresh(Seen &seen, const void *data, double bytes) {
  for (auto &[at, had] : seen)
    if (at == data) {
      const double more = std::max(0.0, bytes - had);
      had += more;
      return more;
    }
  seen.emplace_back(data, bytes);
  return bytes;
}

/// One side of a pass over the places `n` for `items` parts, or passes `inside` one, of which
/// `next` is the second, and all that `times`, `far` the first of the second time.  Weights that the
/// pass has `seen` are still in the cache or in the block.
/// `images` that it has weights for: they may all be read from one, or added up into one.  `axis`: of
/// the transform, along which weights that it finishes are samples of a kernel (`Weight::half`).
inline Side side(const compose::Place &at, const compose::Place *next, const Reach &n, int64_t images,
                 int64_t items, bool stores, bool inside, int axis, Seen &seen,
                 const compose::Place *far = nullptr, bool within = false, int64_t times = 1) {
  Side found;
  const double all = double(items), more = double(times);
  // Of the images of all items, those that are `apart`; and the same of the times.
  const auto take = [&](double bytes, double images, double apart, bool again) {
    found.take(bytes, images * more, apart * (again ? 1 : more));
  };
  const bool one = next && alike(at, *next, inside);
  const int64_t apart = at.step ? images : 1;
  const double image = 8 * n.of({1, 1, 1}) * double(apart * std::max<int64_t>(at.row.many, 1));
  take(image, all, one ? 1 : all, far && alike(at, *far, within));
  if (stores && at.adds) // reads what is there
    take(image, 1, 1, false);
  if (stores && next && next->adds)
    take(image, all - 1, one ? 0 : all - 1, false);
  if (at.table.many)
    take(fresh(seen, at.table.entries, listed(at.table, at.grid)), all, 1, true);
  if (at.fills) { // and the zeros between them
    take(8 * (entries(n.box) - n.of({1, 1, 1})) * double(apart), all, all, false);
    take(4 * double(at.table.many * at.table.each), all, 1, true);
  }
  for (size_t k = 0; k < at.weights.size(); ++k) {
    const compose::Weight &w = at.weights[k];
    const auto shares = [&](const compose::Place *o, bool part) { // a half is of its part
      return o && o->weights[k].data == w.data && (w.half < 0 || part);
    };
    const double places = w.half < 0 ? n.of(w.s) : entries(compose::half_of(w.kernel, n.box, axis)),
                 bytes = double(compose::bytes_of(w.number)) * double(!w.step ? 1 : w.first ? double(w.first) : images) * places;
    take(fresh(seen, w.data, bytes), all, shares(next, inside) ? 1 : all, shares(far, within)); // there and back by the same numbers: once
  }
  return found;
}

/// Steps of a radix of two (planes.h) times points of the transforms in a pass, one image.
inline double transforms(const compose::Pass &p) {
  using compose::Pass;
  Triple n;
  for (size_t d = 0; d < 3; ++d)
    n[d] = std::max(p.in[d], p.out[d]);
  const auto steps = [](int64_t length) { return length > 1 ? planes::steps(length) : 0.0; };
  switch (p.kind) {
  case Pass::LINE:
  case Pass::INNER:
  case Pass::ROUND:
    n[size_t(p.axis)] = p.length;
    return (p.kind == Pass::LINE ? 1 : 2) * entries(n) * steps(p.length);
  case Pass::SIDE: // the last axis, and the part of the second that lies with it
    return entries(n) * (steps(n[2]) + steps(p.cut[0]));
  case Pass::TURN:
    return 2 * entries(n) * (steps(n[0]) + steps(p.cut[1]));
  default:
    return 0;
  }
}

/// The images that a launch begins rather than adds to, which get the zeros where no sample goes.
/// It may end one image and begin the next (`begun` of any.cu).
inline double begun(const compose::Pass &p, const compose::Pass *next, int64_t many, bool inside) {
  const bool others = next && !next->store.adds && !alike(p.store, next->store, inside);
  return (p.store.adds ? 0 : 1) + (others ? double(many - 1) : 0.0);
}

/// One launch: `many` passes that do the same, the first and the `next` of them, if there is one,
/// and all that `times` (`compose::Group`).  `inside`: they are of one part.
inline counts::Pass launch(const compose::Pass &p, const compose::Pass *next, int64_t many,
                           const Room &room, int64_t times = 1, bool inside = false,
                           const compose::Pass *far = nullptr, bool within = false) {
  using compose::Pass;
  const int64_t made = p.matrices.size() == 1 ? p.rows : p.count;
  const double items = double(many), more = double(times);
  counts::Pass c;
  Seen seen;
  const auto add = [&](const Side &s) { c.moved += s.memory, c.again += s.again; };
  const Reached at = reached(p);
  add(side(p.load, next ? &next->load : nullptr, at.load, p.count, many, false, inside, p.axis, seen,
           far ? &far->load : nullptr, within, times));
  add(side(p.store, next ? &next->store : nullptr, at.store, made, many, true, inside, p.axis, seen,
           far ? &far->store : nullptr, within, times));
  if (p.table.many) {
    Side s;
    s.take(p.listed ? places(p) : listed(p.table), items * more, 1);
    if (p.listed) { // a place is read again for each sample more, soon after; padding is zero
      const double some = at.store.of({1, 1, 1}), images = double(p.count) * items * more;
      s.again += 8 * std::max(0.0, some - at.load.of({1, 1, 1})) * images;
      s.memory += 8 * (entries(at.store.box) - some) * begun(p, next, many, inside) * more;
    }
    add(s);
  }
  // Where all coils read one image and write one, a block reads it once and adds them up itself.
  if (next && next->load.image == p.load.image && next->store.image == p.store.image &&
      p.load.array < 0 && p.store.array < 0)
    c.again = 0;
  // Between two matrices lie as many images as the first one makes.
  const int64_t between = p.matrices.size() > 1 ? p.rows : p.count;
  double lists = double(p.load.weights.size() + p.store.weights.size() + p.middle.size());
  for (size_t j = 0; j < p.middle.size(); ++j) {
    Side s;
    const compose::Weight &w = p.middle[j];
    const double bytes = double(compose::bytes_of(w.number)) * at.middle.of(w.s) * double(!w.step ? 1 : w.first ? double(w.first) : between);
    s.take(fresh(seen, w.data, bytes), items * more,
           (next && next->middle[j].data == w.data ? 1 : items) * (far && far->middle[j].data == w.data ? 1 : more));
    add(s);
  }
  for (size_t j = 0; j < p.matrices.size(); ++j) {
    Side s;
    const compose::Matrix &m = p.matrices[j];
    const double of = double(p.rows ? p.rows : p.count) * double(p.count);
    const double kept = m.packed ? double(p.count) * double(p.count + 1) / 2 : of;
    lists += of / double(std::max<int64_t>(p.count, 1));
    // What is used there and back is there already.
    const bool again = j > 0 && m.data == p.matrices[0].data;
    const double entries = double(compose::bytes_of(m.number)) * kept;
    const auto apart = [&](const auto &same) {
      return (next && same(next->matrices[j]) ? 1 : items) * (far && same(far->matrices[j]) ? 1 : more);
    };
    const double images = items * more;
    const double across = apart([&](const compose::Matrix &o) { return o.data == m.data && o.kept == m.kept; });
    if (const compose::Blend &b = m.blend; b.data) { // a few matrices, and their weights at a place
      if (!again)
        s.take(entries * double(b.count), images, across);
      if (j == 0 || b.data != p.matrices[0].blend.data)
        s.take(double(compose::bytes_of(b.number)) * at.middle.of(m.s) * double(b.next ? b.count : 1), images,
               apart([&](const compose::Matrix &o) { return o.blend.data == b.data; }));
    } else if (!again && m.kept) { // at some of the places, and where: two numbers for a line
      const double places = at.middle.of(m.s);
      s.take(entries * m.share * places * (m.line ? double(p.in[2]) : 1), images, across);
      s.take(4 * (m.line ? 2 : 1) * places, images, apart([&](const compose::Matrix &o) { return o.kept == m.kept; }));
    } else if (!again) {
      s.take(entries * at.middle.of(m.s), images, across);
    }
    add(s);
  }
  const double points = std::max(entries(p.in), entries(p.out)) * double(p.count) * items * more;
  c.points = lists * points;
  for (const compose::Place *at : {&p.load, &p.store})
    if (at->table.many) {
      double rest = 1;
      for (int d = 0; d < 3; ++d)
        rest *= at->table.begin <= d && d < at->table.end ? 1.0 : double(p.in[size_t(d)]);
      c.gathered += double(at->table.all) * rest * double(p.count) * items * more;
    }
  c.work = transforms(p) * double(p.count) * items * more;
  c.flight = c.moved;
  // Those that add to one image wait for each other in a block: a launch has the blocks of one.
  const bool waits = next && next->store.adds && alike(p.store, next->store, inside);
  if (c.work > 0 && room.tile) {
    const bool side = p.kind == Pass::SIDE, turn = p.kind == Pass::TURN;
    const int axis = side ? 2 : turn ? 0 : p.axis;
    const int64_t length = side || turn ? std::max(p.in[size_t(axis)], p.out[size_t(axis)]) : p.length;
    // A volume's three trips have as many lines as the cut of the second axis (cube.cuh).
    const double lines = p.kind == Pass::INNER && p.count > 1 && axis != 2 ? double(p.count * int64_t(planes::BESIDE))
                         : side ? double(p.cut[0]) : turn ? double(p.cut[1] * int64_t(planes::CUT_COLUMNS))
                                                        : double(room.tile(length, axis));
    if (lines > 0)
      c.fill = filled(points / (waits ? items : 1) / double(std::max(p.in[size_t(axis)], p.out[size_t(axis)])) / lines,
                      8 * double(planes::shared_values(size_t(length), size_t(lines))), room);
  }
  return c;
}

/// The launch that writes zeros to all of an image before a table's samples or places are put in
/// some of it, or no bytes (`unreached` and `folded` of any.cu).
inline counts::Pass zeros(const compose::Pass &p, const compose::Pass *next, int64_t many, bool inside) {
  using compose::Pass;
  const bool picks = p.kind == Pass::PICK || p.kind == Pass::FOLD;
  const compose::Table &t = picks ? p.table : p.store.table;
  counts::Pass c;
  const double zeroed = begun(p, next, many, inside);
  if (!t.many || zeroed == 0 || p.store.fills || p.listed)
    return c;
  Triple box = p.out;
  double whole = 1;
  const bool places = p.kind == Pass::PICK && !p.forward;
  const Triple &made = !picks ? p.store.samples : places ? p.grid : p.samples;
  for (int d = t.begin; d < t.end; ++d) {
    box[size_t(d)] = made[size_t(d)];
    whole *= double(made[size_t(d)]);
  }
  if (double(places ? t.many : t.all) >= whole)
    return c;
  c.moved = c.flight = 8 * entries(box) * zeroed;
  return c;
}

/// Whether a pass has a matrix whose items do not go together (`wide_kernel` of any.cuh).
inline bool apart(const compose::Pass &p, const Room &room) {
  return p.kind == compose::Pass::MATRIX && !p.matrices.empty() &&
         (p.matrices[0].blend.data ||
          (room.most > 0 && (p.count > room.most || (p.matrices.size() == 1 && p.rows > room.most))));
}

/// Its launches for one item: where it is long on both sides so many rows at a time, each of
/// which reads all images.
inline std::vector<counts::Pass> rows(const compose::Pass &p, const Room &room) {
  if (p.matrices.size() != 1 || !(room.rows > 0) || p.count <= room.rows || p.rows <= room.rows)
    return {launch(p, nullptr, 1, room)};
  std::vector<counts::Pass> all;
  compose::Pass some = p;
  for (int64_t i = 0; i < p.rows; i += room.rows) {
    some.rows = std::min(room.rows, p.rows - i);
    some.store.adds = p.store.adds || (p.store.step == 0 && i > 0);
    all.push_back(launch(some, nullptr, 1, room));
  }
  return all;
}

/// What it takes to make such weights along the two other axes, before the first pass that needs them.
inline counts::Pass laid(const compose::Pass &p) {
  counts::Pass c;
  for (const compose::Place *at : {&p.load, &p.store})
    for (const compose::Weight &w : at->weights)
      if (w.made() && w.lays) {
        const Triple box = compose::half_of(w.kernel, at == &p.load ? p.in : p.out, p.axis);
        c.moved = c.flight = 8 * (entries(box) + entries(w.kernel.m));
        c.points = entries(box) * double(w.kernel.m[2]);
      }
  return c;
}

/// The passes of a plan, group by group; `together`: with like ones of a part in one launch
/// (`compose::alongside`).
inline std::vector<counts::Pass> launches(const compose::Plan &plan,
                                          const std::vector<compose::Group> &groups,
                                          const Room &room, bool together = false) {
  std::vector<counts::Pass> all;
  if (plan.clears) { // a launch that only writes zeros
    counts::Pass zeros;
    zeros.moved = zeros.flight = 8 * double(plan.outputs) * entries(plan.output);
    all.push_back(zeros);
  }
  for (const compose::Group &g : groups)
    for (size_t k = 0; k < plan.parts[size_t(g.first)].passes.size();) {
      const compose::Part &part = plan.parts[size_t(g.first)];
      const int64_t n = together ? compose::alongside(plan, part, k, 1 << 15) : 1;
      const compose::Crossed how = compose::crossed(plan, g, k, n);
      for (int64_t i = 0; i < n; ++i) // one for each part, whatever goes together
        if (const counts::Pass first = laid(part.passes[k + size_t(i)]); first.moved > 0)
          all.insert(all.end(), size_t(g.all()), first);
      if (n > 1 && how == compose::Crossed::APART) {
        compose::by_parts(plan, g, k, n, [&](const compose::Part &one, size_t first, int64_t many) {
          const compose::Pass &p = one.passes[first], *next = many > 1 ? &one.passes[first + 1] : nullptr;
          if (const counts::Pass before = zeros(p, next, many, many > 1); before.moved > 0)
            all.push_back(before);
          if (!apart(p, room))
            all.push_back(launch(p, next, many, room, 1, many > 1));
          else
            for (int64_t i = 0; i < many; ++i)
              for (const counts::Pass &c : rows(p, room))
                all.push_back(c);
        });
        k += size_t(n);
        continue;
      }
      const bool passes = n > 1 && how != compose::Crossed::ACROSS;
      const compose::Pass *next = passes        ? &part.passes[k + 1]
                                  : g.items > 1 ? &plan.parts[size_t(g.first) + 1].passes[k]
                                                : nullptr;
      const int64_t many = passes ? n : g.items;
      // Groups one behind the other of which each has a launch of its own here.
      const bool alone = n < 2 && g.times > 1 && !compose::detail::doubled(plan, g, k);
      const int64_t times = n < 2 ? (alone ? 1 : g.times) : how == compose::Crossed::ACROSS ? n : g.items;
      const int64_t again = alone ? g.times : 1;
      // The first of the second time: of the next part, or the next pass where parts add up.
      const compose::Pass *far = times < 2 ? nullptr
                                 : how == compose::Crossed::ACROSS ? &part.passes[k + 1]
                                 : &plan.parts[size_t(g.first + (passes ? 1 : g.items))].passes[k];
      const auto add = [&](counts::Pass c, int64_t times) {
        for (double *const what : {&c.moved, &c.again, &c.points, &c.gathered, &c.work, &c.flight})
          *what *= double(times);
        for (int64_t i = 0; i < again; ++i)
          all.push_back(c);
      };
      if (const counts::Pass first = zeros(part.passes[k], next, many, passes); first.moved > 0)
        add(first, times);
      if (apart(part.passes[k], room))
        for (int64_t i = 0; i < many * times; ++i)
          for (const counts::Pass &c : rows(part.passes[k], room))
            add(c, 1);
      else
        add(launch(part.passes[k], next, many, room, times, passes, far, how == compose::Crossed::ACROSS), 1);
      k += size_t(n);
    }
  return all;
}

/// Planes of a plan as planes.h counts them; no items: not this way.
/// `columns`: those of a block, where they were asked for.  `turned`: planes along the last axis
/// are brought together first.
inline planes::Slices slices(const compose::Plan &plan, const compose::Planes &some, size_t columns = 0,
                             bool turned = false) {
  const auto &passes = plan.parts[size_t(some.first)].passes;
  const compose::Pass &there = passes[0], &row = passes[1], &back = passes[2];
  const size_t beside = some.row == 2 || turned ? 1 : planes::BESIDE;
  const size_t across = size_t(there.in[size_t(some.across(there.axis))]);
  if (across % beside)
    return {};
  return {size_t(std::max(there.from + there.in[size_t(there.axis)], back.to + back.out[size_t(there.axis)])),
          size_t(there.in[size_t(some.row)]) * beside, size_t(there.length), size_t(row.length), 1,
          size_t(some.items) * (across / beside), beside, columns};
}

/// The same with the three passes of a plane in one launch, or none: it is not known how many
/// `processors` the card has, or the planes do not fit it.
inline std::optional<std::vector<counts::Pass>>
in_planes(const compose::Plan &plan, const std::vector<compose::Planes> &all, const Room &room,
          size_t columns = 0, bool turned = false) {
  const double processors = room.processors;
  if (all.empty() || !(processors > 0))
    return {};
  std::vector<counts::Pass> found;
  for (const compose::Planes &some : all) {
    const planes::Slices s = slices(plan, some, columns, turned);
    const planes::Laid a = s.items ? planes::best(s, size_t(processors), [&](size_t bytes) {
      return std::min(room.capacity.held(double(bytes), room.reserved), planes::TOGETHER);
    }) : planes::Laid{};
    if (!a)
      return {};
    counts::Pass c;
    c.meanwhile = true;
    // What the coils of an image read and write is with the first one's launch.
    const auto of = [&](int64_t item, int64_t coil) -> const compose::Part & {
      return plan.parts[size_t(some.first + item * some.item + coil * some.coil)];
    };
    // Weights that lie as the planes do are read and written once more where those are turned,
    // an item after the other.
    const auto times = [&](const compose::Weight &w) -> double {
      return turned && w.s[2] == 1 && (w.s[0] || w.s[1]) ? 3 : 1;
    };
    const double items = double(some.items), coils = double(some.coils);
    Seen seen;
    for (size_t k = 0; k < 3; ++k) {
      const compose::Pass &p = of(0, 0).passes[k];
      const compose::Pass *item = some.items > 1 ? &of(1, 0).passes[k] : nullptr;
      const compose::Pass *coil = some.coils > 1 ? &of(0, 1).passes[k] : nullptr;
      const auto lists = [&](const std::vector<compose::Weight> compose::Place::*at, bool load, const Triple &n) {
        const auto &w = (load ? p.load : p.store).*at;
        for (size_t j = 0; j < w.size(); ++j) {
          const auto apart = [&](const compose::Pass *next) {
            return next && ((load ? next->load : next->store).*at)[j].data != w[j].data;
          };
          c.moved += times(w[j]) * fresh(seen, w[j].data, double(compose::bytes_of(w[j].number)) * held(n, w[j].s)) *
                     (turned || apart(item) ? items : 1) * (apart(coil) ? coils : 1);
        }
      };
      lists(&compose::Place::weights, true, p.in);
      lists(&compose::Place::weights, false, p.out);
      for (size_t j = 0; j < p.middle.size(); ++j) {
        const compose::Weight &w = p.middle[j];
        c.moved += times(w) * fresh(seen, w.data, double(compose::bytes_of(w.number)) * reached(p).middle.of(w.s)) *
                   (turned || (item && item->middle[j].data != p.middle[j].data) ? items : 1) *
                   (coil && coil->middle[j].data != p.middle[j].data ? coils : 1);
      }
    }
    const compose::Part &first = of(0, 0), *const second = some.items > 1 ? &of(1, 0) : nullptr;
    const auto images = [&](const compose::Place &at, const compose::Place &next) { return alike(at, next, false) ? 1 : items; };
    const double each = turned ? 3 * 8 : 8;
    c.moved += each * (second ? images(first.passes[0].load, second->passes[0].load) : 1) * entries(first.passes[0].in);
    c.moved += each * (second ? images(first.passes[2].store, second->passes[2].store) : 1) * entries(first.passes[2].out);
    c.calls = 2 * int64_t(a.rounds) * some.coils;
    // A block takes as long alone on its processor as beside another one: it waits for the other
    // blocks of its slice either way, and nobody uses that time.  So one block a processor counts
    // as two.  A40, 8 coils, ms with one and with two: 192 x 192^2 6.4 and 4.6, told 7.5 and 4.9;
    // 256 x 256^2 15.2 and 9.8, told 17.6 and 10.9.
    c.work = double(a.rounds) * coils * a.each * processors / counts::IN_PLANES * planes::TOGETHER;
    found.push_back(c);
  }
  return found;
}

} // namespace mrlang::score

#endif
