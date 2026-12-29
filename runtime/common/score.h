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
};

/// The part of a card that so many blocks keep busy, each with `bytes` of shared memory: all of
/// it if that is not known.
inline double filled(double blocks, double bytes, const Room &room) {
  if (!(room.processors > 0) || !(blocks > 0))
    return 1;
  const double each = std::max(1.0, std::floor(double(counts::SHARED) / (bytes + room.reserved)));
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

/// One side of a pass over the box `n` for `items` parts, of which `next` is the second.  Weights
/// that the pass has `seen` are still in the cache or in the block.  `inside`: it is of the same
/// part, whose arrays they share.
inline Side side(const compose::Place &at, const compose::Place *next, Triple n, int64_t images,
                 int64_t items, bool stores, std::vector<const void *> *seen, bool inside) {
  Side found;
  Triple box = n;
  for (int d = at.table.begin; d < at.table.end; ++d)
    box[size_t(d)] = at.samples[size_t(d)];
  // Of a table's places, the samples that it names and no others.
  double part = 1;
  if (at.table.many) {
    double grid = 1;
    for (int d = at.table.begin; d < at.table.end; ++d)
      grid *= double(box[size_t(d)]);
    part = std::min(1.0, double(at.table.all) / grid);
  }
  const double all = double(items);
  const bool one = next && next->image == at.image && (at.array < 0 || inside);
  found.take(8 * part * entries(box) * double(images * std::max<int64_t>(at.row.many, 1)) *
                 (stores && at.adds ? 2 : 1),
             all, one ? 1 : all);
  if (at.table.many)
    found.take(4 * double(at.table.all), all, 1);
  if (at.fills) { // and the zeros between them
    found.take(8 * (1 - part) * entries(box) * double(images), all, all);
    found.take(4 * double(at.table.many * at.table.each), all, 1);
  }
  for (size_t k = 0; k < at.weights.size(); ++k) {
    const compose::Weight &w = at.weights[k];
    const bool same = next && next->weights[k].data == w.data;
    if (std::find(seen->begin(), seen->end(), w.data) == seen->end())
      found.take(double(compose::bytes_of(w.number)) * part * held(box, w.s) * double(w.step ? images : 1),
                 all, same ? 1 : all);
    seen->push_back(w.data);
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

/// One launch: `many` passes that do the same, the first and the `next` of them, if there is one,
/// and all that `times` (`compose::Group`).
inline counts::Pass launch(const compose::Pass &p, const compose::Pass *next, int64_t many,
                           const Room &room, int64_t times = 1, bool inside = false) {
  using compose::Pass;
  const int64_t made = p.matrices.size() == 1 ? p.rows : p.count;
  const double items = double(many);
  counts::Pass c;
  std::vector<const void *> seen;
  const auto add = [&](const Side &s) { c.moved += s.memory, c.again += s.again; };
  add(side(p.load, next ? &next->load : nullptr, p.in, p.count, many, false, &seen, inside));
  add(side(p.store, next ? &next->store : nullptr, p.out, p.store.step ? made : 1, many, true, &seen, inside));
  // Where all coils read one image and write one, a block reads it once and adds them up itself.
  if (next && next->load.image == p.load.image && next->store.image == p.store.image &&
      p.load.array < 0 && p.store.array < 0)
    c.again = 0;
  double lists = double(p.load.weights.size() + p.store.weights.size() + p.middle.size());
  for (size_t j = 0; j < p.middle.size(); ++j) {
    Side s;
    const compose::Weight &w = p.middle[j];
    s.take(double(compose::bytes_of(w.number)) * held(p.in, w.s) * double(w.step ? p.count : 1), items,
           next && next->middle[j].data == w.data ? 1 : items);
    add(s);
  }
  for (size_t j = 0; j < p.matrices.size(); ++j) {
    Side s;
    const compose::Matrix &m = p.matrices[j];
    const double of = double(p.rows ? p.rows : p.count) * double(p.count);
    const double kept = m.packed ? double(p.count) * double(p.count + 1) / 2 : of;
    s.take(double(compose::bytes_of(m.number)) * kept * held(p.in, m.s), items,
           next && next->matrices[j].data == m.data ? 1 : items);
    add(s);
    lists += of / double(std::max<int64_t>(p.count, 1));
  }
  const double points = std::max(entries(p.in), entries(p.out)) * double(p.count) * items;
  c.points = lists * points;
  for (const compose::Place *at : {&p.load, &p.store})
    if (at->table.many) {
      double rest = 1;
      for (int d = 0; d < 3; ++d)
        rest *= at->table.begin <= d && d < at->table.end ? 1.0 : double(p.in[size_t(d)]);
      c.gathered += double(at->table.all) * rest * double(p.count) * items;
    }
  c.work = transforms(p) * double(p.count) * items;
  c.flight = c.moved;
  // Those that add to one image wait for each other in a block: a launch has the blocks of one.
  const bool waits = next && next->store.adds && next->store.image == p.store.image &&
                     (p.store.array < 0 || inside);
  if (c.work > 0 && room.tile) {
    const bool side = p.kind == Pass::SIDE, turn = p.kind == Pass::TURN;
    const int axis = side ? 2 : turn ? 0 : p.axis;
    const int64_t length = side || turn ? std::max(p.in[size_t(axis)], p.out[size_t(axis)]) : p.length;
    // A volume's three trips have as many lines as the cut of the second axis (cube.cuh).
    const double lines = p.kind == Pass::INNER && p.count > 1 && axis != 2 ? double(p.count * int64_t(planes::BESIDE))
                         : side ? double(p.cut[0]) : turn ? double(p.cut[1] * int64_t(planes::CUT_COLUMNS))
                                                        : double(room.tile(length, axis));
    if (lines > 0)
      c.fill = filled(double(times) * points / (waits ? items : 1) / double(std::max(p.in[size_t(axis)], p.out[size_t(axis)])) / lines,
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
  if (!t.many || p.store.adds || p.store.fills)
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
  const bool one = next && next->store.image == p.store.image && (p.store.array < 0 || inside);
  c.moved = c.flight = 8 * entries(box) * (one ? 1.0 : double(many));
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
      const bool passes = n > 1 && how != compose::Crossed::ACROSS;
      const compose::Pass *next = passes        ? &part.passes[k + 1]
                                  : g.items > 1 ? &plan.parts[size_t(g.first) + 1].passes[k]
                                                : nullptr;
      const int64_t many = passes ? n : g.items;
      const bool apart = n > 1 && how == compose::Crossed::APART;
      const int64_t times = n < 2 ? g.times : apart ? 1 : how == compose::Crossed::PART ? g.items : n;
      const auto add = [&](counts::Pass c) {
        for (double *const what : {&c.moved, &c.again, &c.points, &c.gathered, &c.work, &c.flight})
          *what *= double(times);
        for (int64_t i = 0; i < (apart ? g.items : 1); ++i)
          all.push_back(c);
      };
      if (const counts::Pass first = zeros(part.passes[k], next, many, passes); first.moved > 0)
        add(first);
      add(launch(part.passes[k], next, many, room, times, passes));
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
      return std::min(int(double(counts::SHARED) / (double(bytes) + room.reserved)), int(planes::TOGETHER));
    }) : planes::Laid{};
    if (!a)
      return {};
    counts::Pass c;
    c.meanwhile = true;
    // What the coils of an image read and write is with the first one's launch.
    const auto of = [&](int64_t item, int64_t coil) -> const compose::Part & {
      return plan.parts[size_t(some.first + item * some.item + coil * some.coil)];
    };
    const double items = double(some.items), coils = double(some.coils);
    std::vector<const void *> seen;
    for (size_t k = 0; k < 3; ++k) {
      const compose::Pass &p = of(0, 0).passes[k];
      const compose::Pass *item = some.items > 1 ? &of(1, 0).passes[k] : nullptr;
      const compose::Pass *coil = some.coils > 1 ? &of(0, 1).passes[k] : nullptr;
      const auto lists = [&](const std::vector<compose::Weight> compose::Place::*at, bool load, const Triple &n) {
        const auto &w = (load ? p.load : p.store).*at;
        for (size_t j = 0; j < w.size(); ++j) {
          if (std::find(seen.begin(), seen.end(), w[j].data) != seen.end())
            continue;
          seen.push_back(w[j].data);
          // Read and written once more where they are turned.
          const Triple &s = w[j].s;
          const double times = turned && s[2] == 1 && (s[0] || s[1]) ? 3 : 1;
          const auto apart = [&](const compose::Pass *next) {
            return next && ((load ? next->load : next->store).*at)[j].data != w[j].data;
          };
          c.moved += times * double(compose::bytes_of(w[j].number)) * held(n, w[j].s) *
                     (apart(item) ? items : 1) * (apart(coil) ? coils : 1);
        }
      };
      lists(&compose::Place::weights, true, p.in);
      lists(&compose::Place::weights, false, p.out);
      for (size_t j = 0; j < p.middle.size(); ++j)
        c.moved += double(compose::bytes_of(p.middle[j].number)) * held(p.in, p.middle[j].s) *
                   (item && item->middle[j].data != p.middle[j].data ? items : 1) *
                   (coil && coil->middle[j].data != p.middle[j].data ? coils : 1);
    }
    c.moved += (turned ? 3 : 1) * 8 * items * (entries(of(0, 0).passes[0].in) + entries(of(0, 0).passes[2].out));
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
