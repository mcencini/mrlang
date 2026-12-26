// An image cut into blocks, for steps that work on one block at a time: where the
// blocks lie, which of them give the result for an entry, and in which order they run
// so that the result can replace the image.
//
// What is done to a block is another file's: low_rank.h shrinks its singular values,
// block_transform.h the coefficients of a transform of it.  Both take the same table
// of axes, shifts, sides and windows, on the CPU and on a card.
//
// From BART, src/lowrank/lrthresh.c: blocks that go on at the image's beginning
// (md_circ_ext), the random shift of their grid, and overlapping blocks.  The shift
// goes through the indices, as in T2 Shuffling (arXiv 1809.04195).

#pragma once

#include "common/complex.h"
#include "common/team.h"

#include <algorithm>
#include <cstdint>

namespace mrlang_blocks {

using namespace mrlang;

constexpr int MAX_AXES = 8; // of each group

// A group of axes, last one fastest: sizes and strides (in elements).
struct Axes {
  int count;
  int64_t size[MAX_AXES], stride[MAX_AXES];
};

struct Problem {
  cx *data;
  cx *along;  // for the derivative: an array like the data, which it replaces
  cx *sum;    // null: the result replaces the data; else it is added here,
  float part; // times this
  int64_t blocks, voxels, joint;
  int side[MAX_AXES];   // entries of a block along each blocked axis
  int window[MAX_AXES]; // those in its middle that the result is taken for:
                        // the steps of the grid; 0: a mean over every grid
  bool whole;           // the windows are the blocks
  int k;                // min(joint, voxels)
  bool by_joint;        // k runs over the joint axes, l over the voxels
  float t;
  Axes rest;               // independent axes
  Axes joints;             // rows of the matrices
  Axes image;              // the blocked axes
  int64_t shift[MAX_AXES]; // the grid of blocks starts here, cyclically
  // An axis that the grid's steps do not divide goes on from its beginning, up to
  // `full`.  Entries there are read, but the block they belong to gives their result.
  int64_t full[MAX_AXES];
  bool extended;                            // whether some axis is
  int64_t first[MAX_AXES], count[MAX_AXES]; // the blocks along each axis
};

// Where entry i of a group is.  Inside a block, count in 32 bits: a card
// divides 64-bit numbers several times slower.
template <class I> MRLANG_HD int64_t place(const Axes &a, I i) {
  int64_t at = 0;
  for (int d = a.count - 1; d >= 0; --d) {
    const I n = static_cast<I>(a.size[d]);
    at += (i % n) * a.stride[d];
    i /= n;
  }
  return at;
}

/// Calls f(d) for the blocked axes, the last one first, until it returns false.  They are
/// written out, so that each is asked for by a number known when compiled.  Otherwise the
/// corner of a block lies on the stack of a card's thread, which is the card's memory, and
/// is read there for every voxel.  More than four are rare, and one question passes
/// over them.
template <class F> MRLANG_HD bool each_blocked(const Problem &p, F f) {
  constexpr int FEW = 4;
  if (p.image.count > FEW)
    MRLANG_EACH for (int d = MAX_AXES - 1; d >= FEW; --d)
      if (d < p.image.count && !f(d))
        return false;
  MRLANG_EACH for (int d = FEW - 1; d >= 0; --d)
    if (d < p.image.count && !f(d))
      return false;
  return true;
}

// Where a block begins.  `around`: it runs over an edge of the image, to continue at
// the opposite one; the corner along every blocked axis is only asked for then.  A corner
// beyond the edge is no address by itself.
struct Corner {
  int64_t at, start[MAX_AXES];
  bool around;
};

MRLANG_HD Corner corner(const Problem &p, int64_t b) {
  Corner c{};
  each_blocked(p, [&](int d) {
    const int64_t n = p.count[d];
    int64_t start = (p.first[d] + b % n) * p.window[d] + p.shift[d] - (p.side[d] - p.window[d]) / 2;
    while (start >= p.full[d])
      start -= p.full[d];
    if (start < 0)
      start += p.full[d];
    c.around |= start + p.side[d] > p.image.size[d];
    c.at += start * p.image.stride[d];
    c.start[d] = start;
    b /= n;
    return true;
  });
  c.at += place(p.rest, b);
  return c;
}

// Where entry i of a block lies along axis d; `beyond`: past the image's end, where the
// image starts again.
MRLANG_HD int64_t along_axis(const Problem &p, int d, int64_t start, int64_t i, bool &beyond) {
  int64_t at = start + i;
  if (at >= p.full[d])
    at -= p.full[d];
  if (at >= p.image.size[d]) {
    at -= p.image.size[d];
    beyond = true;
  }
  return at;
}

// Voxel v of a block, from its corner.
MRLANG_HD int64_t voxel(const Problem &p, const Corner &c, int v) {
  int64_t at = 0;
  each_blocked(p, [&](int d) {
    int64_t i = v % p.side[d];
    bool beyond;
    if (c.around)
      i = along_axis(p, d, c.start[d], i, beyond) - c.start[d];
    at += i * p.image.stride[d];
    v /= p.side[d];
    return true;
  });
  return at;
}

// Whether the result for voxel v of a block is taken.
MRLANG_HD bool inside(const Problem &p, const Corner &c, int v) {
  const bool over = p.extended && c.around;
  if (!over && p.whole)
    return true;
  return each_blocked(p, [&](int d) {
    const int at = v % p.side[d], i = at - (p.side[d] - p.window[d]) / 2;
    if (i < 0 || i >= p.window[d])
      return false;
    bool beyond = false;
    if (over)
      along_axis(p, d, c.start[d], at, beyond);
    if (beyond)
      return false;
    v /= p.side[d];
    return true;
  });
}

// Entry i along the shorter and entry v along the longer side of a block.
MRLANG_HD int64_t near(const Problem &p, const Corner &c, int i) {
  return p.by_joint ? place(p.joints, i) : voxel(p, c, i);
}
MRLANG_HD int64_t far(const Problem &p, const Corner &c, int v) {
  return p.by_joint ? voxel(p, c, v) : place(p.joints, v);
}

// Where the result for the entry `at` goes.
MRLANG_HD void deliver(const Problem &p, cx *at, cx value) {
  if (p.sum) {
    cx &to = p.sum[at - p.data];
    to = to + p.part * value;
  } else if (p.along)
    p.along[at - p.data] = value;
  else
    *at = value;
}

// The C interface shared by both devices.  `axes` holds, for every axis of
// the image, its group (0 independent, 1 joint, 2 blocked), size, stride in
// elements, shift, and the sides of a block and of its window, as rows of six.
// Returns null when it is not a problem this code takes.
constexpr int COLUMNS_OF_TABLE = 6;

inline const char *cut(Problem &p, void *data, int rank, const int64_t *axes, float t) {
  p = Problem{};
  p.data = static_cast<cx *>(data);
  p.t = t;
  p.blocks = p.voxels = p.joint = 1;
  p.whole = true;
  for (int a = 0; a < rank; ++a, axes += COLUMNS_OF_TABLE) {
    Axes &g = axes[0] == 0 ? p.rest : axes[0] == 1 ? p.joints : p.image;
    if (g.count == MAX_AXES)
      return "too many axes";
    int d = g.count++;
    g.size[d] = axes[1];
    g.stride[d] = axes[2];
    if (axes[0] == 0)
      p.blocks *= axes[1];
    else if (axes[0] == 1)
      p.joint *= axes[1];
    else {
      const int64_t side = axes[4], step = axes[5] ? axes[5] : side;
      if (side < 1 || step > side || side > axes[1])
        return "a block is larger than the image";
      const int64_t count = (axes[1] + step - 1) / step, full = count * step;
      // `in_order` below needs that of two blocks beyond the end, neither reads what
      // the other gives and the other way round.  Only two blocks an axis can.
      if (axes[5] == side && 2 * (full - axes[1]) > full - side + 1)
        return "a block meets itself around the image";
      p.full[d] = full;
      p.count[d] = count;
      p.extended |= full > axes[1];
      p.side[d] = static_cast<int>(side);
      p.window[d] = static_cast<int>(axes[5]);
      p.whole &= step == side;
      p.blocks *= count;
      p.voxels *= side;
      const int64_t around = axes[5] ? full : axes[1];
      p.shift[d] = ((axes[3] % around) + around) % around;
    }
  }
  p.by_joint = p.joint <= p.voxels;
  p.k = static_cast<int>(std::min<int64_t>(p.by_joint ? p.joint : p.voxels, INT32_MAX));
  return nullptr;
}

/// Entries of the array.
inline int64_t entries(const Problem &p) {
  int64_t n = 1;
  for (const Axes *g : {&p.rest, &p.joints, &p.image})
    for (int d = 0; d < g->count; ++d)
      n *= g->size[d];
  return n;
}

/// Calls run(p) for all blocks at once, or where some read entries of others, for some
/// after others: a block that goes on at the beginning of an axis reads there what
/// others give, so it comes before them, and the result can replace the data.  Along
/// each axis there are up to two such blocks, of which the second starts the image again
/// and so comes after the first.  The derivative adds to what others give, and goes the
/// other way round.
template <class F> void in_order(const Problem &p, F run) {
  if (!p.extended || p.sum)
    return run(p);
  struct Stretch {
    int64_t first, count;
  } parts[MAX_AXES][3];
  int counts[MAX_AXES], total = 1, last = 0;
  for (int d = 0; d < p.image.count; ++d) {
    const int64_t n = p.image.size[d], full = p.full[d], side = p.side[d], all = p.count[d];
    int c = 0;
    int64_t at = 0;
    if (full > n) {
      const int64_t before = (n - p.shift[d] + full) % full;
      at = before / side; // the block that holds entry n, the first beyond the end
      parts[d][c++] = {at++, 1};
      if (n - before % side + side < full)
        parts[d][c++] = {at++, 1};
    }
    if (all > c) {
      parts[d][c] = {at, all - c};
      ++c;
    }
    counts[d] = c;
    total *= c;
    last += c - 1;
  }
  for (int turn = 0; turn <= last; ++turn)
    for (int i = 0; i < total; ++i) {
      Problem q = p;
      int left = i, sum = 0;
      for (int d = 0; d < p.image.count; ++d) {
        const int c = left % counts[d];
        left /= counts[d];
        sum += c;
        q.first[d] = parts[d][c].first;
        q.count[d] = parts[d][c].count;
        q.blocks = q.blocks / p.count[d] * q.count[d];
      }
      if (sum == (p.along ? last - turn : turn))
        run(q);
    }
}

/// A mean over every grid?
inline bool everywhere(const Problem &p) { return p.image.count && !p.window[0]; }

// Overlapping blocks, one grid after another (low_rank_everywhere.h has the way
// for few joint entries): the mean over every place the grid of blocks can
// have.  An axis that a block spans has one place.  Calls run(p) for each, one
// after the other.
//
// From BART (`overlapping_blocks` in src/lowrank/lrthresh.c), except that
// blocks here continue at the opposite edge.  BART's do not, and it divides by
// the size of a block all the same, so that the image fades towards its edges:
// a corner is in one block only.
template <class F> void every_grid(Problem p, cx *sum, F run) {
  p.sum = sum;
  int64_t places[MAX_AXES], grids = 1;
  for (int d = 0; d < p.image.count; ++d) {
    p.window[d] = p.side[d];
    grids *= places[d] = p.side[d] < p.image.size[d] ? p.side[d] : 1;
  }
  p.part = 1.f / static_cast<float>(grids);
  for (int64_t s = 0; s < grids; ++s) {
    int64_t rest = s;
    for (int d = p.image.count - 1; d >= 0; --d) {
      p.shift[d] = rest % places[d];
      rest /= places[d];
    }
    run(p);
  }
}

} // namespace mrlang_blocks
