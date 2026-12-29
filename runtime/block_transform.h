// Soft thresholding of a transform of image blocks, in place: the proximal operator of
//
//   sum over blocks b of || T x_b ||_{1,2}
//
// with T an orthonormal real matrix along each axis of a block, and coefficients of the
// joint axes (coils, echoes) shrunk together by their 2-norm.  It is the second term of
// CLEAR (Trzasko and Manduca, ISMRM 2012, abstract 517, equations 3 and 4), which takes
// the discrete cosine transform.
//
// The blocks are those of the locally-low-rank prior (blocks.h).  An axis that a block
// spans, echoes say, is transformed as a whole and its blocks are never moved along it.
//
// A block's joint entries are held together where that is little memory.  Else one is
// held at a time, with a number a coefficient for the norms, and each is read and
// transformed twice.
//
// The same source runs on both kinds of device: T and Team as in low_rank.h.  The device
// D gives
//   T, C                        what a number is; room for the coefficients
//   norm, cross                 room for `voxels` numbers each, unless there is one joint entry
//   take(team, field, j, to)    joint entry j of the block; field 1: of what a derivative
//                               is along, zero where the block does not give the result
//   turn(team, A, axis, back)   the matrix of an axis, or its transpose, on every line
//   give(team, j, from)         the result for joint entry j

#pragma once

#include "blocks.h"
#include "common/lanes.h"
#include "common/team.h"

#include <cstring>

namespace mrlang_block_transform {

using namespace mrlang;
using namespace mrlang_blocks;

constexpr int MAX_SIDE = 32;

/// max(1 - t / size, 0) and, for a derivative, t / size^3 times `cross`, from the square of
/// the size.  Returns the derivative for t: - cross / size.
template <class T> MRLANG_HD T weights(T square, T cross, float t, T &keep, T &bend) {
  const T size = root(square), zero = all<T>(0), one = all<T>(1);
  const auto on = size > t;
  const T by = one / select(on, size, one);
  keep = select(on, one - t * by, zero);
  bend = select(on, (t * by) * (by * cross) * by, zero);
  return select(on, zero - cross * by, zero);
}

/// One block, or one a lane.  `held`: joint entries that D has room for, all or one.
/// `slope(x)` gets the parts of Re <along, the derivative for t>.
template <class Team, class D, class Slope>
MRLANG_TEAM void shrink(const Team &team, const Problem &p, D &d, int held, const Slope &slope) {
  using T = typename D::T;
  using C = Complex<T>;
  const int n = int(p.voxels), joint = int(p.joint), fields = p.along ? 2 : 1;
  const bool again = held < joint;
  const T zero = all<T>(0);
  const auto at = [&](int field, int j) { return d.C + ((again ? 0 : j) * fields + field) * n; };
  const auto forward = [&](int j) {
    for (int f = 0; f < fields; ++f) {
      d.take(team, f, j, at(f, j));
      for (int a = 0; a < p.image.count; ++a)
        d.turn(team, at(f, j), a, false);
    }
  };
  const auto backward = [&](int j) {
    C *const out = at(fields - 1, j);
    for (int a = 0; a < p.image.count; ++a)
      d.turn(team, out, a, true);
    d.give(team, j, out);
  };
  // x: the coefficient, and g that of `along`, which the result replaces.
  const auto apply = [&](C *x, C *g, T keep, T bend) {
    *g = p.along ? keep * *g + bend * *x : keep * *x;
  };
  if (joint == 1) {
    forward(0);
    C *const x = at(0, 0), *const g = at(fields - 1, 0);
    team.each(n, [&](int v) {
      T keep, bend;
      const T cross = p.along ? dot<T>(x[v], g[v]) : zero;
      slope(weights(square<T>(x[v]), cross, p.t, keep, bend));
      apply(x + v, g + v, keep, bend);
    });
    team.sync();
    return backward(0);
  }
  for (int j = 0; j < joint; ++j) {
    forward(j);
    const C *const x = at(0, j), *const g = at(fields - 1, j);
    team.each(n, [&](int v) {
      d.norm[v] = (j ? d.norm[v] : zero) + square<T>(x[v]);
      if (p.along)
        d.cross[v] = (j ? d.cross[v] : zero) + dot<T>(x[v], g[v]);
    });
    team.sync();
  }
  team.each(n, [&](int v) {
    T keep, bend;
    slope(weights(d.norm[v], p.along ? d.cross[v] : zero, p.t, keep, bend));
    d.norm[v] = keep;
    if (p.along)
      d.cross[v] = bend;
  });
  team.sync();
  for (int j = 0; j < joint; ++j) {
    if (again)
      forward(j);
    C *const x = at(0, j), *const g = at(fields - 1, j);
    team.each(n, [&](int v) { apply(x + v, g + v, d.norm[v], p.along ? d.cross[v] : zero); });
    team.sync();
    backward(j);
  }
}

// The C interface shared by both devices: the table of blocks.h, and behind its rows, for
// every blocked axis in their order, side x side numbers of single precision: the
// matrix, a row for each coefficient.
inline const char *describe(Problem &p, void *data, int rank, const int64_t *axes, float t,
                            const float *matrices[MAX_AXES]) {
  if (const char *why = cut(p, data, rank, axes, t))
    return why;
  if (!p.whole && !everywhere(p))
    return "blocks with a window are not transformed";
  if (everywhere(p) && p.extended)
    return "one grid after another needs an image that the blocks divide";
  p.by_joint = true, p.k = int(p.joint); // however few voxels a block has
  const float *next = reinterpret_cast<const float *>(axes + rank * COLUMNS_OF_TABLE);
  for (int d = 0; d < p.image.count; ++d) {
    if (p.side[d] > MAX_SIDE)
      return "a side of the blocks is too long";
    matrices[d] = next;
    next += p.side[d] * p.side[d];
  }
  return p.voxels > INT32_MAX / 64 || p.joint > INT32_MAX / 64 ? "the blocks are too large"
                                                             : nullptr;
}

} // namespace mrlang_block_transform
