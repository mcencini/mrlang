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
// Turns along the axes, a threshold and the turns back: a list of steps on a group
// ({cpu,cuda}/patches.h, docs/design/steps-on-patches.md).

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
