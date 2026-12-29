// Steps on every block of an image, in place: a list that a table describes, of
//
//   TURN     by a real matrix along one axis of the block, or by its transpose
//   SOFTEN   the size of the numbers lowered by a multiple of t: that of all joint entries
//            (coils, echoes) of a voxel together, or of every one alone
//   LOWER    the same for the singular values of the block, joint entries by voxels
//
// or instead of lowered, any function of size and t that is `Shaped` (low_rank.h),
//
// in any order ({cpu,cuda}/patches.h, docs/design/steps-on-patches.md).  Turns by an
// orthonormal matrix, a threshold and the turns back are the proximal operator of
//
//   sum over blocks b of || T x_b ||_{1,2}
//
// the second term of CLEAR (Trzasko and Manduca, ISMRM 2012, abstract 517, equations 3 and
// 4), which takes the discrete cosine transform.  Other lists are read from what a user
// wrote in PyTorch (src/mrlang/_steps.py).
//
// The blocks are those of the locally-low-rank prior (blocks.h).  An axis that a block
// spans, echoes say, is transformed as a whole and its blocks are never moved along it.

#pragma once

#include "low_rank.h"

#include <cstring>

namespace mrlang_block_steps {

using namespace mrlang;
using namespace mrlang_blocks;
using mrlang_low_rank::MAX_K;

constexpr int MAX_SIDE = 32;
constexpr int MAX_STEPS = 2 * MAX_AXES + 1;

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
/// The same for any function of the size: f, its derivative for the size over the size times
/// `cross`, and that for t times `cross`.
template <class T>
MRLANG_HD T weights(T square, T cross, const mrlang_low_rank::Shaped &f, T &keep, T &bend) {
  const T size = root(square), by = f.over(1.f, size), slope = cross * f.by_t(size);
  keep = f(size);
  bend = all<T>(-f.t) * (slope * by * by);
  return slope;
}

/// A step as the table has it.
struct Row {
  enum { TURN, SOFTEN, LOWER };
  int32_t what;
  int32_t axis;     // TURN: of the blocked axes in their order
  int32_t back;     // TURN: by the transpose
  int32_t matrix;   // TURN: where its numbers begin
  int32_t together; // SOFTEN: all joint entries of a voxel
  int32_t shape;    // SOFTEN, LOWER: where the numbers of a function begin, or -1
  float per;        // SOFTEN, LOWER: the threshold is this times t
};
static_assert(sizeof(Row) == 28);

struct List {
  int count, numbers;
  bool mirrored; // whether its derivative is its own adjoint
  const Row *rows;
  const float *matrices; // side x side numbers each, a row for each coefficient; and functions
  const float *shape(const Row &r) const { return r.shape < 0 ? nullptr : matrices + r.shape; }
  bool shaped() const {
    for (int i = 0; i < count; ++i)
      if (rows[i].what != Row::TURN && rows[i].shape >= 0)
        return true;
    return false;
  }
  bool any(int what) const {
    for (int i = 0; i < count; ++i)
      if (rows[i].what == what)
        return true;
    return false;
  }
};

/// Voxels of a block from one entry to the next along a blocked axis.
inline int stride(const Problem &p, int d) {
  int n = 1;
  for (int e = d + 1; e < p.image.count; ++e)
    n *= p.side[e];
  return n;
}

// The C interface shared by both devices: the table of blocks.h, and behind its rows the
// number of steps, that of the matrices' entries, whether the derivative is its own adjoint,
// the steps, and the matrices in single precision.
inline const char *describe(Problem &p, List &list, void *data, int rank, const int64_t *axes,
                            float t) {
  if (const char *why = cut(p, data, rank, axes, t))
    return why;
  if (!p.whole && !everywhere(p))
    return "blocks with a window take no list of steps";
  if (everywhere(p) && p.extended)
    return "one grid after another needs an image that the blocks divide";
  p.by_joint = true, p.k = int(p.joint); // however few voxels a block has
  const int64_t *const behind = axes + rank * COLUMNS_OF_TABLE;
  list = {int(behind[0]), int(behind[1]), behind[2] != 0,
          reinterpret_cast<const Row *>(behind + 3), nullptr};
  list.matrices = reinterpret_cast<const float *>(list.rows + list.count);
  if (list.count > MAX_STEPS)
    return "too many steps";
  for (int d = 0; d < p.image.count; ++d)
    if (p.side[d] > MAX_SIDE)
      return "a side of the blocks is too long";
  if (list.any(Row::LOWER) && p.joint > MAX_K)
    return "the matrices are too large";
  return p.voxels > INT32_MAX / 64 || p.joint > INT32_MAX / 64 ? "the blocks are too large"
                                                             : nullptr;
}

} // namespace mrlang_block_steps
