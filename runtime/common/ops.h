// The operations of a step as the loops of runtime/layers.h run them, on arrays
// by number.  runtime/common/list.h fills them in.  Nothing here depends on the
// precision, on a card, or on Python.

#ifndef MRLANG_COMMON_OPS_H
#define MRLANG_COMMON_OPS_H

#include <cstdint>
#include <cstring>

#include "complex.h"

namespace mrlang_solvers {

struct Program; // solvers.h, as are:
struct Prox;
struct System;

constexpr int MAX_DIFFERENCES = 4;

/// The axes of the differences, the one with the largest stride first, in an
/// array without gaps.
struct Grid {
  int64_t rank;
  int64_t size[MAX_DIFFERENCES], stride[MAX_DIFFERENCES];
  double times[MAX_DIFFERENCES]; // of G^H G: the sum of its transforms' scales squared
  double scale[MAX_DIFFERENCES]; // of the differences along each axis (BART's --tvscales)
  int64_t pairs; // whether an entry is two real numbers, one behind the other along the last axis

  bool operator==(const Grid &o) const {
    bool same = rank == o.rank && pairs == o.pairs;
    for (int64_t k = 0; same && k < rank; ++k)
      same = size[k] == o.size[k] && stride[k] == o.stride[k] && scale[k] == o.scale[k];
    return same;
  }
};

/// Entries that share a magnitude: every kept index has joint[0] x joint[1]
/// of them.  Strides are in complex entries.
struct Layout {
  int64_t kept[2], kept_stride[2], joint[2], joint_stride[2];
  int64_t pairs; // whether an entry is two real numbers, each shrunk with its own magnitude
  // The threshold may differ from place to place: it is `where` times as large, factors from
  // 0 to 1 for the last axes of the array, `wheres` entries, and the same for those before.
  const void *where; // or null
  int64_t wheres;
  int64_t narrow; // whether they are bfloat16

  /// The factor for entry `at`; with pairs the one of its number `part`.
  MRLANG_HD float factor(int64_t at, int part = 0) const {
    if (!where)
      return 1;
    const int64_t own = at < wheres ? at : at % wheres, i = pairs ? 2 * own + part : own;
    if (!narrow)
      return static_cast<const float *>(where)[i];
    const uint32_t bits = uint32_t(static_cast<const uint16_t *>(where)[i]) << 16;
    float wide;
    memcpy(&wide, &bits, 4);
    return wide;
  }
};

constexpr int TERMS = 4;
/// The residual of a linear solve goes from turn to turn, and rounding adds up in it: so
/// often one is formed.
constexpr int64_t REFRESH = 10;

enum OpKind : int32_t {
  RUN = 0,     // out = A in
  SUM = 1,     // out = sum_i c_i in_i, and with `dual` that = sum_i d_i in_i
  SHRINK = 2,  // w = sum_i c_i in_i;  out = w shrunk by t;  dual = w - out
  CLAMP = 3,   // out = the parts of in that are above zero
  TANGENT = 4, // out = the derivative of a shrinkage by t applied to out, or with `part`
               // out less that
  MASK = 5,    // out = out where a clamped array is above zero
  DOT = 6,     // Re <in_0, in_1>
  SOLVE = 7,   // (N + rho K + lam) x = r, in the buffers of `cg`
  // Of total generalized variation, see common/differences.h.  size: an image
  LIFT = 8,   // out = c_0 (G in_0, 0) + c_1 (in_1, E in_1) + the other terms
  DROP = 9,   // out = G^H in, or with `part` the field in + E^H in
  SWEEP = 10, // out = a sweep from zero for out, from the last with `part`
  NORM = 11,  // |sum_i c_i in_i|, for the tolerance of the solve that follows
  // A shrinkage z of w that no array holds.  size: an image, of `terms` directions
  FACTORS = 12, // out = what is taken off each entry of w = in_0, as a factor
  SETTLE = 13,  // out, a field, takes the sweep for LIFT(-in_0, -out, c_0 z + c_1 w)
  DIVERGE = 14, // out = G^H (c_0 z + c_1 w - the field in_0, if any);  or with `part`, G^H's field
  CURVE = 15,   // out = c_0 G^H G in_0
  STEP = 16,    // out = the proximal step `prox` with the length t, applied to out
  BACK = 17,    // out = the transpose of its derivative at in_0, applied to out
  LEAP = 18,    // two results of x, u, g, b = in and w = x - c_2 (g - b):
                // out = t w + u + c_0 x;  dual = c_3 w + c_1 out
  SQUARE = 19,  // |sum_i c_i in_i|^2
};

/// `Op::when`: in every turn, or in those whose number is a multiple of it, but for a
/// first one from zero.
enum When : int32_t {
  ALWAYS = 0,
  AHEAD = -1, // before the first turn, where that does not start from zero
  LATER = -2, // not in the last turn
  ONCE = -3,  // in the first turn
  AFTER = -4, // in every turn but a first one from zero
  ANEW = -5,  // in every `REFRESH`-th turn but the first, whose solve forms its residual
  KNOWN = -6, // in the others: it goes on from that of the last solve
  MOVED = -7, // in those with another rho than the last
};

struct Op {
  int32_t kind, terms; // SOLVE: how it starts, as for `cg`.  LIFT: past two
  // TANGENT and MASK: in[0] is what the step returned.  SOLVE from READY: the
  // right-hand side is the residual less in[0] plus in[1], or NORM has seen it: -1.
  int32_t in[TERMS];
  int32_t out, dual; // dual: or -1
  double c[TERMS], d[TERMS]; // d: of a SUM with two results
  double t;
  double lift;            // TANGENT: see `tangent`
  int64_t size;           // complex entries
  const Program *program; // RUN
  const Layout *layout;   // SHRINK, TANGENT
  System *system;         // SOLVE, with rho = c[0] and lam = c[1]
  double *result;         // DOT, and TANGENT and BACK for the derivative in t, or null
  const Grid *grid;       // LIFT, DROP, SWEEP
  // SHRINK in two parts, or null: from entry `split` on by ratio t.  TANGENT: of
  // the entries from `split` on.
  const Layout *second;
  int64_t split;
  double ratio;
  // Or null.  SHRINK is the derivative of a shrinkage at this array, applied to the sum;
  // of the second part, at the other.  FACTORS and who reads them alike.
  const void *point, *beyond;
  // RUN: how far behind it the operation is, a sum or LEAP, that alone needs the
  // result, or 0.  Between them there are only SQUAREs.
  int32_t part;
  // LIFT, SETTLE, DIVERGE: the array of FACTORS, and those of the directions are
  // `split` numbers apart.  LIFT then has z and w for its other terms.
  int32_t factors;
  int32_t half;         // w, and what LIFT makes of it, are in halves
  int64_t stored;       // TANGENT: in[0] is `Stored`, of so many entries, or 0
  // `point` is `Halved`, of this unit, and what the shrinkage returned; or 0.  `beyond`.
  double unit, further;
  int32_t rank;         // SHRINK: of the array, or 0 where it is not known, and
  const int64_t *shape; // its axes, by which a backend may cut it
  Prox *prox;           // STEP and BACK, which have the array `dual` to work in, or -1
                        // STEP by a function of the caller's: in[0], or -1, is near its result
  int32_t when;         // see `When`
  // STEP and BACK: `dual` lies over the memory of so many places from `over` on.
  int32_t over, lies;
  int32_t last; // LIFT and SUM: bit k says that nobody reads in[k] after it
};

/// An array that begins as zero.
struct Cleared {
  int32_t buffer;
  int64_t size;
};

/// An array of a turn, and the same one of the turn before.
struct Moved {
  int32_t now, before;
  int64_t size;
};

/// Anderson acceleration: what it keeps of the last `room` turns, in memory of the
/// caller's.  On a card that may be page-locked host memory: a pass reads it there.
struct Mixing {
  static constexpr int MOST = 32;
  int32_t room, count; // turns, and arrays of each
  const int64_t *size;
  void **images, **residuals; // of turn t and array a: [t % room * count + a]
  int64_t turn;               // so many were mixed
  double far, whole;          // |what moved|^2 and |the array|^2, of the last one
  double gram[MOST * MOST];   // of the residuals
};

/// A proximal step that is not C++: that of operation `op` in turn `turn`, of length t,
/// applied to buffer z.  `near`: a buffer that the result is close to, or -1.  The other
/// buffers may have moved when it returns.  Non-zero: it failed.
using Called = int (*)(int64_t turn, int64_t op, int32_t near, int32_t z, double t);

struct Layer {
  Op *ops;
  void **buffers;
  int64_t count;
  double tol; // of the linear solves, as are:
  double drop;
  int64_t iters, check;
  // The list again and again, `turns` times: `next` puts what a turn returns where
  // the following one reads it, and sets that one's coefficients.  It ends when the
  // arrays `moved` do so by less than `still` of their norm, or when `next` says so.
  int64_t turns; // 0 is once, without `next`
  bool (*next)(void *context, int64_t turn);
  void *context;
  double still;
  const Moved *moved;
  int64_t moved_count;
  int64_t done; // on return, the turns
  double unit;  // of the arrays in halves, or 0 as long as they are zero
  // Or null: then it is the arrays `moved` of the last turns that are mixed.
  Mixing *mixing;
  Called called; // or null: every step is C++
  // Of a solver, or null: before it runs, `begin` says so, with the tolerance `still`,
  // for `count` steps of this length and threshold or, for 0, those it was made with.
  // It has the image in buffer 0, from its start on, unless not `started`: from zero.
  void (*begin)(void *context, int64_t count, double step, double shrink, double tol);
  int32_t started;
  int32_t start; // what its product reads, or -1:
                 // it makes its own zeros
  int32_t given; // b
  // Before the first turn there is one without its solves, for the image as it is: with a
  // relaxation of one that makes the rest of the state from the image.
  int32_t ahead;
  int32_t shifts; // this turn has another rho than the last
  int32_t forms;  // the first turn's solve forms its residual
  int32_t apart;  // the image is in host memory, see `cg`
  // An array of the passes lies over q or p, see `Compiled::below`; 2: which are there for
  // others before the solve
  int32_t shares;
  const Cleared *cleared;                                   // the rest of its state, zero
  int64_t cleared_count;                                    // before the first turn
  int32_t shown;                                            // the image that a turn makes
  int (*watch)(void *caller, int64_t turn, int32_t buffer); // or null
  void *caller;
};

} // namespace mrlang_solvers

#endif
