// A linear solve taken apart into places that have nothing to do with one another.
//
// Where the encoding leaves an axis of the image alone, as a pattern alike along the
// readout does, every place along it is a system of its own.  So all the steps of
// conjugate gradients run on a few places before the next ones are looked at: the
// direction, its product and the operator's working memory are those of a few
// places, and stay in the processor's cache.  The scalars belong to the places at
// hand; after as many steps no part is further from its solution than one solve for
// all would leave it, as the best polynomial for a part is no worse than one for all.
//
// The solver around it, whose priors may look along that axis, sees a solve like any
// other: x and the residual are whole again at its end.  Where no prior looks across
// the places, whole solvers run so (`each` in solvers.h).

#ifndef MRLANG_PARTS_H
#define MRLANG_PARTS_H

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mrlang_solvers {

struct System;
inline void **buffers_of(const System &);

/// Mirrors _native.Parts.
struct Parts {
  const System *system; // of a few places, with buffers and scratch of its own
  int64_t count, size;  // places of the image, and at a time
  int64_t shape[4];     // of an image of so many places; ones first
  int64_t stride[4];    // of its axes in the whole image
  int64_t near[4];      // of its axes in an array of so few places
  // The coil maps: complex, or `fill` brings those of the places from `first` on.
  const void *maps;
  void *room;
  int64_t maps_shape[4], maps_stride[4]; // (coils, places, y, x)
  int (*fill)(void *context, int64_t first);
  void *context;
};

/// The places from `at` on, brought into arrays of so few and back.  The last part
/// begins earlier, so that one operator serves them all.  What was solved before is
/// zero there, and stays so.
template <class V> struct Cut {
  V &v;
  const Parts &f;
  int64_t at, first, done, each;
  int64_t fresh[4];

  Cut(V &v, const Parts &f, int64_t at)
      : v(v), f(f), at(at), first(std::min(at, f.count - f.size)), done(at - first),
        each(f.shape[1] * f.shape[2] * f.shape[3]),
        fresh{f.size - done, f.shape[1], f.shape[2], f.shape[3]} {}

  int64_t few() const { return f.size * each; }

  /// The operator becomes that of these places.  Non-zero: it failed.
  int open() {
    if (f.fill)
      return f.fill(f.context, first);
    const int64_t *const m = f.maps_shape;
    const int64_t close[4] = {m[1] * m[2] * m[3], m[2] * m[3], m[3], 1};
    if (f.maps)
      v.carry(static_cast<const cx *>(f.maps) + first * f.maps_stride[1], f.maps_stride, f.room,
              close, m);
    return 0;
  }
  void bring(const cx *whole, cx *own) {
    if (done)
      v.zero(own, few());
    v.carry(whole + at * f.stride[0], f.stride, own + done * f.near[0], f.near, fresh);
  }
  void back(const cx *own, cx *whole) {
    v.carry(own + done * f.near[0], f.near, whole + at * f.stride[0], f.stride, fresh);
  }
  /// `tol` for a part whose right-hand side is `b`, so that the parts together meet
  /// it, where that of the whole has the square `all`.
  double limit(double tol, double all, const cx *b) {
    if (!(tol > 0))
      return tol;
    // A sum over the whole image may have filled more parts of a scalar.
    v.clear(0, SLOTS);
    double mine = 0;
    v.norm(const_cast<cx *>(b), SIZE, few());
    v.read(SIZE, 1, &mine);
    // The widened final tile has already-solved entries zero-filled at its
    // front. Only the fresh suffix is written back, so grant exactly its
    // share of the squared tolerance. The shares of all tiles sum to one.
    return mine > 0 ? tol * std::sqrt(all * double(fresh[0]) / double(f.count) / mine) : tol;
  }
};

/// As `cg` in solvers.h, whose x and r are `x` and `r`: whole, on the card or in
/// page-locked host memory.  r is the residual at the end.
template <class V, class Solve>
int64_t solve_apart(V &v, const Parts &f, cx *x, cx *r, int64_t n, bool started, bool ready,
                    double tol, Solve solve) {
  void **own = buffers_of(*f.system);
  cx *const xs = static_cast<cx *>(own[0]), *const rs = static_cast<cx *>(own[1]);
  v.flush();
  double all = 0;
  if (tol > 0) { // |b|^2, which a residual at x does not tell
    if (!ready)
      v.norm(r, SIZE, n);
    v.read(SIZE, 1, &all);
  }
  int64_t most = 0;
  for (int64_t at = 0; at < f.count; at += f.size) {
    Cut<V> cut(v, f, at);
    if (cut.open())
      return -1;
    if (started)
      cut.bring(x, xs);
    else
      v.zero(xs, cut.few());
    cut.bring(r, rs);
    v.clear(0, SLOTS);
    // It leaves |r|^2 in SIZE, which `cg` reads where the residual is READY.
    const double limit = cut.limit(tol, all, rs);
    const int64_t did = solve(*f.system, cut.few(), limit);
    if (did < 0 || v.failed)
      return -1;
    most = std::max(most, did);
    v.flush();
    cut.back(xs, x);
    cut.back(rs, r);
  }
  v.clear(0, SLOTS);
  return most;
}

/// Mirrors _native.Each: a whole solver for a few places of an image after others,
/// or for one frame, each perhaps with an operator of its own.
enum EachKind : int32_t {
  EACH_LIST = 1, // a list that is a solver (layers.h)
  EACH_PARTS = 2,
  EACH_LARGEST = 3, // the largest eigenvalue of all parts, by `lanczos`
  EACH_PRODUCT = 4, // a Program from buffer 0 to buffer 1, once
};

struct Each {
  Parts parts;  // its system is not read
  void *run;    // Layer, System, Program or an Each for places of these places
  int32_t kind;
  int32_t started; // x is not zero
  // `images` right-hand sides of n entries one after another, and where they go.
  // EACH_LARGEST: b is the start of every part, of its size.
  void *b; // read alone
  void *x;
  int64_t images, n;
  double tol;           // EACH_LARGEST: what was found
  int64_t iters;        // of EACH_LARGEST, as is
  double most;          // what none is above, or zero
};

} // namespace mrlang_solvers

#endif
