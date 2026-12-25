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
// other: x and the residual are whole again at its end.  src/mrlang/_places.py does
// the same to whole solvers, where no prior looks across the places.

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
  // The coil maps: complex, or `fill` brings those of the places from `first` on.
  const void *maps;
  void *room;
  int64_t maps_shape[4], maps_stride[4]; // (coils, places, y, x)
  int (*fill)(void *context, int64_t first);
  void *context;
};

/// As `cg` in solvers.h, whose x and r are `x` and `r`: whole, on the card or in
/// page-locked host memory.  r is the residual at the end.
template <class V, class Solve>
int64_t solve_apart(V &v, const Parts &f, cx *x, cx *r, int64_t n, bool started, bool ready,
                    double tol, Solve solve) {
  void **own = buffers_of(*f.system);
  cx *const xs = static_cast<cx *>(own[0]), *const rs = static_cast<cx *>(own[1]);
  const int64_t *const s = f.shape, *const far = f.stride;
  const int64_t each = s[1] * s[2] * s[3], few = f.size * each;
  const int64_t near[4] = {each, s[2] * s[3], s[3], 1};
  const int64_t *const m = f.maps_shape;
  const int64_t close[4] = {m[1] * m[2] * m[3], m[2] * m[3], m[3], 1};
  v.flush();
  double all = 0;
  if (tol > 0) { // |b|^2, which a residual at x does not tell
    if (!ready)
      v.norm(r, SIZE, n);
    v.read(SIZE, 1, &all);
  }
  const double share = all * double(f.size) / double(f.count);
  int64_t most = 0;
  for (int64_t at = 0; at < f.count; at += f.size) {
    // The last part begins earlier, so that one operator serves them all.  What was
    // solved before is zero there, and stays so.
    const int64_t first = std::min(at, f.count - f.size), done = at - first;
    if (f.fill) {
      if (f.fill(f.context, first))
        return -1;
    } else {
      v.carry(static_cast<const cx *>(f.maps) + first * f.maps_stride[1], f.maps_stride, f.room,
              close, m);
    }
    const int64_t fresh[4] = {f.size - done, s[1], s[2], s[3]};
    cx *const xf = xs + done * each, *const rf = rs + done * each;
    cx *const xw = x + at * far[0], *const rw = r + at * far[0];
    if (done || !started)
      v.zero(xs, started ? done * each : few);
    if (done)
      v.zero(rs, done * each);
    v.carry(rw, far, rf, near, fresh);
    if (started)
      v.carry(xw, far, xf, near, fresh);
    // A sum over the whole image may have filled more parts of a scalar.
    v.clear(0, SLOTS);
    double limit = tol;
    if (tol > 0) {
      double mine = 0;
      v.norm(rs, SIZE, few);
      v.read(SIZE, 1, &mine);
      limit = mine > 0 ? tol * std::sqrt(share / mine) : tol;
    }
    const int64_t did = solve(*f.system, few, limit);
    if (did < 0 || v.failed)
      return -1;
    most = std::max(most, did);
    v.flush();
    v.carry(xf, near, xw, far, fresh);
    v.carry(rf, near, rw, far, fresh);
  }
  v.clear(0, SLOTS);
  return most;
}

} // namespace mrlang_solvers

#endif
