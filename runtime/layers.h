// One iteration of a proximal solver, or its gradient, as a list of operations.
//
// A step of BART's iterative algorithms (src/iter/italgos.c, admm.c), and of
// bartorch's blocks made of them (src/bartorch/optim/_blocks.py), is a few
// applications of operators, combinations of vectors, proximal steps and maybe a
// linear solve.  Its gradient is the transposed list: an operator becomes its
// adjoint, a combination hands its result to every vector in it, a proximal step
// becomes its derivative, a solve one more solve.  _tape.py writes both lists;
// this runs them.  Combinations that belong together arrive as one operation,
// which is one pass over the arrays, and one that ends in a soft threshold is
// one pass with it.

#ifndef MRLANG_LAYERS_H
#define MRLANG_LAYERS_H

#include <type_traits>

#include "solvers.h"

namespace mrlang_solvers {

constexpr int TERMS = 4;

enum OpKind : int32_t {
  RUN = 0,     // out = A in
  SUM = 1,     // out = sum_i c_i in_i
  SHRINK = 2,  // w = sum_i c_i in_i;  out = w shrunk by t;  dual = w - out
  CLAMP = 3,   // out = the parts of in that are above zero
  TANGENT = 4, // out = the derivative of a shrinkage by t applied to out
  MASK = 5,    // out = out where a clamped array is above zero
  DOT = 6,     // Re <in_0, in_1>
  SOLVE = 7,   // (N + rho K + lam) x = r, in the buffers of `cg`
  // Of total generalized variation, see common/differences.h.  size: an image
  LIFT = 8,   // out = c_0 (G in_0, 0) + c_1 (in_1, E in_1) + the other terms
  DROP = 9,   // out = G^H in, or with `part` the field in + E^H in
  SWEEP = 10, // out = a sweep from zero for out, from the last with `part`
  NORM = 11,  // |sum_i c_i in_i|, for the tolerance of the solve that follows
};

/// Mirrors _tape.Op.
struct Op {
  int32_t kind, terms; // SOLVE: how it starts, as for `cg`.  LIFT: past two
  // TANGENT and MASK: in[0] is what the step returned.  SOLVE from READY: the
  // right-hand side is the residual less in[0] plus in[1], or NORM has seen it: -1.
  int32_t in[TERMS];
  int32_t out, dual; // dual: or -1
  double c[TERMS];
  double t;
  double lift;            // TANGENT: see `tangent`
  int64_t size;           // complex entries
  const Program *program; // RUN
  const Layout *layout;   // SHRINK, TANGENT
  System *system;         // SOLVE, with rho = c[0] and lam = c[1]
  double *result;         // DOT, and TANGENT for its derivative in t, or null
  const Grid *grid;       // LIFT, DROP, SWEEP
  // SHRINK in two parts, or null: from entry `split` on by ratio t.  TANGENT: of
  // the entries from `split` on.
  const Layout *second;
  int64_t split;
  double ratio;
  int32_t part, padding;
};

struct Layer {
  Op *ops;
  void **buffers;
  int64_t count;
  double tol; // of the linear solves, as are:
  int64_t iters, check;
};

/// sum_i c_i in_i
template <int N> struct Sum {
  const cx *in[N];
  real c[N];
  MRLANG_HD cx operator()(int64_t i) const {
    cx v = c[0] * in[0][i];
    for (int k = 1; k < N; ++k)
      v = v + c[k] * in[k][i];
    return v;
  }
};

/// f(the sum of the operation), with the number of its terms known to the
/// compiler.
template <class F> void summed(const Op &o, void **buffers, F f) {
  auto make = [&](auto n) {
    Sum<decltype(n)::value> s;
    for (int k = 0; k < n; ++k) {
      s.in[k] = static_cast<const cx *>(buffers[o.in[k]]);
      s.c[k] = static_cast<real>(o.c[k]);
    }
    f(s);
  };
  switch (o.terms) {
  case 1:
    return make(std::integral_constant<int, 1>{});
  case 2:
    return make(std::integral_constant<int, 2>{});
  case 3:
    return make(std::integral_constant<int, 3>{});
  default:
    return make(std::integral_constant<int, 4>{});
  }
}

/// Runs the list.  Non-zero: a host step failed.
template <class V> int64_t layer(V &v, Layer &f) {
  void **buffers = f.buffers;
  // Scalars wait on the device, so that one read serves several.
  constexpr int ROOM = S4 - S0 + 1;
  double *wanted[ROOM];
  int waiting = 0;
  auto flush = [&] {
    double s[ROOM];
    if (waiting)
      v.read(S0, waiting, s);
    for (int k = 0; k < waiting; ++k)
      *wanted[k] = s[k];
    waiting = 0;
  };
  auto slot = [&](double *result) {
    if (!result)
      return -1;
    if (waiting == ROOM)
      flush();
    // A sum over a larger array may have filled more parts of it.
    v.clear(S0 + waiting, 1);
    wanted[waiting] = result;
    return int(S0) + waiting++;
  };
  for (int64_t i = 0; i < f.count; ++i) {
    Op &o = f.ops[i];
    void *out = o.out < 0 ? nullptr : buffers[o.out];
    void *dual = o.dual < 0 ? nullptr : buffers[o.dual];
    switch (o.kind) {
    case RUN:
      if (apply(v, *o.program, o.in[0], o.out))
        return -1;
      break;
    case SUM:
      if (o.terms == 0)
        v.combine(false, 0, out, out, o.size);
      else if (o.terms > 1 || o.c[0] != 1 || o.in[0] != o.out)
        summed(o, buffers, [&](auto s) { v.assign(s, out, o.size); });
      break;
    case SHRINK:
      if (o.t > 0) {
        summed(o, buffers, [&](auto s) {
          v.shrink(s, out, dual, o.t, *o.layout);
          if (!o.second)
            return;
          for (auto &in : s.in)
            in += o.split;
          v.shrink(s, static_cast<cx *>(out) + o.split,
                   dual ? static_cast<cx *>(dual) + o.split : nullptr, o.ratio * o.t, *o.second);
        });
      } else {
        summed(o, buffers, [&](auto s) { v.assign(s, out, o.size); });
        if (dual)
          v.combine(false, 0, dual, dual, o.size);
      }
      break;
    case CLAMP:
      if (o.in[0] != o.out)
        v.combine(false, 1, buffers[o.in[0]], out, o.size);
      v.clamp(out, o.size);
      break;
    case TANGENT:
      if (o.t > 0)
        v.tangent(static_cast<cx *>(out) + o.split, static_cast<cx *>(buffers[o.in[0]]) + o.split,
                  o.t, o.lift, *o.layout, slot(o.result));
      else if (o.result)
        *o.result = 0;
      break;
    case MASK:
      v.mask(out, buffers[o.in[0]], o.size);
      break;
    case DOT:
      v.overlap(buffers[o.in[0]], buffers[o.in[1]], slot(o.result), o.size);
      break;
    case NORM:
      summed(o, buffers, [&](auto s) { v.norm_of(s, SIZE, o.size); });
      break;
    case SOLVE:
      flush(); // it has scalars of its own in the same places
      v.clear(S0, ROOM);
      o.system->rho = o.c[0];
      o.system->lam = o.c[1];
      if (o.terms == READY && f.tol > 0 && o.in[0] >= 0) {
        const cx *r = static_cast<const cx *>(buffers[CG_R]);
        const cx *e = static_cast<const cx *>(buffers[o.in[0]]);
        const cx *b = static_cast<const cx *>(buffers[o.in[1]]);
        v.norm_of(Sum<3>{{r, e, b}, {1, -1, 1}}, SIZE, o.size);
      }
      if (cg(v, *o.system, o.size, o.terms, f.tol, f.iters, f.check) < 0 || v.failed)
        return -1;
      break;
    case LIFT: {
      auto at = [&](int k) { return o.in[k] < 0 ? nullptr : buffers[o.in[k]]; };
      void *in[] = {at(2), at(3)};
      Differences<V>{v, *o.grid, o.size}.lift(at(0), at(1), o.c[0], o.c[1], o.terms, in, o.c + 2,
                                              out, o.part);
      break;
    }
    case DROP:
      Differences<V>{v, *o.grid, o.size}.drop(buffers[o.in[0]], out, o.part);
      break;
    case SWEEP:
      Differences<V>{v, *o.grid, o.size}.sweep(out, o.part);
      break;
    default:
      return -1;
    }
  }
  flush();
  return 0;
}

} // namespace mrlang_solvers

#endif
