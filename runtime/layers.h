// One iteration of a proximal solver, or its gradient, as a list of operations.
//
// A step of BART's iterative algorithms (src/iter/italgos.c, admm.c), and of
// bartorch's blocks made of them (src/bartorch/optim/_blocks.py), is a few
// applications of operators, combinations of vectors, proximal steps and maybe a
// linear solve.  Its gradient is the transposed list: an operator becomes its
// adjoint, a combination hands its result to every vector in it, a proximal step
// becomes its derivative, a solve one more solve.  common/list.h makes both lists;
// this runs them.  Combinations that belong together arrive as one operation,
// which is one pass over the arrays, and one that ends in a soft threshold is
// one pass with it.

#ifndef MRLANG_LAYERS_H
#define MRLANG_LAYERS_H

#include <type_traits>

#include "common/ops.h"
#include "solvers.h"

namespace mrlang_solvers {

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

/// Runs the list as often as it says.
template <class V> int64_t layers(V &v, Layer &f) {
  if (!f.turns)
    return layer(v, f);
  bool still = false;
  for (f.done = 0; f.done < f.turns && !still; ++f.done) {
    if (layer(v, f))
      return -1;
    if (f.moved_count) {
      v.clear(S0, 3);
      for (int64_t k = 0; k < f.moved_count; ++k)
        v.measure(f.buffers[f.moved[k].now], f.buffers[f.moved[k].before], f.moved[k].size);
      double s[3]; // |new - old|^2, |new|^2, |old|^2
      v.read(S0, 3, s);
      still = s[0] <= f.still * f.still * s[1];
    }
    v.flush(); // what waits has the arrays' addresses, but not `next` their places
    still = f.next(f.context, f.done) || still;
  }
  return 0;
}

} // namespace mrlang_solvers

#endif
