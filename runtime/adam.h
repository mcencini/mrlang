// Gradient descent with Adam's moments: the loop of BART's `sgd`
// (src/iter/italgos.c), its projection after every update.
//
// The gradient is the host's, by a call an iteration, or that of
// 1/2 <x, N x> - <x, b> + lam/2 |x|^2 + g(x) for a program N: then the loop never
// leaves C++ but for g and a monitor, and the update is one pass with the last
// step of the gradient (common/adam.h), on a CPU a few places of the image at a
// time where N has them apart: their products are then held nowhere.

#ifndef MRLANG_ADAM_H
#define MRLANG_ADAM_H

#include "common/adam.h"
#include "smooth.h"

namespace mrlang_solvers {

enum Constraint : int32_t { BETWEEN = 0, BALL = 1, HOST_SIDE = 2, TENSOR_BOX = 3 };

/// One of the unknowns.  Mirrors _native.Unknown in Python.
struct Unknown {
  void *x, *m, *v;     // m is like x;  v too, or for BALL one real number a group
  const void *g, *w;   // g null: no update. w: tied sizes, or TensorBounds for TENSOR_BOX
  const double *steps; // for every iteration; read after the gradient is there
  int64_t n, t;        // real numbers;  updates so far
  Layout at;           // BALL
  double low, high;    // BETWEEN;  BALL: high is the radius
  int32_t constraint;
  int32_t wide, pairs; // in double precision;  complex
  int32_t halves;      // m and v are Stored
};

struct Descent {
  Unknown *of;
  int64_t count, iters;
  double beta1, beta2, eps;
  /// The gradients of iteration i.  1: enough;  -1: an error.
  int (*slope)(void *context, int64_t i);
  /// Of unknown k, whose constraint is HOST_SIDE.
  int (*project)(void *context, int64_t i, int32_t k);
  /// The value before the update.  1: enough;  -1: an error.  Or null.
  int (*monitor)(void *context, int64_t i, double value);
  Energy energy; // g, or null
  void *context;
  // Or null; x is then its buffer 0, and buffer 1 is for the product.
  const Program *normal;
  const void *b;
  double lam;
  int64_t taken; // on return
};

/// <x, q>, <x, b> and |x|^2
struct Worth {
  static constexpr int In = 0, Out = 3;
  const cx *x, *q, *b;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx a = x[i];
    s[0] += dot<S>(a, q[i]);
    s[1] += dot<S>(a, b[i]);
    s[2] += square<S>(a);
  }
};

/// The unknown moves along the gradient `slope`.
template <class T, bool Fit, class V>
void moved(V &v, const Unknown &u, Gradients<T, Fit> slope, const Moments<T> &by) {
  T *const x = static_cast<T *>(u.x), *const m = static_cast<T *>(u.m);
  T *const s = static_cast<T *>(u.v);
  if (u.constraint == BALL) {
    const T radius = T(u.high);
    if (u.pairs)
      v.tied(Tied<T, 2, Fit>{x, m, s, slope, by, radius, u.at});
    else
      v.tied(Tied<T, 1, Fit>{x, m, s, slope, by, radius, u.at});
  } else if (u.halves) {
    if constexpr (sizeof(T) == sizeof(float))
      v.halved(x, u.m, u.v, slope, by, Rounding{uint32_t(u.t)}, u.n / 2);
  } else if (u.w && u.constraint != TENSOR_BOX) {
    v.numbers(Adam<T, Fit, true>{x, m, s, slope, static_cast<const T *>(u.w), by}, u.n);
  } else {
    v.numbers(Adam<T, Fit>{x, m, s, slope, nullptr, by}, u.n);
  }
}

/// Returns 0, or -1 when a host step failed.
template <class V> int64_t descent(V &v, Descent &f) {
  auto by = [&](const Unknown &u, int64_t i, auto one) {
    const bool box = u.constraint == BETWEEN;
    return moments<decltype(one)>(f.beta1, f.beta2, u.steps[i], f.eps, u.t, box ? u.low : -HUGE_VAL,
                                  box ? u.high : HUGE_VAL);
  };
  f.taken = 0;
  for (int64_t i = 0; i < f.iters; ++i, ++f.taken) {
    if (f.normal) {
      Unknown &u = f.of[0];
      void **buffers = f.normal->buffers;
      const real *b = static_cast<const real *>(f.b);
      ++u.t;
      const auto now = by(u, i, real(0));
      Gradients<real, true> slope{nullptr, b, real(f.lam)};
      if (f.monitor || f.energy || !v.descends(*f.normal, u, slope, now)) {
        if (apply(v, *f.normal, 0, 1))
          return -1;
        double value = 0, g = 0;
        if (f.monitor) {
          const cx *x = static_cast<const cx *>(u.x), *q = static_cast<const cx *>(buffers[1]);
          double s[3];
          v.run(Worth{x, q, static_cast<const cx *>(f.b)}, u.n / 2, {}, {S0, S1, S2}, false);
          v.read(S0, 3, s);
          value = 0.5 * s[0] - s[1] + 0.5 * f.lam * s[2];
        }
        if (f.energy && f.energy(f.context, 0, 1, &g))
          return -1;
        if (f.monitor)
          if (const int said = f.monitor(f.context, i, value + g))
            return said < 0 ? -1 : 0;
        slope.q = static_cast<const real *>(buffers[1]);
        moved(v, u, slope, now);
      }
    } else if (const int said = f.slope(f.context, i)) {
      return said < 0 ? -1 : 0;
    } else {
      for (int64_t k = 0; k < f.count; ++k) {
        Unknown &u = f.of[k];
        if (!u.g)
          continue;
        ++u.t;
        if (u.wide)
          moved(v, u, Gradients<double, false>{static_cast<const double *>(u.g), nullptr, 0},
                by(u, i, double(0)));
        else
          moved(v, u, Gradients<float, false>{static_cast<const float *>(u.g), nullptr, 0},
                by(u, i, float(0)));
      }
    }
    for (int64_t k = 0; k < f.count; ++k) {
      const Unknown &u = f.of[k];
      if (!f.normal && !u.g)
        continue;
      if (u.constraint == TENSOR_BOX) {
        const TensorBounds &b = *static_cast<const TensorBounds *>(u.w);
        if (u.wide)
          v.numbers(Projected<double>{static_cast<double *>(u.x), b}, u.n);
        else
          v.numbers(Projected<float>{static_cast<float *>(u.x), b}, u.n);
      } else if (u.constraint == HOST_SIDE && f.project && f.project(f.context, i, int32_t(k)))
        return -1;
    }
    if (v.failed)
      return -1;
  }
  return 0;
}

} // namespace mrlang_solvers

#endif
