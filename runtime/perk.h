// Parameters from signals by regression with kernels: PERK (Nataraj et al., IEEE Trans Med
// Imaging 37:2103, 2018), after a voxel's density and phase are taken out.
//
//   s      K numbers of a voxel, real or complex, and m, a signal of length one
//   p, n   the phase of <m, s> and the length of s:  x = conj(p) s / n
//   z      x as real numbers (its real part, where the signals are real), and behind them
//          what is known of the voxel (B1, ...)
//   y      centre + sum over f of weight[f] cos(2 pi (turns[f] . z + shift[f]))
//
// y are the parameters, and last the reciprocal of the length that such a signal has with a
// density of one: times n p it is the voxel's density, with its phase.
//
// From BlochSim (_perk_kernels.hpp, _perk_cpu.cpp): both products and the cosine between
// them for a block of voxels at a time, so that the features of an image never exist, the
// staging of blocks in a card's shared memory, and an adjoint that makes the features
// again.  Taking out the phase, inside the kernel, and the images' own layout are new.

#pragma once

#include "common/lanes.h"

#include <cmath>
#include <cstdint>

namespace mrlang_perk {

using namespace mrlang;

/// Mirrored by _Problem in src/mrlang/_perk.py.
struct Problem {
  const float *image;  // (outer, K, inner), pairs of numbers where `parts` is two
  const float *known;  // (extra, voxels)
  float *values;       // (parameters, voxels); for the adjoint, what they are weighted with
  float *density;      // (voxels), pairs as the image; the same
  float *back;         // like the image: the adjoint's result; else null
  const float *mean;   // m: K numbers, or pairs as the image
  const float *turns;  // (features, inputs)
  const float *shift;  // (features)
  const float *weight; // (features, parameters + 1)
  const float *centre; // (parameters + 1)
  int64_t outer, inner;
  int32_t K, parts;
  int32_t signals; // real numbers of x that are used: K, the real parts, or all
  int32_t extra, features, parameters;

  MRLANG_HD int inputs() const { return signals + extra; }
  MRLANG_HD int outputs() const { return parameters + 1; }
  MRLANG_HD int64_t voxels() const { return outer * inner; }
  /// Of a voxel's signal.
  MRLANG_HD int numbers() const { return K * parts; }
  /// Number k of a voxel's signal in `image`.
  MRLANG_HD int64_t at(int64_t voxel, int k) const {
    return ((voxel / inner * K + k) * inner + voxel % inner) * parts;
  }
};

/// What is taken out of a signal: length n, of which `by` is the reciprocal, and phase p;
/// r = |<m, s>| / n.  A signal of zeros has n 0 and stays one.
template <class T> struct Taken {
  T n, by, r;
  Complex<T> p;
};

/// `s(d)`: real number d of a voxel's signal, the imaginary parts behind the real ones.
template <class T, class Signal> MRLANG_HD Taken<T> take(const Problem &q, Signal s) {
  const T zero = all<T>(0.f), one = all<T>(1.f);
  const bool pairs = q.parts == 2;
  T square = zero;
  Complex<T> with{zero, zero};
  for (int k = 0; k < q.K; ++k) {
    const T a = s(k), b = pairs ? s(q.K + k) : zero;
    const float c = q.mean[k * q.parts], d = pairs ? q.mean[k * 2 + 1] : 0.f;
    square += a * a + b * b;
    with.x += c * a + d * b;
    with.y += c * b - d * a;
  }
  Taken<T> t;
  t.n = root(square);
  t.by = one / select(t.n > 0.f, t.n, one);
  const T size = root(with.x * with.x + with.y * with.y);
  const T turn = one / select(size > 0.f, size, one);
  t.p = {select(size > 0.f, with.x * turn, one), with.y * turn};
  t.r = select(size > 0.f, size * t.by, one);
  return t;
}

/// Number d of the signal without its length and phase.
template <class T, class Signal>
MRLANG_HD T without(const Problem &q, const Taken<T> &t, Signal s, int d) {
  if (q.parts == 1)
    return t.by * t.p.x * s(d);
  const int k = d < q.K ? d : d - q.K;
  const T a = s(k), b = s(q.K + k);
  return t.by * (d < q.K ? a * t.p.x + b * t.p.y : b * t.p.x - a * t.p.y);
}

/// The adjoint of taking them out: `g(d)`, what x is weighted with if it is used, becomes what the
/// signal is, `put(d, ...)`.  `length` and `phase`: the weights of the relative change of n
/// and of the change of p's angle, from the density.
template <class T, class Input, class Weight, class Put>
MRLANG_HD void give_back(const Problem &q, const Taken<T> &t, Input x, Weight g, Put put, T length,
                         T phase) {
  const T zero = all<T>(0.f), one = all<T>(1.f);
  const bool pairs = q.parts == 2;
  // dx = y - x Re<x, y> - i x Im<m, y> / r, with y the change of s over n p.
  for (int k = 0; k < q.K; ++k) {
    const T a = g(k), c = x(k);
    length -= a * c;
    if (pairs) {
      const T b = q.K + k < q.signals ? g(q.K + k) : zero, d = x(q.K + k);
      length -= b * d;
      phase -= b * c - a * d;
    }
  }
  const T some = select(t.n > 0.f, t.by, zero), turned = phase * (one / t.r);
  for (int k = 0; k < q.K; ++k) {
    T a = g(k) + length * x(k), b = zero;
    if (!pairs) {
      put(k, some * t.p.x * a);
      continue;
    }
    b = (q.K + k < q.signals ? g(q.K + k) : zero) + length * x(q.K + k) +
        turned * q.mean[2 * k]; // and i m
    a -= turned * q.mean[2 * k + 1];
    put(k, some * (a * t.p.x - b * t.p.y));
    put(q.K + k, some * (a * t.p.y + b * t.p.x));
  }
}

} // namespace mrlang_perk
