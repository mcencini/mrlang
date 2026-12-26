// Convolutions of a learned potential (WCRR: src/mrlang/_wcrr.py).
//
// PyTorch's convolutions are made for many channels.  With 2 to 16 of them, what
// counts is how often the volume is read, so here:
// - the channels of a voxel are next to each other, as the real and imaginary part of
//   a complex image are;
// - the step between the filters and their adjoint is done by the last filter as it
//   writes;
// - neither padded nor turned copies are made: a neighbour outside a plane counts as
//   zero, and the filters are turned, not the image.
// A few planes run at a time, with those above and below: _wcrr.py keeps no more.
//
//   out[p][o] = sum over d, i of weights[d][i][o] in[p + d][i],   d over 3 x 3 x 3
//
// `in` begins a plane before `out` and ends one after it.  Rows of `weights` are
// filled up to whole groups of four.
//
// For training, two more steps.  With u the filtered image and v the filtered cotangent
// of the potential's gradient, `bend` makes the derivatives of
// `energy * e(u) + phi(u) v` (`turn_on` that by u alone, for a linear solve with the
// second derivative), and `weights3` those of a filter,
//
//   out[turn[d]][i][o] = sum over p of in[p + d][i] back[p][o]
//
// where `turn` undoes the turn of the filter.  Both add to rows of partial sums, one
// for each of the threads or blocks that share the work; _wcrr.py adds the rows at the
// end of an image.
//
// What is here is what both backends share.  cpu/networks.cpp has the loops for the
// CPU, cuda/potential.cuh the kernel.

#ifndef MRLANG_POTENTIAL_H
#define MRLANG_POTENTIAL_H

#include "common/complex.h"

#include <cmath>
#include <cstdint>

// The channels side by side in a register.  A sum over them keeps a compiler from
// doing so by itself; a card's threads each do one after the other.
#if defined(__CUDACC__) || !defined(_OPENMP) || _OPENMP < 201307 // simd: 4.0
#define MRLANG_CHANNELS(...)
#else
#define MRLANG_PRAGMA(text) _Pragma(#text)
#define MRLANG_CHANNELS(...) MRLANG_PRAGMA(omp simd reduction(__VA_ARGS__))
#endif

namespace mrlang_networks {

MRLANG_HD float huber(float v) {
  const float a = std::fabs(v);
  return a < 1.f ? .5f * v * v : a - .5f;
}

MRLANG_HD float clip(float v) { return v < -1.f ? -1.f : v > 1.f ? 1.f : v; }

/// What the last filter's responses go through: `settings` is beta, the weak
/// convexity and one scale per channel.  Returns their energy.
template <int O> MRLANG_HD float respond(float *r, const float *settings) {
  const float beta = settings[0], weak = settings[1];
  float e = 0.f;
  MRLANG_CHANNELS(+ : e)
  for (int o = 0; o < O; o++) {
    const float s = settings[2 + o], g = r[o] * s;
    e += (huber(beta * g) / beta - weak * huber(g)) / (s * s);
    r[o] = (clip(beta * g) - weak * clip(g)) / s;
  }
  return e;
}

/// `u` becomes the derivative with respect to it, and `v`, if there is one, phi(u),
/// which is the derivative with respect to v.  Those of beta and of the scales are
/// added to `sums`, and phi(u) v itself behind them.
template <int O>
MRLANG_HD void bend(float *u, float *v, const float *settings, float energy, float share,
                    float *sums) {
  const float beta = settings[0], weak = settings[1];
  float all_beta = 0.f, all = 0.f;
  MRLANG_CHANNELS(+ : all_beta, all)
  for (int o = 0; o < O; o++) {
    const float s = settings[2 + o], r = 1.f / s, t = u[o] * s, bt = beta * t;
    const float steep = std::fabs(bt) < 1.f ? 1.f : 0.f;
    const float near = std::fabs(t) < 1.f ? 1.f : 0.f;
    const float phi = (clip(bt) - weak * clip(t)) * r, w = v ? v[o] : 0.f;
    const float e = (huber(bt) / beta - weak * huber(t)) * r * r;
    const float d = w * (beta * steep - weak * near);
    const float of_beta =
        w * t * steep * r + energy * (clip(bt) * bt - huber(bt)) * r * r / (beta * beta);
    const float of_scale = (d * u[o] - w * phi + energy * (phi * u[o] - 2.f * e)) * r;
    all_beta += share * of_beta;
    sums[1 + o] += share * of_scale;
    all += share * phi * w;
    u[o] = share * (d + energy * phi);
    if (v)
      v[o] = share * phi;
  }
  sums[0] += all_beta, sums[1 + O] += all;
}

/// Whether each of the two parts of the potential is still curved at `u`: a bit a
/// channel for the first, and 16 further on for the second.  All that `turn_on` needs
/// of `u`, so a solve can keep it for its next steps.
template <int O> MRLANG_HD uint32_t curved(const float *u, const float *settings) {
  uint32_t bits = 0;
  for (int o = 0; o < O; o++) {
    const float t = std::fabs(u[o] * settings[2 + o]);
    bits |= (uint32_t)(settings[0] * t < 1.f) << o | (uint32_t)(t < 1.f) << (16 + o);
  }
  return bits;
}

/// The derivative of `respond` where it is `curved` so, times `v`, in its place: what a
/// solve with the second derivative of the energy asks for, which wants nothing of beta
/// or the scales.
template <int O> MRLANG_HD void turn_on(float *v, uint32_t bits, const float *settings) {
  for (int o = 0; o < O; o++)
    v[o] *= (bits >> o & 1u ? settings[0] : 0.f) - (bits >> (16 + o) & 1u ? settings[1] : 0.f);
}

/// Where the gradient of each of the 27 weights of a turned filter belongs.
struct Turn {
  int32_t to[27];
};

/// f.run<in, out>() for the channels of the published network.
template <class F> bool filter_of(int64_t in, int64_t out, F f) {
  if (in == 2 && out == 4)
    f.template run<2, 4>();
  else if (in == 4 && out == 8)
    f.template run<4, 8>();
  else if (in == 8 && out == 16)
    f.template run<8, 16>();
  else if (in == 16 && out == 8)
    f.template run<16, 8>();
  else if (in == 8 && out == 4)
    f.template run<8, 4>();
  else if (in == 4 && out == 2)
    f.template run<4, 2>();
  else
    return false;
  return true;
}

} // namespace mrlang_networks

#endif
