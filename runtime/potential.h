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
// What is here is what both backends share.  cpu/networks.cpp has the loops for the
// CPU, cuda/potential.cuh the kernel.

#ifndef MRLANG_POTENTIAL_H
#define MRLANG_POTENTIAL_H

#include "common/complex.h"

#include <cmath>
#include <cstdint>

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
  for (int o = 0; o < O; o++) {
    const float s = settings[2 + o], g = r[o] * s;
    e += (huber(beta * g) / beta - weak * huber(g)) / (s * s);
    r[o] = (clip(beta * g) - weak * clip(g)) / s;
  }
  return e;
}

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
