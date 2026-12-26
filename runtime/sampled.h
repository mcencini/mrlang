// Cartesian k-space read at a table of positions, and its adjoint: the
// bodies shared by the host and the card.
//
// A port of bartorch's sampled_gather and sampled_scatter
// (src/csrc/ops/grid.c): an entry of the table reads its place of the grid
// with its whole readout, contracted with the basis for its frame; the
// adjoint walks the places the table reaches, each from its own entries, so
// no two threads write one element and nothing is added atomically.
//
// The grid is ((coil, coefficient), place, readout) and the table ((coil,
// frame), shot, readout); `place` holds an entry's place or -1 for padding.
// The tables hold 32-bit numbers, as they lie on the card beside a solve.

#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define MRLANG_SAMPLED_FN __host__ __device__ inline
#else
#define MRLANG_SAMPLED_FN inline
#endif

namespace mrlang_sampled {

struct cx {
  float re, im;
};

MRLANG_SAMPLED_FN cx mul(cx a, cx b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
MRLANG_SAMPLED_FN cx mulc(cx a, cx b) {  // a times the conjugate of b
  return {a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im};
}

struct Problem {
  const cx *in;
  cx *out;
  const int32_t *place;    // (frames x shots): where an entry reads, or -1
  const cx *weights;       // (frames x shots), or null
  const cx *basis;         // (frames, coefficients), or null
  const int32_t *reached;  // (U): the places the table reaches
  const int32_t *start;    // (U + 1): where a place's entries begin in `entries`
  const int32_t *entries;  // the entries, place by place
  int64_t coils, coefficients, places, readout, frames, shots, U;
  int32_t adjoint;  // 2: the adjoint into memory that is already zero
};

// One element of the table: out[((c, t), s, x)].
MRLANG_SAMPLED_FN cx gather(const Problem &p, int64_t c, int64_t e, int64_t x) {
  const int64_t at = p.place[e], t = e / p.shots;
  cx acc = {0.f, 0.f};
  if (at < 0)
    return acc;
  for (int64_t r = 0; r < p.coefficients; r++) {
    const cx v = p.in[((c * p.coefficients + r) * p.places + at) * p.readout + x];
    const cx term = p.basis ? mul(p.basis[t * p.coefficients + r], v) : v;
    acc.re += term.re;
    acc.im += term.im;
  }
  return p.weights ? mul(acc, p.weights[e]) : acc;
}

// One element of the grid, at the u-th place reached: out[((c, r), place, x)].
MRLANG_SAMPLED_FN cx scatter(const Problem &p, int64_t c, int64_t r, int64_t u, int64_t x) {
  cx acc = {0.f, 0.f};
  for (int64_t q = p.start[u]; q < p.start[u + 1]; q++) {
    const int64_t e = p.entries[q], t = e / p.shots;
    cx v = p.in[((c * p.frames + t) * p.shots + (e - t * p.shots)) * p.readout + x];
    if (p.weights)
      v = mulc(v, p.weights[e]);
    if (p.basis)
      v = mulc(v, p.basis[t * p.coefficients + r]);
    acc.re += v.re;
    acc.im += v.im;
  }
  return acc;
}

}  // namespace mrlang_sampled
