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


// The packed Hermitian function of S^H diag(w) S, one matrix at every
// reached place and readout point. As in bartorch grid_kernel/grid_compress
// (src/csrc/ops/grid.c), accumulate only entries which reach this place.
// The extra diagonal can vary over any of the sample/readout axes but not
// over coils. Read it by its strides, without writing the broadcast out.
constexpr int GRAM_AXES = 8; // the compiler's maximum elementary tensor rank

struct GramProblem {
  const cx *weights, *basis;
  const float *between;
  const void *reached, *start, *entries;
  void *out;
  int32_t *table;  // null: dense. Otherwise index of the matrix at each voxel.
  int64_t places, readout, frames, shots, coefficients, U;
  int64_t sizes[GRAM_AXES], strides[GRAM_AXES];
  int32_t entry_rank, rank, real, wide;
};

MRLANG_SAMPLED_FN int64_t weight_at(const GramProblem &p, int64_t e, int64_t x) {
  int64_t at = 0;
  for (int d = p.rank - 1; d >= p.entry_rank; --d) {
    at += (x % p.sizes[d]) * p.strides[d];
    x /= p.sizes[d];
  }
  for (int d = p.entry_rank - 1; d >= 0; --d) {
    at += (e % p.sizes[d]) * p.strides[d];
    e /= p.sizes[d];
  }
  return at;
}

template <class Index>
MRLANG_SAMPLED_FN void gram(const GramProblem &p, int64_t pair, int64_t u,
                            int64_t x) {
  int64_t j = 0, i = pair;
  // Upper triangle, in the same order as Mix(packed=True).
  while (i > j)
    i -= ++j;
  const auto *start = static_cast<const Index *>(p.start);
  const auto *entries = static_cast<const Index *>(p.entries);
  const auto *reached = static_cast<const Index *>(p.reached);
  cx sum = {0.f, 0.f};
  for (int64_t q = start[u]; q < start[u + 1]; ++q) {
    const int64_t e = entries[q], t = e / p.shots;
    const cx w = p.weights ? p.weights[e] : cx{1.f, 0.f};
    const float energy = (w.re * w.re + w.im * w.im) * p.between[weight_at(p, e, x)];
    cx v = {1.f, 0.f};
    if (p.basis)
      v = mulc(p.basis[t * p.coefficients + j], p.basis[t * p.coefficients + i]);
    sum.re += energy * v.re;
    sum.im += energy * v.im;
  }
  const int64_t voxel = reached[u] * p.readout + x;
  const int64_t kept = u * p.readout + x;
  const int64_t at = p.table ? pair * p.U * p.readout + kept
                             : pair * p.places * p.readout + voxel;
  if (p.real)
    static_cast<float *>(p.out)[at] = sum.re;
  else
    static_cast<cx *>(p.out)[at] = sum;
  if (p.table && pair == 0)
    p.table[voxel] = int32_t(kept);
}

}  // namespace mrlang_sampled
