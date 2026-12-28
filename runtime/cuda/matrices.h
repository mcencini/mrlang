// The matrices whose singular values a thread block shrinks (../low_rank.h), in shared memory.

#pragma once

#include "../low_rank.h"

#include <algorithm>

using namespace mrlang_low_rank;

extern __shared__ int64_t scratch[];

namespace {

/// `matrices`: 2, and one more for a derivative.
size_t scratch_bytes(int k, int matrices) {
  const int n = (k + 1) & ~1;
  return n * sizeof(int64_t) + matrices * n * n * sizeof(cx) + (6 * n + 2) * sizeof(float) +
         2 * sizeof(int);
}

unsigned blocks(int64_t n) { return unsigned(std::min<int64_t>(n, 65535)); }

} // namespace

__device__ __forceinline__ Work<float> work(int n) {
  Work<float> w;
  w.G = reinterpret_cast<cx *>(scratch + n);
  w.V = w.G + n * n;
  w.sums = reinterpret_cast<float *>(w.V + n * n);
  w.line = w.sums + n;
  w.bound = w.line + 5 * n;
  w.more = reinterpret_cast<int *>(w.bound + 2);
  return w;
}

/// The third matrix, behind the rest of `work`.
__device__ __forceinline__ cx *third(const Work<float> &w) {
  return reinterpret_cast<cx *>(w.more + 2);
}

/// Adds every thread's part to a number on the card.
__device__ __forceinline__ void collect(double *slope, double part) {
  for (int apart = 16; apart; apart /= 2)
    part += __shfl_xor_sync(~0u, part, apart);
  if (threadIdx.x % 32 == 0 && part != 0.)
    atomicAdd(slope, part);
}
