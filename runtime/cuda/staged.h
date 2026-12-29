// Numbers that all threads of a block read, copied to its shared memory first.

#ifndef MRLANG_CUDA_STAGED_H
#define MRLANG_CUDA_STAGED_H

namespace mrlang_formula {

/// The T threads of a block copy `count` numbers, four at a time: `place(i)` gives where the
/// i-th four come from and, in `to`, how far into `stage` they go.
template <int T, class Place>
__device__ __forceinline__ void staged(float *stage, int count, const Place &place) {
  // So many loads of a thread are on their way before the first is waited for.
  constexpr int WAYS = 4;
  const int fours = (count + 3) / 4;
  for (int i = threadIdx.x; i < fours; i += WAYS * T) {
    float4 four[WAYS];
    int to[WAYS];
#pragma unroll
    for (int k = 0; k < WAYS; ++k)
      if (i + k * T < fours)
        four[k] = *reinterpret_cast<const float4 *>(place(i + k * T, to[k]));
#pragma unroll
    for (int k = 0; k < WAYS; ++k)
      if (i + k * T < fours)
        *reinterpret_cast<float4 *>(stage + to[k]) = four[k];
  }
}

} // namespace mrlang_formula

#endif
