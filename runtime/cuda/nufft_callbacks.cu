// nufft_fine.cuh as cuFFT's callbacks: compiled to LTO-IR alone
// (tools/build_nufft.py), as bartorch's src/csrc/ops/fft_callbacks_lto.cu is.
#include "nufft_fine.cuh"

__device__ float2 mrlang_fine_load(void *, unsigned long long off, void *info, void *) {
  return mrlang_fine::loaded(*(const mrlang_fine::Fine *)info, (unsigned)off);
}

__device__ void mrlang_fine_store(void *, unsigned long long off, float2 v, void *info,
                                  void *) {
  mrlang_fine::stored(*(const mrlang_fine::Fine *)info, (unsigned)off, v);
}
