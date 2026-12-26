// The element types of a network's activations: float, half and bfloat16.
// (bartorch src/csrc/ops/groupnorm.cu.)

#ifndef MRLANG_CUDA_ELEMENTS_CUH
#define MRLANG_CUDA_ELEMENTS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define MRLANG_API __attribute__((visibility("default")))

namespace {

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ float from_float<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half(v);
}
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

/// f(T{}) for the type numbered `dtype` in _networks.py; null, or what went wrong.
template <class F> const char *element(int dtype, F f) {
  const cudaError_t error = dtype == 0   ? f(float{})
                            : dtype == 1 ? f(__half{})
                            : dtype == 2 ? f(__nv_bfloat16{})
                                         : cudaErrorInvalidValue;
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}

} // namespace

#endif
