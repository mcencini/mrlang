// What the generated line kernels (runtime/cuda/lines) need of CUDA beyond
// cuda_runtime.h, to run as a card runs them, on the CPU. Included in front of
// everything, so that the system's own headers do not see __CUDACC__.
#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <string>
#include <type_traits>

#define MRLANG_LINES_ON_HOST
#include "cuda_runtime.h"

#define __CUDACC__
#define __CUDA_ARCH__ 600
#define __noinline__
#define __align__(n) __attribute__((aligned(n)))

struct __nv_bfloat16 {
  uint16_t bits;
};
inline float __uint_as_float(unsigned u) {
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}
inline float __bfloat162float(__nv_bfloat16 w) { return __uint_as_float(unsigned(w.bits) << 16); }
inline int __clz(int v) { return v ? __builtin_clz(unsigned(v)) : 32; }

// The card: how many processors it has, and what was launched on it last.
extern "C" {
inline int card_processors = 2;
inline int card_launch[3] = {}; // threads, bytes of shared memory, blocks
inline int card_launches = 0;
__attribute__((used, visibility("default"))) inline void card_is(int n) { card_processors = n; }
__attribute__((used, visibility("default"))) inline int card_ran(int *what) {
  std::copy(card_launch, card_launch + 3, what);
  return card_launches;
}
}

// Time passes with launches: `card_takes`, us, of one with so many threads and bytes
// of shared memory; what was recorded has happened once `card_waits` is false.
using cudaEvent_t = double *;
enum { cudaErrorNotReady = 600 };
extern "C" {
inline double card_time = 0;
inline double (*card_costs)(int, int) = nullptr;
inline bool card_waits = false;
inline int card_events = 0;
__attribute__((used, visibility("default"))) inline void card_takes(double (*us)(int, int)) { card_costs = us; }
__attribute__((used, visibility("default"))) inline void card_is_behind(int yes) { card_waits = yes != 0; }
__attribute__((used, visibility("default"))) inline int card_has_events() { return card_events; }
}
inline cudaError_t cudaEventCreate(cudaEvent_t *e) { return *e = new double(0), ++card_events, cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { return delete e, --card_events, cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return card_waits ? cudaError_t(cudaErrorNotReady) : cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
  return *ms = float(1e-3 * (*b - *a)), cudaSuccess;
}
enum { cudaDevAttrMultiProcessorCount, cudaDevAttrComputeCapabilityMajor,
       cudaDevAttrComputeCapabilityMinor, cudaEventDisableTiming, cudaMemcpyHostToDevice };
inline cudaError_t cudaGetDevice(int *device) { return *device = 0, cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int *value, int what, int) {  // 8.6, as an A40
  *value = what == cudaDevAttrMultiProcessorCount ? card_processors
           : what == cudaDevAttrComputeCapabilityMajor ? 8 : 6;
  return cudaSuccess;
}
#ifdef MRLANG_COUNTED // count.cpp
extern "C" int count_array(const void *at, size_t bytes);
extern "C" void count_set(const void *at, size_t bytes);
#else
inline int count_array(const void *, size_t) { return -1; }
inline void count_set(const void *, size_t) {}
#endif
inline cudaError_t cudaMalloc(void **at, size_t n) {
  *at = std::malloc(n);
  return count_array(*at, n), cudaSuccess;
}
inline cudaError_t cudaFree(void *at) { return std::free(at), cudaSuccess; }
inline cudaError_t cudaMemcpy(void *to, const void *from, size_t n, int) {
  return std::memcpy(to, from, n), cudaSuccess;
}
inline cudaError_t cudaMemset(void *to, int value, size_t n) {
  return std::memset(to, value, n), count_set(to, n), cudaSuccess;
}
#define cudaMemsetAsync(to, value, n, stream) cudaMemset(to, value, n)
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t *, unsigned) { return cudaErrorInvalidValue; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) { return *e = card_time, cudaSuccess; }
struct cudaFuncAttributes {
  int maxThreadsPerBlock, numRegs;
};
template <class F> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *can, F) {
  return can->maxThreadsPerBlock = 384, can->numRegs = 96, cudaSuccess;
}

// A grid of blocks in two dimensions, with shared memory of a size.
template <class F> void launch_grid(dim3 blocks, int width, size_t shared, cudaStream_t s, F kernel) {
  card_launch[0] = width, card_launch[1] = int(shared), card_launch[2] = int(blocks.x * blocks.y);
  ++card_launches;
  if (card_costs) card_time += card_costs(width, int(shared));
  for (unsigned y = 0; y < blocks.y; ++y)
    launch(dim3(blocks.x), width, 0, s, [&, y] {
      blockIdx.y = y;
      kernel();
    });
}
