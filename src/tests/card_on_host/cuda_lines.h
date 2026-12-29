// What the generated line kernels (runtime/cuda/lines) need of CUDA beyond
// cuda_runtime.h, to run as a card runs them, on the CPU. Included in front of
// everything, so that the system's own headers do not see __CUDACC__.
#pragma once
#define _USE_MATH_DEFINES // MinGW has M_PI only then
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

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
inline unsigned __float_as_uint(float f) {
  unsigned u;
  std::memcpy(&u, &f, sizeof u);
  return u;
}
inline int __float2int_rn(float v) { return int(std::lrintf(v)); }
inline float __bfloat162float(__nv_bfloat16 w) { return __uint_as_float(unsigned(w.bits) << 16); }
inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) { return (unsigned long long)(((unsigned __int128)a * b) >> 64); }
inline int __clz(int v) { return v ? __builtin_clz(unsigned(v)) : 32; }

// The card: how many processors it has, and what was launched on it last.
extern "C" {
inline int card_processors = 2;
inline int card_launch[3] = {}; // threads, bytes of shared memory, blocks
inline int card_launches = 0;
inline bool card_refused = false; // every launch, as a driver does with a file it cannot translate
__attribute__((used, visibility("default"))) inline void card_refuses(int yes) { card_refused = yes != 0; }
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
enum { cudaDevAttrMultiProcessorCount, cudaDevAttrMaxSharedMemoryPerBlockOptin, cudaDevAttrComputeCapabilityMajor,
       cudaDevAttrComputeCapabilityMinor, cudaDevAttrReservedSharedMemoryPerBlock,
       cudaEventDisableTiming, cudaMemcpyHostToDevice };
inline cudaError_t cudaGetDevice(int *device) { return *device = 0, cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int *value, int what, int) {  // 8.6, as an A40
  *value = what == cudaDevAttrMultiProcessorCount ? card_processors
           : what == cudaDevAttrMaxSharedMemoryPerBlockOptin ? 101376
           : what == cudaDevAttrReservedSharedMemoryPerBlock ? 1024
           : what == cudaDevAttrComputeCapabilityMajor ? 8 : 6;
  return cudaSuccess;
}
#ifdef MRLANG_COUNTED // count.cpp
extern "C" int count_array(const void *at, size_t bytes);
extern "C" void count_set(const void *at, size_t bytes);
extern "C" void count_ended();
#else
inline int count_array(const void *, size_t) { return -1; }
inline void count_set(const void *, size_t) {}
inline void count_ended() {}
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
inline cudaError_t cudaMemset2DAsync(void *to, size_t next, int value, size_t row, size_t rows, cudaStream_t) {
  for (size_t r = 0; r < rows; r++)
    std::memset((char *)to + r * next, value, row);
  return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t *, unsigned) { return cudaErrorInvalidValue; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) { return *e = card_time, cudaSuccess; }
struct cudaFuncAttributes {
  int maxThreadsPerBlock, numRegs;
};
template <class F> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *can, F) {
  return can->maxThreadsPerBlock = 384, can->numRegs = 96, cudaSuccess;
}

#ifdef MRLANG_GUARDED
// What the blocks of a launch share is nan when it begins, and no byte behind what the
// launch asked for may have changed when it ends.
#define CARD_ROOM (1 << 18)
inline std::mutex card_guard;
inline unsigned char *card_room = nullptr;
inline void card_begins(unsigned char *room) {
  std::lock_guard<std::mutex> hold(card_guard);
  if (card_room != room)
    std::memset(card_room = room, 0xff, CARD_ROOM);
}
inline void card_ends(size_t shared) {
  const auto *room = std::exchange(card_room, nullptr);
  const auto fine = [](unsigned char c) { return c == 0xff; };
  if (room && (shared > 101376 || !std::all_of(room + shared, room + CARD_ROOM, fine))) {
    std::fprintf(stderr, "a block wrote past its %zu bytes, or asked for too many\n", shared);
    std::abort();
  }
}
#else
inline void card_ends(size_t) {}
#endif

// A grid of blocks in three dimensions, with shared memory of a size.
template <class F> void launch_grid(dim3 blocks, int width, size_t shared, cudaStream_t s, F kernel) {
  if (card_refused)
    return apart.store(true); // what cudaGetLastError answers next
  card_launch[0] = width, card_launch[1] = int(shared);
  card_launch[2] = int(blocks.x * blocks.y * blocks.z);
  ++card_launches;
  if (card_costs) card_time += card_costs(width, int(shared));
  for (unsigned i = 0; i < blocks.y * blocks.z; ++i)
    launch(dim3(blocks.x), width, 0, s, [&, i] {
      blockIdx.y = i % blocks.y, blockIdx.z = i / blocks.y;
      gridDim = blocks;
      kernel();
    });
  count_ended();
  card_ends(shared);
}

// A cooperative launch: all blocks at once, each with shared memory of its own.  Few
// threads to a block, since there is one of this machine for each.
#define MRLANG_PLANE_THREADS 8
#define MRLANG_PLANE_HELD 64 /* values of an image a thread may hold */
enum { cudaDevAttrCooperativeLaunch = 1000, cudaFuncAttributeMaxDynamicSharedMemorySize };
inline thread_local char *card_own;
#define MRLANG_OWN(smem) reinterpret_cast<cplx *>(card_own)
#define MRLANG_WAITED() std::this_thread::yield()
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
template <class F> cudaError_t cudaFuncSetAttribute(F, int, int) { return cudaSuccess; }
template <class F> cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *each, F, int, size_t) {
  return *each = 4, cudaSuccess;
}
extern "C" {
inline int card_together = 0; // launches of this kind
__attribute__((used, visibility("default"))) inline int card_ran_together() { return card_together; }
}
template <class Kernel, class... Args>
cudaError_t launched_together(Kernel kernel, unsigned blocks, size_t room, cudaStream_t, Args... given) {
  if (card_refused)
    return cudaErrorInvalidValue;
  std::vector<std::thread> at_once;
  ++card_together;
#ifdef MRLANG_COUNTED // count.cpp keeps the bytes launch by launch
  ++card_launches;
#endif
  for (unsigned block = 0; block < blocks; ++block)
    at_once.emplace_back([=] {
      std::vector<char> own(room + 16);
      launch(dim3(1), MRLANG_PLANE_THREADS, 0, nullptr, [&] {
        blockIdx.x = block, gridDim.x = blocks;
        card_own = own.data() + (16 - reinterpret_cast<uintptr_t>(own.data()) % 16) % 16;
        kernel(given...);
      });
    });
  for (auto &t : at_once)
    t.join();
  count_ended();
  return cudaSuccess;
}
