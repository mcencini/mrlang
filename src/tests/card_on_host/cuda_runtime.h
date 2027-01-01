// Enough of CUDA to run a hand-written module's kernels on the CPU: compiled
// by g++ with this in place of NVIDIA's header, after card_on_host.py has
// written `launch` for `<<<...>>>`. Every lane of a block is a thread: those of
// a warp meet at every shuffle, all of them at __syncthreads. Blocks run one
// after the other, so that memory they share is a static array. What this cannot show
// is the card's own arithmetic, memory order and speed.
#pragma once
#define MRLANG_CARD_ON_HOST
#define _USE_MATH_DEFINES // MinGW has M_PI only then
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifdef MRLANG_FIBERS
#include <csetjmp>
#include <ucontext.h>
#endif

#define __device__
#define __host__
#define __global__ static
#define __launch_bounds__(...)
#define __forceinline__ inline
#define __shared__ static
#define __constant__ static
#define __align__(n) __attribute__((aligned(n)))

using std::min;
struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
struct float2 {
  float x, y;
};
struct float4 {
  float x, y, z, w;
};
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
/// Whether the lanes of a block ever met at different places.
inline std::atomic<bool> apart{false};
inline cudaError_t cudaGetLastError() {
  return apart.exchange(false) ? cudaErrorInvalidValue : cudaSuccess;
}
inline const char *cudaGetErrorString(cudaError_t) { return "invalid argument"; }

#ifndef MRLANG_LINES_ON_HOST // cuda_lines.h has a card of its own
// A card as an A40, whose compiler gave every kernel the registers that the
// test asks for (MRLANG_HOST_REGISTERS), with as many processors (MRLANG_HOST_PROCESSORS).
struct cudaFuncAttributes {
  int numRegs, maxThreadsPerBlock;
};
enum { cudaDevAttrMultiProcessorCount, cudaDevAttrComputeCapabilityMajor,
       cudaDevAttrComputeCapabilityMinor };
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *a, const void *) {
  const char *asked = getenv("MRLANG_HOST_REGISTERS");
  *a = {asked ? atoi(asked) : 40, 1024};
  return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int *device) { return *device = 0, cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int *value, int what, int) {
  const char *asked = getenv("MRLANG_HOST_PROCESSORS");
  *value = what == cudaDevAttrMultiProcessorCount ? (asked ? atoi(asked) : 84) : what == cudaDevAttrComputeCapabilityMajor ? 8 : 6;
  return cudaSuccess;
}
enum { cudaMemcpyHostToDevice = 2 };
template <class T>
cudaError_t cudaMemcpyToSymbolAsync(T &to, const void *from, size_t n, size_t at, int, cudaStream_t) {
  return std::memcpy(reinterpret_cast<char *>(&to) + at, from, n), cudaSuccess;
}
using cudaEvent_t = void *;
enum { cudaEventDisableTiming = 2, cudaFuncAttributeMaxDynamicSharedMemorySize = 1 };
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, int) {
  static int one;
  return *event = &one, cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, int) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
template <class F> cudaError_t cudaFuncSetAttribute(F &, int, int) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
#endif
enum { cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
inline void cudaMemcpyAsync(void *to, const void *from, size_t n, int, cudaStream_t) {
  std::memcpy(to, from, n);
}
inline cudaError_t cudaMemsetAsync(void *to, int value, size_t n, cudaStream_t) {
  std::memset(to, value, n);
  return cudaSuccess;
}
enum { cudaMemoryTypeHost = 1, cudaMemoryTypeDevice };
struct cudaPointerAttributes {
  int type;
};
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes *at, const void *) {
  at->type = cudaMemoryTypeDevice;
  return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

// Apple's std::barrier polls, and with far more lanes than cores a test that
// takes a second on Linux took three quarters of an hour. Waiting on a condition
// variable sleeps at once; elsewhere std::barrier is several times faster.
#ifdef MRLANG_FIBERS
// The lanes of a block take turns on one thread, each with a stack of its own: much
// faster than threads that wait for each other.  Every other block they go from the
// last lane to the first: where a meeting is missing, a lane that reads what another
// writes comes too early in one of the two.
struct Fibers {
  struct Fiber {
    ucontext_t first;
    jmp_buf at;
    bool begun, done;
  };
  static constexpr size_t STACK = 1 << 18;
  std::unique_ptr<char[]> stacks;
  size_t room = 0, now = 0;
  std::vector<Fiber> all;
  jmp_buf home;
  uint64_t moved = 0; // how many meetings were complete
  bool back = false;  // from the last lane to the first
  const std::function<void()> *body = nullptr;
};
inline thread_local Fibers fibers;

class Barrier {
public:
  explicit Barrier(int count) : count(count), left(count) {}
  void arrive_and_wait() {
    const uint64_t round = rounds;
    if (--left == 0) {
      left = count, ++rounds, ++fibers.moved;
      return;
    }
    while (rounds == round)
      if (!_setjmp(fibers.all[fibers.now].at))
        _longjmp(fibers.home, 1);
  }

private:
  uint64_t rounds = 0;
  int count, left;
};
#elif defined(__APPLE__)
class Barrier {
public:
  explicit Barrier(int count) : count(count), left(count) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mutex);
    const uint64_t round = rounds;
    if (--left == 0) {
      left = count, ++rounds;
      all.notify_all();
    } else {
      all.wait(lock, [&] { return rounds != round; });
    }
  }

private:
  std::mutex mutex;
  std::condition_variable all;
  uint64_t rounds = 0;
  int count, left;
};
#else
using Barrier = std::barrier<>;
#endif

constinit inline thread_local dim3 blockIdx, threadIdx, gridDim, blockDim;
inline thread_local Barrier *card_warp, *card_block;
inline thread_local double *lanes;

inline thread_local int *places; // this lane's meeting and the last one, all lanes
inline thread_local unsigned met;

/// All lanes have to come to the very same call: a card waits forever where some
/// are at another one, which a barrier that counts does not notice.
inline void __syncthreads(int line = __builtin_LINE()) {
  int *mine = places + (met++ % 2) * blockDim.x;
  mine[threadIdx.x] = line;
  card_block->arrive_and_wait();
  if (mine[0] != line && !apart.exchange(true))
    std::fprintf(stderr, "lanes of a block wait at lines %d and %d\n", mine[0], line);
}

template <class T> T __shfl_xor_sync(unsigned, T x, int apart) {
  const int lane = threadIdx.x & 31;
  std::memcpy(lanes + lane, &x, sizeof x);
  card_warp->arrive_and_wait();
  T other;
  std::memcpy(&other, lanes + (lane ^ apart), sizeof x);
  card_warp->arrive_and_wait();
  return other;
}

template <class T> T atomicAdd(T *to, T x) {
  static std::mutex one;
  std::lock_guard<std::mutex> lock(one);
  const T before = *to;
  *to += x;
  return before;
}

inline unsigned atomicOr(unsigned *to, unsigned x) {
  return std::atomic_ref<unsigned>(*to).fetch_or(x);
}

inline unsigned __brev(unsigned x) {
  unsigned y = 0;
  for (int bit = 0; bit < 32; ++bit)
    y |= (x >> bit & 1u) << (31 - bit);
  return y;
}

inline float cospif(float x) { return float(std::cos(x * 3.14159265358979323846)); }
inline float sinpif(float x) { return float(std::sin(x * 3.14159265358979323846)); }
#ifdef __APPLE__ // glibc has it, as a card does
inline void sincosf(float x, float *sine, float *cosine) { *sine = std::sin(x), *cosine = std::cos(x); }
#endif
inline void sincospif(float x, float *sine, float *cosine) {
  *sine = std::sin(3.14159265358979 * x), *cosine = std::cos(3.14159265358979 * x);
}

// numbers.h has these for a card only as NVIDIA's compiler reads it.
namespace mrlang {
inline float exp_(float x) { return std::exp(x); }
inline void sincos_(float x, float &s, float &c) { s = std::sin(x), c = std::cos(x); }
} // namespace mrlang

inline void __syncwarp() { card_warp->arrive_and_wait(); }

inline int atomicMax(int *to, int value) {
  static std::mutex one;
  std::lock_guard<std::mutex> lock(one);
  const int old = *to;
  *to = old > value ? old : value;
  return old;
}

/// The threads of the largest block so far, for a test to see which kernels ran.
extern "C" {
__attribute__((used)) inline int card_widest = 0;
}

#ifdef MRLANG_FIBERS
/// Every lane until it waits, and again until all are done; `turn(i)` before lane i goes on.
inline void take_turns(int width, const std::function<void()> &body,
                       const std::function<void(int)> &turn) {
  Fibers &f = fibers;
  if (f.room < width * Fibers::STACK)
    f.room = width * Fibers::STACK, f.stacks.reset(new char[f.room]);
  f.all.clear(), f.all.resize(width), f.body = &body, f.back = !f.back;
  for (volatile int left = width; left;) {
    const uint64_t before = f.moved;
    const int were = left;
    for (volatile int k = 0; k < width; k = k + 1) {
      const int i = f.back ? width - 1 - k : k;
      Fibers::Fiber &one = f.all[i];
      if (one.done)
        continue;
      f.now = i, turn(i);
      if (_setjmp(f.home))
        continue;
      if (one.begun)
        _longjmp(one.at, 1);
      one.begun = true;
      getcontext(&one.first);
      one.first.uc_stack.ss_sp = f.stacks.get() + i * Fibers::STACK;
      one.first.uc_stack.ss_size = Fibers::STACK;
      makecontext(&one.first, +[] {
        (*fibers.body)();
        fibers.all[fibers.now].done = true;
        _longjmp(fibers.home, 1);
      }, 0);
      setcontext(&one.first);
    }
    left = int(std::count_if(f.all.begin(), f.all.end(), [](auto &one) { return !one.done; }));
    if (left == were && f.moved == before) {
      std::fprintf(stderr, "lanes of a block wait for each other for ever\n");
      std::abort();
    }
  }
}

template <class F> void launch(dim3 blocks, int width, int, cudaStream_t, F kernel) {
  card_widest = std::max(card_widest, width);
  for (unsigned block = 0; block < blocks.x * blocks.y * blocks.z; ++block) {
    Barrier all(width);
    std::deque<Barrier> meet;
    std::vector<double> shared(width);
    std::vector<int> where(2 * width);
    std::vector<unsigned> times(width);
    for (int first = 0; first < width; first += 32)
      meet.emplace_back(32);
    blockIdx = dim3(block % blocks.x, block / blocks.x % blocks.y, block / blocks.x / blocks.y);
    gridDim = blocks, blockDim = dim3(width, 1, 1);
    card_block = &all, places = where.data();
    int last = -1;
    take_turns(width, kernel, [&](int i) {
      if (last >= 0)
        times[last] = met;
      last = i, met = times[i];
      threadIdx = dim3(i, 0, 0), card_warp = &meet[i / 32], lanes = &shared[i / 32 * 32];
    });
  }
}
#else
/// A thread for every lane, which goes through all blocks: one made for each block would be
/// thousands a second, and macOS refuses one now and then.
template <class F> void launch(dim3 blocks, int width, int, cudaStream_t, F kernel) {
  card_widest = std::max(card_widest, width);
  Barrier all(width), over(width);
  std::deque<Barrier> meet;
  std::vector<double> shared(width);
  std::vector<int> where(2 * width);
  std::vector<std::thread> threads;
  for (int first = 0; first < width; first += 32)
    meet.emplace_back(32);
  const auto lane = [&](int i) {
    card_block = &all, card_warp = &meet[i / 32], lanes = &shared[i / 32 * 32];
    places = where.data();
    for (unsigned block = 0; block < blocks.x * blocks.y * blocks.z; ++block) {
      blockIdx = dim3(block % blocks.x, block / blocks.x % blocks.y, block / blocks.x / blocks.y);
      threadIdx = dim3(i, 0, 0), gridDim = blocks, blockDim = dim3(width, 1, 1);
      met = 0;
      kernel();
      over.arrive_and_wait();
    }
  };
  for (int i = 0; i < width; ++i)
    threads.emplace_back(lane, i);
  for (auto &t : threads)
    t.join();
}
#endif
