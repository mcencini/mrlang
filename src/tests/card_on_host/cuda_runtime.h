// Enough of CUDA to run a hand-written module's kernels on the CPU: compiled
// by g++ with this in place of NVIDIA's header, after card_on_host.py has
// written `launch` for `<<<...>>>`. Every lane of a block is a thread: those of
// a warp meet at every shuffle, all of them at __syncthreads. Blocks run one
// after the other, so that memory they share is a static array. What this cannot show
// is the card's own arithmetic, memory order and speed.
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

#define __device__
#define __host__
#define __global__ static
#define __forceinline__ inline
#define __shared__ static

struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess = 0 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
enum { cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
inline void cudaMemcpyAsync(void *to, const void *from, size_t n, int, cudaStream_t) {
  std::memcpy(to, from, n);
}
inline void cudaMemsetAsync(void *to, int value, size_t n, cudaStream_t) {
  std::memset(to, value, n);
}
inline void cudaStreamSynchronize(cudaStream_t) {}

inline thread_local dim3 blockIdx, threadIdx, gridDim;
inline thread_local std::barrier<> *warp, *whole;
inline thread_local double *lanes;

inline void __syncthreads() { whole->arrive_and_wait(); }

template <class T> T __shfl_xor_sync(unsigned, T x, int apart) {
  const int lane = threadIdx.x & 31;
  std::memcpy(lanes + lane, &x, sizeof x);
  warp->arrive_and_wait();
  T other;
  std::memcpy(&other, lanes + (lane ^ apart), sizeof x);
  warp->arrive_and_wait();
  return other;
}

template <class F> void launch(dim3 blocks, int width, int, cudaStream_t, F kernel) {
  for (unsigned block = 0; block < blocks.x; ++block) {
    std::barrier<> all(width);
    std::deque<std::barrier<>> meet;
    std::vector<double> shared(width);
    std::vector<std::thread> threads;
    for (int first = 0; first < width; first += 32)
      meet.emplace_back(32);
    for (int i = 0; i < width; ++i)
      threads.emplace_back([&, i] {
        blockIdx = dim3(block, 0, 0), threadIdx = dim3(i, 0, 0), gridDim = blocks;
        whole = &all, warp = &meet[i / 32], lanes = &shared[i / 32 * 32];
        kernel();
      });
    for (auto &t : threads)
      t.join();
  }
}
