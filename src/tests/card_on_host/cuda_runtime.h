// Enough of CUDA to run a hand-written module's kernels on the CPU: compiled
// by g++ with this in place of NVIDIA's header, after card_on_host.py has
// written `launch` for `<<<...>>>`. The 32 lanes of a warp are threads that
// meet at every shuffle; warps run one after the other. What this cannot show
// is the card's own arithmetic, memory order and speed.
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#define __device__
#define __host__
#define __global__ static
#define __forceinline__ inline

struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess = 0 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }

inline thread_local dim3 blockIdx, threadIdx;
inline thread_local std::barrier<> *warp;
inline thread_local double *lanes;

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
  for (unsigned block = 0; block < blocks.x; ++block)
    for (int first = 0; first < width; first += 32) {
      std::barrier<> meet(32);
      double shared[32];
      std::vector<std::thread> threads;
      for (int lane = 0; lane < 32; ++lane)
        threads.emplace_back([&, lane] {
          blockIdx = dim3(block, 0, 0), threadIdx = dim3(first + lane, 0, 0);
          warp = &meet, lanes = shared;
          kernel();
        });
      for (auto &t : threads)
        t.join();
    }
}
