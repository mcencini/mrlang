// ../pools.h on NVIDIA cards: a thread per voxel.

#include <cuda_runtime.h>

#include "../pools.h"

using namespace mrlang_pools;

namespace {

constexpr int WIDTH = 128; // threads per block

/// One voxel; beyond the last one, that one again.
struct Thread {
  int64_t voxel, voxels;

  __device__ __forceinline__ float read(const float *row) const {
    return row[voxel < voxels ? voxel : voxels - 1];
  }
  __device__ __forceinline__ void write(float *row, float x) const { row[voxel] = x; }
  __device__ __forceinline__ void write_held(float *row, float x) const { row[voxel] = x; }
};

template <class N, class P> __global__ void k_operators(Problem p) {
  const int64_t voxel = int64_t(blockIdx.x) * WIDTH + threadIdx.x;
  if (voxel < p.padded)
    operators<N, P>(p, Thread{voxel, p.voxels});
}

template <class N, class P> __global__ void k_gradient(Problem p) {
  const int64_t voxel = int64_t(blockIdx.x) * WIDTH + threadIdx.x;
  if (voxel < p.voxels)
    gradient<N, P>(p, Thread{voxel, p.voxels});
}

struct Run {
  const Problem &p;
  cudaStream_t stream;

  dim3 blocks() const { return dim3(static_cast<unsigned>((p.padded + WIDTH - 1) / WIDTH)); }
  int64_t outcome() const { return cudaGetLastError() == cudaSuccess ? 0 : -2; }
  template <class N, class P> int64_t operators() const {
    k_operators<N, P><<<blocks(), WIDTH, 0, stream>>>(p);
    return outcome();
  }
  template <class N, class P> int64_t gradient() const {
    k_gradient<N, P><<<blocks(), WIDTH, 0, stream>>>(p);
    return outcome();
  }
};

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_pools(const Problem *p,
                                                                            void *stream) {
  return pick<float>(*p, Run{*p, static_cast<cudaStream_t>(stream)});
}
