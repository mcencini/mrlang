// Singular-value shrinkage of image blocks on NVIDIA cards: see ../low_rank.h.
//
// One thread block per image block, its matrices in shared memory: nothing is
// allocated on the card.  The launch goes to the caller's stream, in the
// CUDA context of the calling thread (PyTorch's).

#include <cuda_runtime.h>

#define DEVICE __device__ __host__
#define BODY __device__
#define PARALLEL(i, n)                                                                             \
  for (int64_t i = threadIdx.x; i < static_cast<int64_t>(n); i += blockDim.x)
#define SYNC __syncthreads()
#define ALONE (threadIdx.x == 0)
#include "../low_rank.h"

using namespace mrlang_low_rank;

extern __shared__ int64_t scratch[];

__global__ void low_rank(Problem p) {
  const int n = (p.k + 1) & ~1;
  Work w;
  w.at = scratch;
  w.G = reinterpret_cast<cx *>(scratch + n);
  w.V = w.G + n * n;
  w.R = reinterpret_cast<Rotation *>(w.V + n * n);
  w.trace = reinterpret_cast<float *>(w.R + n / 2);
  w.flag = reinterpret_cast<int *>(w.trace + 2);
  w.to = nullptr;
  // More image blocks than one launch takes: each thread block does several.
  for (int64_t b = blockIdx.x; b < p.blocks; b += gridDim.x) {
    shrink_block(p, b, w);
    SYNC;
  }
}

extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_low_rank(void *data, int rank, const int64_t *axes, int block, float t,
                     void *stream) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, block, t))
    return why;
  if (p.blocks == 0)
    return nullptr;
  const int n = (p.k + 1) & ~1;
  size_t bytes = n * sizeof(int64_t) + 2 * n * n * sizeof(cx) + n / 2 * sizeof(Rotation) +
                 2 * sizeof(float) + sizeof(int);
  int threads = p.k <= 8 ? 32 : p.k <= 16 ? 64 : 128;
  int64_t grid = p.blocks < 65535 ? p.blocks : 65535;
  dim3 blocks(static_cast<unsigned>(grid)), shape(threads);
  low_rank<<<blocks, shape, bytes, static_cast<cudaStream_t>(stream)>>>(p);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
