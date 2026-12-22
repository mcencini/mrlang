// Singular-value shrinkage of image blocks on NVIDIA cards: see ../low_rank.h.
//
// One thread block per image block, its matrices in shared memory: nothing is
// allocated on the card.  The launch goes to the caller's stream, in the
// CUDA context of the calling thread (PyTorch's).

#include <cuda_runtime.h>

#define MRLANG_TEAM __device__
#include "../low_rank.h"

using namespace mrlang_low_rank;

/// The threads of a thread block.
struct Threads {
  template <class F> __device__ __forceinline__ void each(int n, F f) const {
    for (int i = threadIdx.x; i < n; i += blockDim.x)
      f(i);
  }
  template <class F> __device__ __forceinline__ void each(int n, int m, F f) const {
    for (int e = threadIdx.x; e < n * m; e += blockDim.x)
      f(e / m, e % m);
  }
  __device__ __forceinline__ void sync() const { __syncthreads(); }
  __device__ __forceinline__ bool first() const { return threadIdx.x == 0; }
};

extern __shared__ int64_t scratch[];

static size_t scratch_bytes(int k, int n) {
  return n * sizeof(int64_t) + 2 * n * n * sizeof(cx) + n / 2 * sizeof(Rotation<float>) +
         (n + 2) * sizeof(float) + sizeof(int);
}

__device__ __forceinline__ void shrink_block(const Problem &p, int64_t b, int64_t *rows,
                                             const Work<float> &w) {
  const Threads team;
  const int k = p.k, n = (k + 1) & ~1;
  const int l = int(p.by_joint ? p.voxels : p.joint);
  int64_t corner_[MAX_AXES], at;
  const int64_t *start = corner(p, b, at, corner_) ? corner_ : nullptr;
  cx *const base = p.data + at;

  team.each(k, [&](int i) { rows[i] = near(p, start, i); });
  team.sync();
  // The Gram matrix, one entry and its mirror per item.
  team.each(k * (k + 1) / 2, [&](int e) {
    int i = 0, j = e;
    while (j > i)
      j -= ++i;
    const cx *a = base + rows[i], *c = base + rows[j];
    cx sum{0.f, 0.f};
    for (int v = 0; v < l; ++v) {
      const int64_t o = far(p, start, v);
      sum = sum + a[o] * conj(c[o]);
    }
    w.G[i * n + j] = sum;
    w.G[j * n + i] = conj(sum);
  });
  team.sync();
  shrinkage(team, k, p.t, w);
  team.each(l, [&](int v) {
    cx *const column = base + far(p, start, v);
    cx x[MAX_K];
    for (int i = 0; i < k; ++i)
      x[i] = column[rows[i]];
    for (int i = 0; i < k; ++i) {
      cx sum{0.f, 0.f};
      for (int j = 0; j < k; ++j)
        sum = sum + w.G[i * n + j] * x[j];
      column[rows[i]] = sum;
    }
  });
}

__global__ void low_rank(Problem p) {
  const int n = (p.k + 1) & ~1;
  Work<float> w;
  w.G = reinterpret_cast<cx *>(scratch + n);
  w.V = w.G + n * n;
  w.R = reinterpret_cast<Rotation<float> *>(w.V + n * n);
  w.sums = reinterpret_cast<float *>(w.R + n / 2);
  w.bound = w.sums + n;
  w.more = reinterpret_cast<int *>(w.bound + 2);
  // More image blocks than one launch takes: each thread block does several.
  for (int64_t b = blockIdx.x; b < p.blocks; b += gridDim.x) {
    shrink_block(p, b, scratch, w);
    __syncthreads();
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
  int threads = p.k <= 8 ? 32 : p.k <= 16 ? 64 : 128;
  int64_t grid = p.blocks < 65535 ? p.blocks : 65535;
  dim3 blocks(static_cast<unsigned>(grid)), shape(threads);
  low_rank<<<blocks, shape, scratch_bytes(p.k, (p.k + 1) & ~1),
             static_cast<cudaStream_t>(stream)>>>(p);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
