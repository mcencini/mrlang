// The vector passes of ../solvers.h on NVIDIA cards, in the CUDA context of
// the calling thread (PyTorch's) and on the caller's stream.
//
// A scalar lives on the card as the partial sums of at most PARTS thread
// blocks.  The pass that needs it adds them up, so a scalar costs neither a
// launch nor a transfer of its own, and the split of a sum is fixed by the
// size alone: the same input gives the same bits.

#include <cuda_runtime.h>

#include "../solvers.h"

using namespace mrlang_solvers;

namespace {

constexpr int WIDTH = 256; // threads per block
constexpr int PARTS = 256; // thread blocks, at most

int grid(int64_t n) {
  int64_t g = (n + WIDTH - 1) / WIDTH;
  return g < 1 ? 1 : g < PARTS ? static_cast<int>(g) : PARTS;
}

__device__ __forceinline__ float ratio(double a, double b) {
  return b > 0 ? static_cast<float>(a / b) : 0.0f;
}

/// The value of a scalar, for every thread of the block.
__device__ double value(const double *parts, double *shared, int count) {
  shared[threadIdx.x] = threadIdx.x < count ? parts[threadIdx.x] : 0.0;
  for (int half = WIDTH / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half)
      shared[threadIdx.x] += shared[threadIdx.x + half];
  }
  __syncthreads();
  double v = shared[0];
  __syncthreads();
  return v;
}

/// The block's part of a sum.
__device__ void keep(double *parts, double *shared, double mine) {
  shared[threadIdx.x] = mine;
  for (int half = WIDTH / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half)
      shared[threadIdx.x] += shared[threadIdx.x + half];
  }
  if (threadIdx.x == 0)
    parts[blockIdx.x] = shared[0];
}

#define EACH(i, n)                                                                                 \
  for (int64_t i = threadIdx.x + int64_t(WIDTH) * blockIdx.x; i < n;                                \
       i += int64_t(WIDTH) * gridDim.x)

__device__ __forceinline__ double square(float2 a) {
  return double(a.x) * a.x + double(a.y) * a.y;
}

__global__ void k_combine(bool add, float f, const float2 *in, float2 *out, int64_t n) {
  EACH(i, n) {
    float2 a = in[i], b = add ? out[i] : make_float2(0, 0);
    out[i] = make_float2(b.x + f * a.x, b.y + f * a.y);
  }
}

__global__ void k_residual(const float2 *x, float2 *r, const float2 *q, float lam, int64_t n) {
  EACH(i, n) {
    float2 a = x[i], b = q[i], c = r[i];
    r[i] = make_float2(c.x - b.x - lam * a.x, c.y - b.y - lam * a.y);
  }
}

__global__ void k_start(const float2 *r, float2 *p, double *rs, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = r[i];
    p[i] = a;
    s += square(a);
  }
  keep(rs, shared, s);
}

__global__ void k_curvature(const float2 *p, float2 *q, double *pq, float lam, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = p[i], b = q[i];
    b.x += lam * a.x;
    b.y += lam * a.y;
    if (lam != 0)
      q[i] = b;
    s += double(a.x) * b.x + double(a.y) * b.y;
  }
  keep(pq, shared, s);
}

__global__ void k_reduce(float2 *r, const float2 *q, const double *rs, const double *pq,
                         double *next, int64_t n) {
  __shared__ double shared[WIDTH];
  double top = value(rs, shared, gridDim.x);
  float a = ratio(top, value(pq, shared, gridDim.x));
  double s = 0;
  EACH(i, n) {
    float2 e = q[i], v = r[i];
    v.x -= a * e.x;
    v.y -= a * e.y;
    r[i] = v;
    s += square(v);
  }
  keep(next, shared, s);
}

__global__ void k_turn(float2 *x, const float2 *r, float2 *p, const double *rs, const double *pq,
                       const double *next, bool last, int64_t n) {
  __shared__ double shared[WIDTH];
  double old = value(rs, shared, gridDim.x);
  float a = ratio(old, value(pq, shared, gridDim.x));
  float b = last ? 0.0f : ratio(value(next, shared, gridDim.x), old);
  EACH(i, n) {
    float2 d = p[i], u = x[i];
    x[i] = make_float2(u.x + a * d.x, u.y + a * d.y);
    if (!last) {
      float2 v = r[i];
      p[i] = make_float2(v.x + b * d.x, v.y + b * d.y);
    }
  }
}

/// Transfers of a scalar to the host so far: each one makes the card wait.
int64_t reads = 0;

struct Cuda {
  double *rs, *next, *pq; // on the card, PARTS each
  cudaStream_t stream;
  int parts;

  dim3 blocks(int64_t n) const { return dim3(static_cast<unsigned>(grid(n))); }
  static float2 *c(void *p) { return static_cast<float2 *>(p); }

  void combine(bool add, double f, void *in, void *out, int64_t n) {
    k_combine<<<blocks(n), WIDTH, 0, stream>>>(add, float(f), c(in), c(out), n);
  }
  void residual(void *x, void *r, void *q, double lam, int64_t n) {
    k_residual<<<blocks(n), WIDTH, 0, stream>>>(c(x), c(r), c(q), float(lam), n);
  }
  void start(void *r, void *p, int64_t n) {
    k_start<<<blocks(n), WIDTH, 0, stream>>>(c(r), c(p), rs, n);
  }
  void curvature(void *p, void *q, double lam, int64_t n) {
    k_curvature<<<blocks(n), WIDTH, 0, stream>>>(c(p), c(q), pq, float(lam), n);
  }
  void reduce(void *r, void *q, int64_t n) {
    k_reduce<<<blocks(n), WIDTH, 0, stream>>>(c(r), c(q), rs, pq, next, n);
  }
  double residual_norm2() {
    double host[PARTS], s = 0;
    ++reads;
    cudaMemcpyAsync(host, next, parts * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int i = 0; i < parts; ++i)
      s += host[i];
    return s;
  }
  void turn(void *x, void *r, void *p, bool last, int64_t n) {
    k_turn<<<blocks(n), WIDTH, 0, stream>>>(c(x), c(r), c(p), rs, pq, next, last, n);
    double *t = rs;
    rs = next;
    next = t;
  }
};

} // namespace

/// `scalars`: room for 3 x 256 doubles on the card.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_cg(const Program *A, int64_t n, int started, double lam, double stop, int64_t iters,
               int64_t check, void *scalars, void *stream) {
  double *s = static_cast<double *>(scalars);
  Cuda v{s, s + PARTS, s + 2 * PARTS, static_cast<cudaStream_t>(stream), grid(n)};
  int64_t done = cg(v, *A, n, started, lam, stop, iters, check);
  return cudaGetLastError() == cudaSuccess ? done : -2;
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_solver_reads(void) {
  return reads;
}
