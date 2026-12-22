// ../expm.h on NVIDIA cards: a thread per matrix.

#include <cuda_runtime.h>

#include "../expm.h"

using namespace mrlang_expm;

namespace {

constexpr int WIDTH = 128; // threads per block

struct Thread {
  int64_t matrix;

  __device__ __forceinline__ int64_t place(const Problem &p, int part, int entry) const {
    return (part * p.count + matrix) * (p.n * p.n * (1 + p.complex)) + entry;
  }
  __device__ __forceinline__ double read(const Problem &p, int part, int entry) const {
    return p.in[place(p, part, entry)];
  }
  __device__ __forceinline__ void write(const Problem &p, int part, int entry, double v) const {
    p.out[place(p, part, entry)] = v;
  }
  __device__ __forceinline__ double largest(const double *row, int n) const {
    double sum = 0.0;
    for (int j = 0; j < n; ++j)
      sum += fabs(row[j]);
    return sum;
  }
};

template <class N, int n, bool COMPLEX> __global__ void k_expm(Problem p) {
  const int64_t matrix = int64_t(blockIdx.x) * WIDTH + threadIdx.x;
  if (matrix < p.count)
    one<N, n, COMPLEX>(p, Thread{matrix});
}

template <class N, int n, bool COMPLEX> struct Run {
  static int64_t run(const Problem &p, cudaStream_t stream) {
    const dim3 blocks(static_cast<unsigned>((p.count + WIDTH - 1) / WIDTH));
    k_expm<N, n, COMPLEX><<<blocks, WIDTH, 0, stream>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
  }
};

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_expm(const Problem *p,
                                                                           void *stream) {
  return pick<double, Run>(*p, static_cast<cudaStream_t>(stream));
}
