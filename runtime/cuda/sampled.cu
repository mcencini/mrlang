// Samples on the grid, gathered and scattered on a card: see ../sampled.h.
//
// One thread per element written, on the caller's stream, in the CUDA
// context of the calling thread (PyTorch's).  Nothing is allocated.

#include <cuda_runtime.h>

#include "../sampled.h"

using namespace mrlang_sampled;

__global__ void k_gather(Problem p, int64_t count) {
  const int64_t E = p.frames * p.shots;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    const int64_t x = i % p.readout, e = (i / p.readout) % E, c = i / (p.readout * E);
    p.out[i] = gather(p, c, e, x);
  }
}

__global__ void k_scatter(Problem p, int64_t count) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    const int64_t x = i % p.readout, u = (i / p.readout) % p.U;
    const int64_t r = (i / (p.readout * p.U)) % p.coefficients;
    const int64_t c = i / (p.readout * p.U * p.coefficients);
    p.out[((c * p.coefficients + r) * p.places + p.reached[u]) * p.readout + x] =
        scatter(p, c, r, u, x);
  }
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_sampled(const Problem *given,
                                                                              void *queue) {
  const Problem p = *given;
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  const int threads = 256;
  auto blocks = [&](int64_t count) {
    const int64_t want = (count + threads - 1) / threads;
    return unsigned(want < 65535 * 16 ? (want > 0 ? want : 1) : 65535 * 16);
  };
  if (!p.adjoint) {
    const int64_t count = p.coils * p.frames * p.shots * p.readout;
    k_gather<<<blocks(count), threads, 0, stream>>>(p, count);
  } else {
    const size_t bytes = sizeof(cx) * size_t(p.coils * p.coefficients * p.places * p.readout);
    if (cudaSuccess != cudaMemsetAsync(p.out, 0, bytes, stream))
      return 1;
    const int64_t count = p.coils * p.coefficients * p.U * p.readout;
    if (count > 0)
      k_scatter<<<blocks(count), threads, 0, stream>>>(p, count);
  }
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}


/// A solver step uses the same stream for clearing and scattering.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_sampled_step(const cx *in, const cx *, cx *out, cx *, const Problem *given,
                         void *queue) {
  Problem p = *given;
  p.in = in;
  p.out = out;
  return mrlang_cuda_sampled(&p, queue);
}

__global__ void k_gram(GramProblem p, int64_t count) {
  for (int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; n < count;
       n += int64_t(gridDim.x) * blockDim.x) {
    const int64_t x = n % p.readout, u = (n / p.readout) % p.U;
    const int64_t pair = n / (p.readout * p.U);
    if (p.wide)
      gram<int64_t>(p, pair, u, x);
    else
      gram<int32_t>(p, pair, u, x);
  }
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_sampled_gram(
    const GramProblem *given, void *queue) {
  const GramProblem p = *given;
  const int64_t pairs = p.coefficients * (p.coefficients + 1) / 2;
  const int64_t count = pairs * p.U * p.readout;
  if (!count)
    return 0;
  const int threads = 256;
  const int64_t want = (count + threads - 1) / threads;
  const unsigned blocks = unsigned(want < 65535 * 16 ? want : 65535 * 16);
  k_gram<<<blocks, threads, 0, static_cast<cudaStream_t>(queue)>>>(p, count);
  return cudaSuccess == cudaGetLastError() ? 0 : 1;
}
