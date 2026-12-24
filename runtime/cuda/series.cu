// A model's derivative seen by unknown coils, on a card: see ../series.h.
//
// On the caller's stream, in the CUDA context of the calling thread
// (PyTorch's).  Nothing is allocated.

#include <cuda_runtime.h>

#include "../series.h"

using namespace mrlang_series;

// A thread per voxel of an image: it reads the maps once for all coils.
template <class W> __global__ void k_images(Problem p, const cx *in, cx *out) {
  const int64_t count = p.frames * p.voxels;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x)
    images<1, W>(p, in, out, i / p.voxels, i % p.voxels, 1);
}

// A thread per voxel, which adds over the images.
template <class W> __global__ void k_gather(Problem p, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.voxels;
       v += int64_t(gridDim.x) * blockDim.x)
    for (int64_t t = 0; t < p.frames; ++t)
      gather<1, W>(p, in, out, t, v, 1);
}

template <class W> static void run(const Problem &p, const cx *in, cx *out, cudaStream_t stream) {
  const int threads = 256;
  const int64_t count = p.gather ? p.voxels : p.frames * p.voxels;
  const int64_t want = (count + threads - 1) / threads;
  const unsigned blocks = unsigned(want < 65535 * 16 ? want : 65535 * 16);
  if (p.gather) {
    k_gather<W><<<blocks, threads, 0, stream>>>(p, in, out);
  } else {
    k_images<W><<<blocks, threads, 0, stream>>>(p, in, out);
  }
}

// The arrays twice, as a compiled kernel takes them: a step of a solver.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_series(const cx *in, const cx *, cx *out, cx *, const Problem *p, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  p->real ? run<Half>(*p, in, out, stream) : run<cx>(*p, in, out, stream);
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}
