// Images of few samples, and the systems within a voxel, on a card: see ../series.h.
//
// On the caller's stream, in the CUDA context of the calling thread
// (PyTorch's).  Nothing is allocated.

#include <cuda_runtime.h>

#include "lines/spokes.cuh"

using namespace mrlang_series;

// Images of few samples seen by known coils, there or back.  With a model in the place of
// the images the compiler writes the entry (EmitSpokes.cpp).
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_samples(const cx *in, const cx *, cx *out, cx *, const Samples *given, void *queue) {
  const Samples &q = *given;
  if (!q.S)
    return 1;
  switch (rows_of(q, Seen::HELD)) {
  case 0:
    return spoked<16>(q, Seen(), in, out, queue);
  case 1:
    return spoked<8>(q, Seen(), in, out, queue);
  case 2:
    return spoked<4>(q, Seen(), in, out, queue);
  case 3:
    return spoked<2>(q, Seen(), in, out, queue);
  case 4:
    return spoked<1>(q, Seen(), in, out, queue);
  }
  return 1;
}

// What a system couples within a voxel (Within), a thread each.
template <int P> __global__ void k_factor(Within q, const float *in, Half *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.voxels; v += int64_t(gridDim.x) * blockDim.x)
    factor<P>(q, in, out, v);
}
template <int P> __global__ void k_within(Within q, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.voxels; v += int64_t(gridDim.x) * blockDim.x)
    within<P>(q, in, out, v);
}
template <int P> __global__ void k_halfway(Within q, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.voxels; v += int64_t(gridDim.x) * blockDim.x)
    halfway<P>(q, in, out, v);
}
__global__ void k_behind(Within q, int64_t count, const cx *in, cx *out) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x)
    behind(q, in, out, i);
}

static unsigned blocks_of(int64_t count) {
  const int64_t want = (count + 255) / 256;
  return unsigned(want < 65535 * 16 ? want : 65535 * 16);
}

/// act(q, in, out, stream), of one of these for each number that `count` may be; false
/// where it is not compiled.
template <template <int> class Act, int P = 1, class... Args> static bool of_voxels(int count, const Args &...args) {
  if constexpr (P > MOST)
    return false;
  else
    return count == P ? (Act<P>::run(args...), true) : of_voxels<Act, P + 1>(count, args...);
}

template <int P> struct Factor {
  static void run(const Within &q, const float *in, Half *out, cudaStream_t stream) {
    k_factor<P><<<blocks_of(q.voxels), 256, 0, stream>>>(q, in, out);
  }
};
template <int P> struct Divided {
  static void run(const Within &q, const cx *in, cx *out, cudaStream_t stream) {
    if (q.part)
      k_halfway<P><<<blocks_of(q.voxels), 256, 0, stream>>>(q, in, out);
    else
      k_within<P><<<blocks_of(q.voxels), 256, 0, stream>>>(q, in, out);
  }
};

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_factor(const float *in, const cx *, Half *out, cx *, const Within *q, void *queue) {
  if (!of_voxels<Factor>(q->count, *q, in, out, static_cast<cudaStream_t>(queue)))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_within(const cx *in, const cx *, cx *out, cx *, const Within *q, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  const int64_t maps = q->maps * q->voxels, rest = q->pages * q->voxels - maps;
  if (rest > 0 && q->part != BACK)
    k_behind<<<blocks_of(rest), 256, 0, stream>>>(*q, rest, in + maps, out + maps);
  if (!of_voxels<Divided>(q->count, *q, in, out, stream))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}
