// ../pulse.h on NVIDIA cards: a thread per point.  As in epg_adjoint.cu every
// warp adds up its points before it writes to sums of its own, so there are no
// atomics and the same input gives the same bits.

#include <cuda_runtime.h>

#include "../pulse.h"

using namespace mrlang_pulse;

namespace {

constexpr int WIDTH = 128; // threads per block

template <class T> struct Point {
  int64_t point, slot, stride;
  bool live; // not a repetition of the last point
  double *totals;

  __device__ __forceinline__ T read(const T *row) const { return row[point]; }
  __device__ __forceinline__ Complex<T> pair(const T *row) const {
    return {row[2 * point], row[2 * point + 1]};
  }
  __device__ __forceinline__ void write(T *row, T x) const {
    if (live)
      row[point] = x;
  }
  __device__ __forceinline__ void addPair(T *row, const Complex<T> &x) const {
    if (live)
      row[2 * point] += x.re, row[2 * point + 1] += x.im;
  }
  __device__ __forceinline__ void keep(T *to, int64_t at, T x) const {
    to[at * stride + slot] = x;
  }
  __device__ __forceinline__ T kept(const T *from, int64_t at) const {
    return from[at * stride + slot];
  }
  __device__ __forceinline__ void total(int64_t at, T x) {
    x = live ? x : T(0);
    for (int apart = 16; apart > 0; apart /= 2)
      x += __shfl_xor_sync(0xffffffffu, x, apart);
    if ((threadIdx.x & 31) == 0)
      totals[at] += x;
  }
};

template <class S, class T> __global__ void k_pulse(Problem<T> p) {
  const int64_t slot = int64_t(blockIdx.x) * WIDTH + threadIdx.x;
  const int64_t numbers = p.samples * (2 * p.channels + 3);
  Point<T> env{p.first + (slot < p.count ? slot : p.count - 1), slot,
               (p.count + WIDTH - 1) / WIDTH * WIDTH, slot < p.count,
               p.totals + slot / 32 * numbers};
  forward<S, T>(p, env);
  if (p.backward)
    backward<S, T>(p, env);
}

template <class T> int64_t pick(const Problem<T> &p, cudaStream_t stream) {
  const dim3 blocks(static_cast<unsigned>((p.count + WIDTH - 1) / WIDTH));
  if (p.magnetization)
    k_pulse<Magnetization<T>, T><<<blocks, WIDTH, 0, stream>>>(p);
  else
    k_pulse<Spinor<T>, T><<<blocks, WIDTH, 0, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_pulse(const void *p,
                                                                            int32_t twice,
                                                                            void *stream) {
  const auto on = static_cast<cudaStream_t>(stream);
  return twice ? pick(*static_cast<const Problem<double> *>(p), on)
               : pick(*static_cast<const Problem<float> *>(p), on);
}
