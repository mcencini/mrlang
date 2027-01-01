// ../moments.h on NVIDIA cards, a thread for each place.

#include <cuda_runtime.h>

#include "../moments.h"

using namespace mrlang_moments;

namespace {

constexpr int WIDTH = 256; // threads of a block

__device__ __forceinline__ int64_t mine() { return int64_t(blockIdx.x) * WIDTH + threadIdx.x; }

__global__ void __launch_bounds__(WIDTH) k_draws(Draw d, uint64_t key, int32_t back) {
  const int64_t place = mine();
  if (place >= d.places())
    return;
  if (back)
    back_place(d, place);
  else
    draw_place(d, key, place);
}

// One owner per voxel throughout the group. No other thread reads or
// updates its moments. The same ordered accumulator serves both ABIs.
__device__ __forceinline__ void apply(const Sums &s, int32_t way, int64_t x) {
  if (x < s.voxels)
    add_voxel(s, way, x);
}

__device__ __forceinline__ void apply(const Group &g, int32_t lanes, int64_t x) {
  if (x < g.sums.voxels)
    for (int32_t lane = 0; lane < lanes; ++lane)
      add_voxel(g.sums, PRODUCTS, x, g.stride, lane);
}

template <class T> __global__ void __launch_bounds__(WIDTH) k_moments(T input, int32_t how) {
  apply(input, how, mine());
}

dim3 blocks(int64_t count) { return dim3(unsigned((count + WIDTH - 1) / WIDTH)); }

int64_t launched() { return cudaGetLastError() == cudaSuccess ? 0 : 1; }

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_draws(const Draw *given,
                                                                            int32_t back,
                                                                            void *queue) {
  if (!given || !valid(*given, back) || given->places() > int64_t(INT32_MAX) * WIDTH)
    return 1;
  if (!given->places())
    return 0;
  k_draws<<<blocks(given->places()), WIDTH, 0, static_cast<cudaStream_t>(queue)>>>(
      *given, key_of(*given), back);
  return launched();
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_moments(const Sums *given,
                                                                              int32_t way,
                                                                              void *queue) {
  if (!given || !valid(*given, way) || given->voxels > int64_t(INT32_MAX) * WIDTH)
    return 1;
  k_moments<<<blocks(given->voxels), WIDTH, 0, static_cast<cudaStream_t>(queue)>>>(*given, way);
  return launched();
}

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_probe_group(const Group *given, int32_t lanes, void *queue) {
  if (!given || !valid(*given, lanes) || given->sums.voxels > int64_t(INT32_MAX) * WIDTH)
    return 1;
  k_moments<<<blocks(given->sums.voxels), WIDTH, 0, static_cast<cudaStream_t>(queue)>>>(
      *given, lanes);
  return launched();
}
