// ../voxel_basis.h on NVIDIA cards: a thread for a voxel.  Its numbers wait in shared
// memory, for there are as many as the problem says; entries of the matrix are made one
// after the other, as they are used.

#include <cuda_runtime.h>

#include "../voxel_basis.h"

using namespace mrlang_voxel_basis;

namespace {

constexpr int WIDTH = 64;

template <bool FIELD, bool ADJOINT> __global__ void __launch_bounds__(WIDTH) k_voxels(Problem p) {
  __shared__ cx held[MOST][WIDTH];
  const int64_t voxel = int64_t(blockIdx.x) * WIDTH + threadIdx.x;
  if (voxel >= p.voxels)
    return;
  const int64_t place = voxel % p.places, size = p.entries();
  const int from = ADJOINT ? p.J : p.K, to = ADJOINT ? p.K : p.J, me = threadIdx.x;
  // A thread reads what it wrote itself.
  for (int i = 0; i < from; ++i)
    held[i][me] = p.x[i * p.voxels + voxel];
  Between b{};
  if (FIELD)
    b = between(p, p.field[place]);
  const float *const near = p.nodes + b.first * size;
  const auto entry = [&](int k, int j) {
    const int64_t re = int64_t(2) * k * p.J + j, im = re + p.J;
    cx d{0.f, 0.f};
    if (FIELD) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        d.x += b.h[n] * near[n * size + re];
        d.y += b.h[n] * near[n * size + im];
      }
    } else {
      for (int n = 0; n < p.count; ++n)
        d = d +
            p.weights[n * p.places + place] * cx{p.nodes[n * size + re], p.nodes[n * size + im]};
    }
    return d;
  };
  for (int i = 0; i < to; ++i) {
    cx sum{0.f, 0.f};
    for (int l = 0; l < from; ++l)
      sum = sum + (ADJOINT ? conj(entry(i, l)) : entry(l, i)) * held[l][me];
    p.y[i * p.voxels + voxel] = sum;
  }
}

template <bool FIELD> void launch(const Problem &p, cudaStream_t stream) {
  const dim3 grid(unsigned((p.voxels + WIDTH - 1) / WIDTH));
  if (p.adjoint)
    k_voxels<FIELD, true><<<grid, WIDTH, 0, stream>>>(p);
  else
    k_voxels<FIELD, false><<<grid, WIDTH, 0, stream>>>(p);
}

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_voxel_basis(const Problem *p,
                                                                                  void *queue) {
  const auto stream = static_cast<cudaStream_t>(queue);
  p->field ? launch<true>(*p, stream) : launch<false>(*p, stream);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
