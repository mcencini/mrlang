// Convolutions of a learned potential on NVIDIA cards: see ../potential.h.  Channels
// are read four at a time.

#ifndef MRLANG_CUDA_POTENTIAL_CUH
#define MRLANG_CUDA_POTENTIAL_CUH

#include <cstdint>

#include <cuda_runtime.h>

#include "../potential.h"

#define MRLANG_API __attribute__((visibility("default")))

namespace {

constexpr int VOXELS = 128; // a block does

template <int I, int O>
__global__ void k_filter3(const float *__restrict__ in, float *__restrict__ out,
                          const float4 *__restrict__ weights, int nz, int ny, int nx,
                          const float *__restrict__ settings, float *__restrict__ energy,
                          float share, int add) {
  const int Q = (O + 3) / 4;
  const int64_t here = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  const int64_t area = (int64_t)ny * nx;
  if (here >= nz * area)
    return;
  const int inside = here % area, y = inside / nx, x = inside % nx;

  float4 sum[Q];
  for (int q = 0; q < Q; q++)
    sum[q] = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      if (y + dy < 0 || y + dy >= ny)
        continue;
      for (int dx = -1; dx <= 1; dx++) {
        if (x + dx < 0 || x + dx >= nx)
          continue;
        const int64_t there = here + (dz + 1) * area + dy * nx + dx;
        const float4 *w = weights + ((dz + 1) * 9 + (dy + 1) * 3 + dx + 1) * I * Q;
        float v[I];
        if (I == 2) {
          const float2 t = reinterpret_cast<const float2 *>(in)[there];
          v[0] = t.x, v[1] = t.y;
        } else {
          for (int i = 0; i < I / 4; i++) {
            const float4 t = reinterpret_cast<const float4 *>(in)[there * (I / 4) + i];
            v[4 * i] = t.x, v[4 * i + 1] = t.y;
            v[4 * i + 2] = t.z, v[4 * i + 3] = t.w;
          }
        }
        for (int i = 0; i < I; i++)
          for (int q = 0; q < Q; q++) {
            const float4 a = w[i * Q + q];
            sum[q].x = fmaf(v[i], a.x, sum[q].x);
            sum[q].y = fmaf(v[i], a.y, sum[q].y);
            sum[q].z = fmaf(v[i], a.z, sum[q].z);
            sum[q].w = fmaf(v[i], a.w, sum[q].w);
          }
      }
    }
  }

  float r[4 * Q];
  for (int q = 0; q < Q; q++) {
    r[4 * q] = sum[q].x, r[4 * q + 1] = sum[q].y;
    r[4 * q + 2] = sum[q].z, r[4 * q + 3] = sum[q].w;
  }
  if (settings) {
    const float e = mrlang_networks::respond<O>(r, settings);
    if (energy)
      energy[here] = (add ? energy[here] : 0.f) + share * e;
    if (!out)
      return;
  }
  float *to = out + here * O;
  for (int o = 0; o < O; o++)
    to[o] = settings ? r[o] : (add ? to[o] : 0.f) + share * r[o];
}

struct Filter3 {
  const float *in;
  float *out;
  const float4 *w;
  int nz, ny, nx;
  const float *settings;
  float *energy;
  float share;
  int add, blocks;
  cudaStream_t stream;

  template <int I, int O> void run() const {
    k_filter3<I, O><<<blocks, VOXELS, 0, stream>>>(in, out, w, nz, ny, nx, settings, energy,
                                                   share, add);
  }
};

} // namespace

/// One of the pairs of channels of the published network; not supported otherwise.
/// With `settings`, `share` and `add` are of the energy, else of the output.
extern "C" MRLANG_API const char *
mrlang_cuda_filter3(const float *in, float *out, const float *weights,
                    const int64_t *shape /* channels in, out; z of out, y, x */,
                    const float *settings, float *energy, float share, int add,
                    cudaStream_t stream) {
  const int cin = shape[0], cout = shape[1], nz = shape[2], ny = shape[3], nx = shape[4];
  const int blocks = ((int64_t)nz * ny * nx + VOXELS - 1) / VOXELS;
  const float4 *w = reinterpret_cast<const float4 *>(weights);
  const Filter3 launch3{in, out, w, nz, ny, nx, settings, energy, share, add, blocks, stream};
  if (mrlang_networks::filter_of(cin, cout, launch3)) {
    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
  }
  return cudaGetErrorString(cudaErrorInvalidValue);
}

#endif
