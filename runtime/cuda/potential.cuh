// Convolutions of a learned potential (WCRR: src/mrlang/_wcrr.py) on NVIDIA cards.
//
// PyTorch's convolutions are made for many channels.  With 2 to 16 of them, what
// counts is how often the volume is read, so here:
// - the channels of a voxel are next to each other, as the real and imaginary part of
//   a complex image are, and are read four at a time;
// - the step between the filters and their adjoint is done by the last filter as it
//   writes;
// - neither padded nor turned copies are made: a neighbour outside counts as zero.

#ifndef MRLANG_CUDA_POTENTIAL_CUH
#define MRLANG_CUDA_POTENTIAL_CUH

#include <cstdint>

#include "elements.cuh"

namespace {

/* What the last filter's responses go through: `settings` is beta, the weak convexity
   and one scale per channel.  None: nothing. */
__device__ __forceinline__ float huber(float v) {
  const float a = fabsf(v);
  return a < 1.f ? .5f * v * v : a - .5f;
}

__device__ __forceinline__ float clip(float v) { return fminf(fmaxf(v, -1.f), 1.f); }

/* out[p][o] = sum over d, i of weights[d][i][o] in[p + d][i], d over 3 x 3 x 3, z first.
   Rows of `weights` are filled up to whole groups of four. */
template <int I, int O>
__global__ void filter3(const float *__restrict__ in, float *__restrict__ out,
                        const float4 *__restrict__ weights, int nz, int ny, int nx,
                        const float *__restrict__ settings, float *__restrict__ energy,
                        float share, int add) {
  const int Q = (O + 3) / 4;
  const int inside = blockIdx.x * blockDim.x + threadIdx.x;
  if (inside >= ny * nx)
    return;
  const int z = blockIdx.y, y = inside / nx, x = inside % nx;
  const int64_t here = (int64_t)z * ny * nx + inside;

  float4 sum[Q];
  for (int q = 0; q < Q; q++)
    sum[q] = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int dz = -1; dz <= 1; dz++) {
    if (z + dz < 0 || z + dz >= nz)
      continue;
    for (int dy = -1; dy <= 1; dy++) {
      if (y + dy < 0 || y + dy >= ny)
        continue;
      for (int dx = -1; dx <= 1; dx++) {
        if (x + dx < 0 || x + dx >= nx)
          continue;
        const int64_t there = here + ((int64_t)dz * ny + dy) * nx + dx;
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
    const float beta = settings[0], weak = settings[1];
    float e = 0.f;
    for (int o = 0; o < O; o++) {
      const float s = settings[2 + o], g = r[o] * s;
      e += (huber(beta * g) / beta - weak * huber(g)) / (s * s);
      r[o] = (clip(beta * g) - weak * clip(g)) / s;
    }
    if (energy)
      energy[here] = (add ? energy[here] : 0.f) + share * e;
    if (!out)
      return;
  }
  float *to = out + here * O;
  for (int o = 0; o < O; o++)
    to[o] = settings ? r[o] : (add ? to[o] : 0.f) + share * r[o];
}

} // namespace

/// One of the pairs of channels of the published network; not supported otherwise.
/// With `settings`, `share` and `add` are of the energy, else of the output.
extern "C" MRLANG_API const char *
mrlang_cuda_filter3(const float *in, float *out, const float *weights,
                    const int64_t *shape /* channels in, out, z, y, x */,
                    const float *settings, float *energy, float share, int add,
                    cudaStream_t stream) {
  const int cin = shape[0], cout = shape[1], nz = shape[2], ny = shape[3], nx = shape[4];
  const int threads = 128;
  const dim3 grid((ny * nx + threads - 1) / threads, nz);
  const float4 *w = reinterpret_cast<const float4 *>(weights);
#define MRLANG_FILTER(I, O)                                                              \
  if (cin == I && cout == O) {                                                           \
    filter3<I, O><<<grid, threads, 0, stream>>>(in, out, w, nz, ny, nx, settings,        \
                                                energy, share, add);                     \
    const cudaError_t error = cudaGetLastError();                                        \
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);                   \
  }
  MRLANG_FILTER(2, 4)
  MRLANG_FILTER(4, 8)
  MRLANG_FILTER(8, 16)
  MRLANG_FILTER(16, 8)
  MRLANG_FILTER(8, 4)
  MRLANG_FILTER(4, 2)
#undef MRLANG_FILTER
  return cudaGetErrorString(cudaErrorInvalidValue);
}

#endif
