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

/// Voxels along x that a thread does together.  A weight is the same for all voxels, and
/// reading it, 16 bytes at a time from the cache, takes four times as long as the four
/// products it is for: so it is read once for these.  They share neighbours too.
constexpr int TOGETHER = 4;

/// The `I` channels of a voxel.
template <int I> __device__ void take(const float *__restrict__ in, int64_t voxel, float *v) {
  if constexpr (I == 2) {
    const float2 t = reinterpret_cast<const float2 *>(in)[voxel];
    v[0] = t.x, v[1] = t.y;
  } else {
    for (int i = 0; i < I / 4; i++) {
      const float4 t = reinterpret_cast<const float4 *>(in)[voxel * (I / 4) + i];
      v[4 * i] = t.x, v[4 * i + 1] = t.y;
      v[4 * i + 2] = t.z, v[4 * i + 3] = t.w;
    }
  }
}

template <int I, int O>
__global__ void k_filter3(const float *__restrict__ in, float *__restrict__ out,
                          const float4 *__restrict__ weights, int nz, int ny, int nx,
                          const float *__restrict__ settings, float *__restrict__ energy,
                          float share, int add) {
  constexpr int Q = (O + 3) / 4, T = TOGETHER;
  const int64_t part = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  const int64_t area = (int64_t)ny * nx;
  const int parts = (nx + T - 1) / T;
  if (part >= (int64_t)nz * ny * parts)
    return;
  const int64_t row = part / parts;
  const int y = row % ny, x = (part % parts) * T;
  const int64_t here = row * nx + x;

  float4 sum[T][Q];
  for (int t = 0; t < T; t++)
    for (int q = 0; q < Q; q++)
      sum[t][q] = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      if (y + dy < 0 || y + dy >= ny)
        continue;
      const int64_t there = here + (dz + 1) * area + dy * nx - 1;
      float v[T + 2][I];
#pragma unroll
      for (int t = 0; t < T + 2; t++) {
        if (x - 1 + t >= 0 && x - 1 + t < nx)
          take<I>(in, there + t, v[t]);
        else
          for (int i = 0; i < I; i++)
            v[t][i] = 0.f;
      }
      const float4 *w = weights + ((dz + 1) * 9 + (dy + 1) * 3) * I * Q;
// All of it, or the neighbours go to the stack to be indexed.
#pragma unroll
      for (int dx = 0; dx < 3; dx++)
#pragma unroll
        for (int i = 0; i < I; i++)
#pragma unroll
          for (int q = 0; q < Q; q++) {
            const float4 a = w[(dx * I + i) * Q + q];
#pragma unroll
            for (int t = 0; t < T; t++) {
              const float b = v[t + dx][i];
              sum[t][q].x = fmaf(b, a.x, sum[t][q].x);
              sum[t][q].y = fmaf(b, a.y, sum[t][q].y);
              sum[t][q].z = fmaf(b, a.z, sum[t][q].z);
              sum[t][q].w = fmaf(b, a.w, sum[t][q].w);
            }
          }
    }
  }

#pragma unroll
  for (int t = 0; t < T; t++) {
    if (x + t >= nx)
      continue;
    float r[4 * Q];
    for (int q = 0; q < Q; q++) {
      r[4 * q] = sum[t][q].x, r[4 * q + 1] = sum[t][q].y;
      r[4 * q + 2] = sum[t][q].z, r[4 * q + 3] = sum[t][q].w;
    }
    if (settings) {
      const float e = mrlang_networks::respond<O>(r, settings);
      if (energy)
        energy[here + t] = (add ? energy[here + t] : 0.f) + share * e;
      if (!out)
        continue;
    }
    float *to = out + (here + t) * O;
#pragma unroll
    for (int o = 0; o < O; o++)
      to[o] = settings ? r[o] : (add ? to[o] : 0.f) + share * r[o];
  }
}

/// Every thread adds up the products of one neighbour and four channels of `in` with all
/// channels of `back`, over the voxels of the block.
template <int I, int O>
__global__ void k_weights3(const float *__restrict__ in, const float *__restrict__ back,
                           int64_t count, int ny, int nx, mrlang_networks::Turn turn,
                           float *__restrict__ partial) {
  constexpr int Q = O / 4, G = I < 4 ? I : 4;
  const int tap = threadIdx.x % 27, group = threadIdx.x / 27;
  const int dz = tap / 9 - 1, dy = tap / 3 % 3 - 1, dx = tap % 3 - 1;
  const int64_t area = (int64_t)ny * nx, off = (dz + 1) * area + dy * nx + dx;
  const int64_t from = count * blockIdx.x / gridDim.x;
  const int64_t to = count * (blockIdx.x + 1) / gridDim.x;
  int x = from % nx, y = from / nx % ny;

  float4 sum[G][Q];
  for (int g = 0; g < G; g++)
    for (int q = 0; q < Q; q++)
      sum[g][q] = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int64_t here = from; here < to; here++) {
    if (x + dx >= 0 && x + dx < nx && y + dy >= 0 && y + dy < ny) {
      float a[4];
      if (I == 2) {
        const float2 t = reinterpret_cast<const float2 *>(in)[here + off];
        a[0] = t.x, a[1] = t.y;
      } else {
        const float4 t =
            reinterpret_cast<const float4 *>(in)[(here + off) * (I / 4) + group];
        a[0] = t.x, a[1] = t.y, a[2] = t.z, a[3] = t.w;
      }
      for (int q = 0; q < Q; q++) {
        const float4 b = reinterpret_cast<const float4 *>(back)[here * Q + q];
        for (int g = 0; g < G; g++) {
          sum[g][q].x = fmaf(a[g], b.x, sum[g][q].x);
          sum[g][q].y = fmaf(a[g], b.y, sum[g][q].y);
          sum[g][q].z = fmaf(a[g], b.z, sum[g][q].z);
          sum[g][q].w = fmaf(a[g], b.w, sum[g][q].w);
        }
      }
    }
    if (++x == nx) {
      x = 0;
      if (++y == ny)
        y = 0;
    }
  }

  float4 *row = reinterpret_cast<float4 *>(
      partial + ((int64_t)blockIdx.x * 27 + turn.to[tap]) * I * O + group * 4 * O);
  for (int g = 0; g < G; g++)
    for (int q = 0; q < Q; q++) {
      float4 t = row[g * Q + q];
      t.x += sum[g][q].x, t.y += sum[g][q].y, t.z += sum[g][q].z, t.w += sum[g][q].w;
      row[g * Q + q] = t;
    }
}

struct Weights3 {
  const float *in, *back;
  int64_t count;
  int ny, nx;
  mrlang_networks::Turn turn;
  float *partial;
  int rows;
  cudaStream_t stream;

  template <int I, int O> void run() const {
    if constexpr (I < O) { // the adjoint filters have the same weights
      const int width = 27 * (I < 4 ? 1 : I / 4);
      k_weights3<I, O><<<rows, width, 0, stream>>>(in, back, count, ny, nx, turn, partial);
    }
  }
};

/// One row of partial sums per thread.
template <int O>
__global__ void k_bend(float *__restrict__ u, float *__restrict__ v, int64_t count,
                       const float *__restrict__ settings, float energy, float share,
                       float *__restrict__ partial) {
  constexpr int Q = O / 4;
  const int64_t row = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  float known[O + 2], sums[O + 2];
  for (int i = 0; i < O + 2; i++)
    known[i] = settings[i];
  for (int i = 0; i < O + 2; i++)
    sums[i] = partial[row * (O + 2) + i];
  for (int64_t here = row; here < count; here += (int64_t)gridDim.x * VOXELS) {
    float4 a[Q], b[Q];
    for (int q = 0; q < Q; q++) {
      a[q] = reinterpret_cast<const float4 *>(u)[here * Q + q];
      if (v)
        b[q] = reinterpret_cast<const float4 *>(v)[here * Q + q];
    }
    mrlang_networks::bend<O>(&a[0].x, v ? &b[0].x : nullptr, known, energy, share, sums);
    for (int q = 0; q < Q; q++) {
      reinterpret_cast<float4 *>(u)[here * Q + q] = a[q];
      if (v)
        reinterpret_cast<float4 *>(v)[here * Q + q] = b[q];
    }
  }
  for (int i = 0; i < O + 2; i++)
    partial[row * (O + 2) + i] = sums[i];
}

template <int O>
__global__ void k_turn_on(float4 *__restrict__ u, const float4 *__restrict__ v, int64_t count,
                          const float *__restrict__ settings) {
  constexpr int Q = O / 4;
  const int64_t here = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  if (here >= count)
    return;
  float4 a[Q], b[Q];
  for (int q = 0; q < Q; q++)
    a[q] = u[here * Q + q], b[q] = v[here * Q + q];
  mrlang_networks::turn_on<O>(&a[0].x, &b[0].x, settings);
  for (int q = 0; q < Q; q++)
    u[here * Q + q] = a[q];
}

const char *launched() {
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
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
  const int parts = (nx + TOGETHER - 1) / TOGETHER;
  const int blocks = ((int64_t)nz * ny * parts + VOXELS - 1) / VOXELS;
  const float4 *w = reinterpret_cast<const float4 *>(weights);
  const Filter3 launch3{in, out, w, nz, ny, nx, settings, energy, share, add, blocks, stream};
  if (mrlang_networks::filter_of(cin, cout, launch3))
    return launched();
  return cudaGetErrorString(cudaErrorInvalidValue);
}

/// The gradient of the weights of a filter, `rows` of partial sums, a block each.  `in`
/// is what entered the filter, as above, and `back` the derivative of what left it.
extern "C" MRLANG_API const char *
mrlang_cuda_weights3(const float *in, const float *back,
                     const int64_t *shape /* channels in, out; z of back, y, x */,
                     const int32_t *turn, float *partial, int rows, cudaStream_t stream) {
  mrlang_networks::Turn to;
  for (int i = 0; i < 27; i++)
    to.to[i] = turn[i];
  const int ny = shape[3], nx = shape[4];
  const Weights3 step{in, back, shape[2] * ny * nx, ny, nx, to, partial, rows, stream};
  if (shape[0] < shape[1] && mrlang_networks::filter_of(shape[0], shape[1], step))
    return launched();
  return cudaGetErrorString(cudaErrorInvalidValue);
}

/// `bend` for `count` voxels of 16 channels; `rows` is a multiple of the block's 128.
extern "C" MRLANG_API const char *mrlang_cuda_bend_and_sum(float *u, float *v, int64_t count,
                                                   const float *settings, float energy,
                                                   float share, float *partial, int rows,
                                                   cudaStream_t stream) {
  if (rows % VOXELS)
    return cudaGetErrorString(cudaErrorInvalidValue);
  k_bend<16><<<rows / VOXELS, VOXELS, 0, stream>>>(u, v, count, settings, energy, share, partial);
  return launched();
}

/// `turn_on` for `count` voxels of 16 channels.
extern "C" MRLANG_API const char *mrlang_cuda_turn_on(float *u, const float *v, int64_t count,
                                                      const float *settings,
                                                      cudaStream_t stream) {
  const int blocks = (count + VOXELS - 1) / VOXELS;
  k_turn_on<16><<<blocks, VOXELS, 0, stream>>>(
      reinterpret_cast<float4 *>(u), reinterpret_cast<const float4 *>(v), count, settings);
  return launched();
}

#endif
