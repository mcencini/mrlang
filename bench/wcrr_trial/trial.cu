// Trial: WCRR's filters, a thread for a few rows and its neighbours side by side along
// x, so that a warp reads and writes whole lines of the cache; with the weights in
// constant memory or not, and the innermost loops unrolled or not.  And the gradients
// of the weights with the voxels read a few at a time.
#include "../../runtime/cuda/networks.cu"

__constant__ float TABLE[9288];
__constant__ int TAPS[4][27];

/// Row `row`, voxel `x`: four channels at a time lie side by side along x.
template <int I>
__device__ void get(const float *__restrict__ in, int64_t row, int x, int nx, float *v) {
  if constexpr (I == 2) {
    take<2>(in, row * nx + x, v);
  } else {
#pragma unroll
    for (int q = 0; q < I / 4; q++)
      take<4>(in, (row * (I / 4) + q) * nx + x, v + 4 * q);
  }
}

template <int O>
__device__ void put(float *__restrict__ out, int64_t row, int x, int nx, const float *r) {
  if constexpr (O == 2) {
    reinterpret_cast<float2 *>(out)[row * nx + x] = make_float2(r[0], r[1]);
  } else {
#pragma unroll
    for (int q = 0; q < O / 4; q++)
      reinterpret_cast<float4 *>(out)[(row * (O / 4) + q) * nx + x] =
          make_float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
  }
}

template <int I, int O, int T, bool FIXED, bool ROLLED>
__global__ void k(const float *__restrict__ in, float *__restrict__ out,
                  const float4 *__restrict__ weights, int at, int turn, int nz, int ny, int nx,
                  const float *__restrict__ settings) {
  const int64_t part = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  const int parts = (ny + T - 1) / T;
  if (part >= (int64_t)nz * nx * parts)
    return;
  const int64_t line = part / nx;
  const int x = part % nx, y = (line % parts) * T;
  const int64_t here = (line / parts) * ny + y;
  constexpr int Q = (O + 3) / 4, P = 4 * Q;
  float sum[T][P];
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int o = 0; o < P; o++)
      sum[t][o] = 0.f;
  for (int r = 0; r < 9; r++) {
    const int dz = r / 3, dx = r % 3;
    const int64_t there = here + (int64_t)dz * ny - 1;
    const bool inside = x + dx >= 1 && x + dx <= nx;
    float v[T + 2][I];
#pragma unroll
    for (int t = 0; t < T + 2; t++) {
      if (inside && y - 1 + t >= 0 && y - 1 + t < ny)
        get<I>(in, there + t, x + dx - 1, nx, v[t]);
      else
        for (int i = 0; i < I; i++)
          v[t][i] = 0.f;
    }
    auto tap = [&](int dy) {
      const int d = dz * 9 + dy * 3 + dx;
      const int w = FIXED ? at + TAPS[turn][d] * I * P : 0;
      const float4 *g = weights + d * I * Q;
#pragma unroll
      for (int i = 0; i < I; i++)
#pragma unroll
        for (int q = 0; q < Q; q++) {
          float a[4];
          if (FIXED) {
#pragma unroll
            for (int o = 0; o < 4; o++)
              a[o] = TABLE[w + i * P + 4 * q + o];
          } else {
            const float4 b = g[i * Q + q];
            a[0] = b.x, a[1] = b.y, a[2] = b.z, a[3] = b.w;
          }
#pragma unroll
          for (int o = 0; o < 4; o++)
#pragma unroll
            for (int t = 0; t < T; t++)
              sum[t][4 * q + o] = fmaf(v[t + (ROLLED ? 0 : dy)][i], a[o], sum[t][4 * q + o]);
        }
    };
    if (ROLLED) {
#pragma unroll 1
      for (int dy = 0; dy < 3; dy++) {
        tap(dy);
#pragma unroll
        for (int t = 0; t < T + 1; t++)
#pragma unroll
          for (int i = 0; i < I; i++)
            v[t][i] = v[t + 1][i];
      }
    } else {
#pragma unroll
      for (int dy = 0; dy < 3; dy++)
        tap(dy);
    }
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
    if (y + t >= ny)
      continue;
    if (settings)
      mrlang_networks::respond<O>(sum[t], settings);
    put<O>(out, here + t, x, nx, sum[t]);
  }
}

/// Every thread adds up the products of one neighbour and four channels, `T` voxels at a
/// time: they are read together, so that it waits once for them.
template <int I, int O, int T>
__global__ void k_w(const float *__restrict__ in, const float *__restrict__ back, int64_t count,
                    int ny, int nx, mrlang_networks::Turn turn, float *__restrict__ partial) {
  constexpr int Q = O / 4, G = I < 4 ? I : 4, H = I < 4 ? 1 : I / 4;
  const int tap = threadIdx.x % 27, group = threadIdx.x / 27;
  const int dz = tap / 9 - 1, dy = tap / 3 % 3 - 1, dx = tap % 3 - 1;
    const int64_t from = count * blockIdx.x / gridDim.x, to = count * (blockIdx.x + 1) / gridDim.x;
  float sum[G][O];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int o = 0; o < O; o++)
      sum[g][o] = 0.f;
  int x = from % nx, y = from / nx % ny;
  int64_t row = from / nx;
  for (int64_t here = from; here < to; here += T) {
    float a[T][G], b[T][O];
#pragma unroll
    for (int t = 0; t < T; t++) {
      int u = x + t, v = y;
      int64_t w = row;
      if (u >= nx) { // T is at most a row
        u -= nx, w++;
        v = v + 1 == ny ? 0 : v + 1;
      }
      const bool some = here + t < to && u + dx >= 0 && u + dx < nx && v + dy >= 0 && v + dy < ny;
      if (!some) {
#pragma unroll
        for (int g = 0; g < G; g++)
          a[t][g] = 0.f;
      } else if constexpr (I == 2) {
        take<2>(in, (w + (int64_t)(dz + 1) * ny + dy) * nx + u + dx, a[t]);
      } else {
        take<4>(in, ((w + (int64_t)(dz + 1) * ny + dy) * H + group) * nx + u + dx, a[t]);
      }
      if (here + t < to)
        get<O>(back, w, u, nx, b[t]);
      else
#pragma unroll
        for (int o = 0; o < O; o++)
          b[t][o] = 0.f;
    }
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int o = 0; o < O; o++)
          sum[g][o] = fmaf(a[t][g], b[t][o], sum[g][o]);
    x += T;
    if (x >= nx) {
      x -= nx, row++;
      if (++y == ny)
        y = 0;
    }
  }
  float4 *into = reinterpret_cast<float4 *>(
      partial + ((int64_t)blockIdx.x * 27 + turn.to[tap]) * I * O + group * 4 * O);
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int q = 0; q < Q; q++) {
      float4 t = into[g * Q + q];
      t.x += sum[g][4 * q], t.y += sum[g][4 * q + 1];
      t.z += sum[g][4 * q + 2], t.w += sum[g][4 * q + 3];
      into[g * Q + q] = t;
    }
}

extern "C" MRLANG_API int trial_weights(const float *table, const int *taps) {
  cudaDeviceSynchronize();
  cudaMemcpyToSymbol(TABLE, table, sizeof(TABLE), 0, cudaMemcpyDefault);
  return cudaMemcpyToSymbol(TAPS, taps, sizeof(TAPS), 0, cudaMemcpyDefault);
}

extern "C" MRLANG_API int trial(int I, int O, int T, int fixed, int rolled, const float *in,
                                float *out, const float *weights, int at, int turn, int nz,
                                int ny, int nx, const float *settings) {
  const int parts = (ny + T - 1) / T;
  const int blocks = ((int64_t)nz * nx * parts + VOXELS - 1) / VOXELS;
  const float4 *w = reinterpret_cast<const float4 *>(weights);
#define K(i, o, t, f, r)                                                                       \
  if (I == i && O == o && T == t && fixed == f && rolled == r)                                 \
    k<i, o, t, f, r><<<blocks, VOXELS>>>(in, out, w, at, turn, nz, ny, nx, settings);
#define KT(i, o, t) K(i, o, t, 1, 0) K(i, o, t, 1, 1)
#define KK(i, o) KT(i, o, 3) KT(i, o, 4) KT(i, o, 5) KT(i, o, 6) KT(i, o, 7) KT(i, o, 8)
  KK(2, 4) KK(4, 8) KK(8, 16) KK(16, 8) KK(8, 4) KK(4, 2)
  return cudaGetLastError();
}

extern "C" MRLANG_API int trial_gradient(int I, int O, int T, const float *in, const float *back,
                                         int nz, int ny, int nx, const int32_t *turn,
                                         float *partial, int rows) {
  mrlang_networks::Turn to;
  for (int i = 0; i < 27; i++)
    to.to[i] = turn[i];
#define W(i, o, t)                                                                             \
  if (I == i && O == o && T == t)                                                              \
    k_w<i, o, t><<<rows, 27 * (i < 4 ? 1 : i / 4)>>>(in, back, (int64_t)nz * ny * nx, ny, nx, to, partial);
#define WW(i, o) W(i, o, 5) W(i, o, 6) W(i, o, 7) W(i, o, 8) W(i, o, 12)
  WW(2, 4) WW(4, 8) WW(8, 16)
  return cudaGetLastError();
}
