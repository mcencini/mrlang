// Trial: WCRR's filters with the weights in constant memory, read once for a warp.
#include "../../runtime/cuda/networks.cu"
__constant__ float TABLE[9288];
__constant__ int TAPS[4][27];
template <int I, int O, int T>
__global__ void k(const float *__restrict__ in, float *__restrict__ out, int at,
                          int turn, int nz, int ny, int nx,
                          const float *__restrict__ settings, float *__restrict__ energy,
                          float share, int add) {
  const int64_t part = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  const int64_t area = (int64_t)ny * nx;
  const int parts = (nx + T - 1) / T;
  if (part >= (int64_t)nz * ny * parts) return;
  const int64_t row = part / parts;
  const int y = row % ny, x = (part % parts) * T;
  const int64_t here = row * nx + x;
  constexpr int P = (O + 3) / 4 * 4; // rows of weights are filled up
  float sum[T][O];
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int o = 0; o < O; o++) sum[t][o] = 0.f;
  for (int r = 0; r < 9; r++) {
      const int dz = r / 3 - 1, dy = r % 3 - 1;
      const int64_t there = here + (dz + 1) * area + dy * nx - 1;
      const bool inside = y + dy >= 0 && y + dy < ny;
      float v[T + 2][I];
#pragma unroll
      for (int t = 0; t < T + 2; t++) {
        if (inside && x - 1 + t >= 0 && x - 1 + t < nx) take<I>(in, there + t, v[t]);
        else for (int i = 0; i < I; i++) v[t][i] = 0.f;
      }
#pragma unroll
      for (int dx = 0; dx < 3; dx++) {
        const int w = at + TAPS[turn][r * 3 + dx] * I * P;
#pragma unroll
        for (int i = 0; i < I; i++)
#pragma unroll
          for (int o = 0; o < O; o++) {
            const float a = TABLE[w + i * P + o];
#pragma unroll
            for (int t = 0; t < T; t++) sum[t][o] = fmaf(v[t + dx][i], a, sum[t][o]);
          }
      }
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
    if (x + t >= nx) continue;
    float *q = sum[t];
    if (settings) {
      const float e = mrlang_networks::respond<O>(q, settings);
      if (energy) energy[here + t] = (add ? energy[here + t] : 0.f) + share * e;
      if (!out) continue;
    }
    float *to = out + (here + t) * O;
#pragma unroll
    for (int o = 0; o < O; o++) to[o] = settings ? q[o] : (add ? to[o] : 0.f) + share * q[o];
  }
}

extern "C" __attribute__((visibility("default"))) int trial_weights(const float *table, const int *taps) {
  cudaDeviceSynchronize();
  cudaMemcpyToSymbol(TABLE, table, sizeof(TABLE), 0, cudaMemcpyDefault);
  return cudaMemcpyToSymbol(TAPS, taps, sizeof(TAPS), 0, cudaMemcpyDefault);
}
extern "C" __attribute__((visibility("default"))) int trial(int I, int O, int T, const float *in, float *out, int at,
    int turn, int nz, int ny, int nx, const float *settings, float *energy, float share, int add) {
  const int parts = (nx + T - 1) / T, blocks = ((int64_t)nz * ny * parts + VOXELS - 1) / VOXELS;
#define K(i, o, t) if (I == i && O == o && T == t) k<i, o, t><<<blocks, VOXELS>>>(in, out, at, turn, nz, ny, nx, settings, energy, share, add);
#define KK(i, o) K(i, o, 2) K(i, o, 4) K(i, o, 8)
  KK(2, 4) KK(4, 8) KK(8, 16) KK(16, 8) KK(8, 4) KK(4, 2)
  return cudaGetLastError();
}
