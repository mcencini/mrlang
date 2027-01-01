// Convolutions of a learned potential on NVIDIA cards: see ../potential.h.
// Channels are read four at a time.

#ifndef MRLANG_CUDA_POTENTIAL_CUH
#define MRLANG_CUDA_POTENTIAL_CUH

#include <cstdint>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>

#include "../potential.h"

#define MRLANG_API __attribute__((visibility("default")))

namespace {

constexpr int VOXELS = 128; // a block does

/// The filters of one network, all steps after each other as _wcrr.py makes
/// them, and where the weight of a tap is found in each of the turns.  In
/// constant memory a weight is read once for a warp.  Read from the cache, 16
/// bytes for every thread, it took as long as the four products it was for.
__constant__ float FILTERS[27 * 2 * (2 * 4 + 4 * 8 + 8 * 16) + 27 * 4 * 2];
__constant__ int TAPS[4][27];

/// Rows that a thread does together: they share neighbours, and a weight is
/// there for all.  The threads of a warp are side by side along x, so that they
/// read and write whole lines of the cache.  As timed on an A40, 16 planes of
/// 256^2:
///
///   channels     2, 4   4, 8   8, 16   16, 8   8, 4   4, 2
///   before, ms   0.08   0.37   1.04    0.86    0.32   0.09
///   now          0.06   0.15   0.57    0.64    0.21   0.09
template <int I, int O>
constexpr int ROWS = I == 2    ? 7
                     : I == 4  ? (O == 8 ? 6 : 4)
                     : I == 16 ? 7
                     : O == 16 ? 5
                               : 8;

/// The `I` channels of a voxel.
template <int I>
__device__ void take(const float *__restrict__ in, int64_t voxel, float *v) {
  if constexpr (I == 2) {
    const float2 t = reinterpret_cast<const float2 *>(in)[voxel];
    v[0] = t.x, v[1] = t.y;
  } else {
    for (int i = 0; i < I / 4; i++) {
      const float4 t =
          reinterpret_cast<const float4 *>(in)[voxel * (I / 4) + i];
      v[4 * i] = t.x, v[4 * i + 1] = t.y;
      v[4 * i + 2] = t.z, v[4 * i + 3] = t.w;
    }
  }
}

template <int O>
__device__ void put(float *__restrict__ out, int64_t voxel, const float *v) {
  if constexpr (O == 2) {
    reinterpret_cast<float2 *>(out)[voxel] = make_float2(v[0], v[1]);
  } else {
#pragma unroll
    for (int q = 0; q < O / 4; q++)
      reinterpret_cast<float4 *>(out)[voxel * (O / 4) + q] =
          make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
  }
}

/// The filter that begins at `at` in FILTERS, in orientation `turn`.
template <int I, int O>
__global__ void k_filter3(const float *__restrict__ in, float *__restrict__ out,
                          int at, int turn, int nz, int ny, int nx,
                          const float *__restrict__ settings,
                          float *__restrict__ energy, float share, int add) {
  constexpr int T = ROWS<I, O>,
                P = (O + 3) / 4 * 4; // weights are filled up to fours
  const int64_t part = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  const int64_t area = (int64_t)ny * nx;
  const int parts = (ny + T - 1) / T;
  if (part >= (int64_t)nz * nx * parts)
    return;
  const int64_t line = part / nx;
  const int x = part % nx, y = (line % parts) * T;
  const int64_t here = (line / parts) * area + (int64_t)y * nx + x;

  float sum[T][O];
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int o = 0; o < O; o++)
      sum[t][o] = 0.f;

  for (int side = 0; side < 9; side++) {
    const int dz = side / 3, dx = side % 3;
    const int64_t there = here + dz * area - nx + dx - 1;
    const bool inside = x + dx >= 1 && x + dx <= nx;
    float v[T + 2][I];
#pragma unroll
    for (int t = 0; t < T + 2; t++) {
      if (inside && y - 1 + t >= 0 && y - 1 + t < ny)
        take<I>(in, there + t * (int64_t)nx, v[t]);
      else
        for (int i = 0; i < I; i++)
          v[t][i] = 0.f;
    }
// All of it, or the neighbours go to the stack to be indexed.
#pragma unroll
    for (int dy = 0; dy < 3; dy++) {
      const int w = at + TAPS[turn][dz * 9 + dy * 3 + dx] * I * P;
#pragma unroll
      for (int i = 0; i < I; i++)
#pragma unroll
        for (int o = 0; o < O; o++) {
          const float a = FILTERS[w + i * P + o];
#pragma unroll
          for (int t = 0; t < T; t++)
            sum[t][o] = fmaf(v[t + dy][i], a, sum[t][o]);
        }
    }
  }

#pragma unroll
  for (int t = 0; t < T; t++) {
    if (y + t >= ny)
      continue;
    const int64_t to = here + t * (int64_t)nx;
    float *r = sum[t];
    if (settings) {
      const float e = mrlang_networks::respond<O>(r, settings);
      if (energy)
        energy[to] = (add ? energy[to] : 0.f) + share * e;
      if (!out)
        continue;
    } else {
      float before[O];
      if (add)
        take<O>(out, to, before);
#pragma unroll
      for (int o = 0; o < O; o++)
        r[o] = share * r[o] + (add ? before[o] : 0.f);
    }
    put<O>(out, to, r);
  }
}

/// Every thread adds up the products of one neighbour and four channels of `in`
/// with all channels of `back`, over the voxels of the block, eight at a time:
/// they are read together, so it waits once for them.  (A40, 16 planes of
/// 256^2, all three filters: 2.75 ms one at a time with 512 blocks, 1.33 so
/// with 1024.  With four the compiler reads one after the other again, to need
/// fewer registers.)
template <int I, int O>
__global__ void k_weights3(const float *__restrict__ in,
                           const float *__restrict__ back, int64_t count,
                           int ny, int nx, mrlang_networks::Turn turn,
                           float *__restrict__ partial) {
  constexpr int G = I < 4 ? I : 4, H = I < 4 ? 1 : I / 4, T = 8;
  const int tap = threadIdx.x % 27, group = threadIdx.x / 27;
  const int dz = tap / 9 - 1, dy = tap / 3 % 3 - 1, dx = tap % 3 - 1;
  const int64_t area = (int64_t)ny * nx, off = (dz + 1) * area + dy * nx + dx;
  const int64_t from = count * blockIdx.x / gridDim.x;
  const int64_t to = count * (blockIdx.x + 1) / gridDim.x;

  float sum[G][O];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int o = 0; o < O; o++)
      sum[g][o] = 0.f;

  int x = from % nx, y = from / nx % ny;
  for (int64_t here = from; here < to; here += T) {
    float a[T][G], b[T][O];
#pragma unroll
    for (int t = 0; t < T; t++) {
      int u = x + t, v = y;
      while (u >= nx)
        u -= nx, v = v + 1 == ny ? 0 : v + 1;
      const bool there = here + t < to;
      if (there && u + dx >= 0 && u + dx < nx && v + dy >= 0 && v + dy < ny)
        take<G>(in, (here + t + off) * H + group, a[t]);
      else
#pragma unroll
        for (int g = 0; g < G; g++)
          a[t][g] = 0.f;
      if (there)
        take<O>(back, here + t, b[t]);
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
    for (x += T; x >= nx; x -= nx)
      y = y + 1 == ny ? 0 : y + 1;
  }

  float *row = partial + ((int64_t)blockIdx.x * 27 + turn.to[tap]) * I * O +
               group * 4 * O;
#pragma unroll
  for (int g = 0; g < G; g++) {
    float before[O];
    take<O>(row, g, before);
#pragma unroll
    for (int o = 0; o < O; o++)
      before[o] += sum[g][o];
    put<O>(row, g, before);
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
      k_weights3<I, O>
          <<<rows, width, 0, stream>>>(in, back, count, ny, nx, turn, partial);
    }
  }
};

/// One row of partial sums per thread.
template <int O>
__global__ void k_bend(float *__restrict__ u, float *__restrict__ v,
                       int64_t count, const float *__restrict__ settings,
                       float energy, float share, float *__restrict__ partial) {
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
    mrlang_networks::bend<O>(&a[0].x, v ? &b[0].x : nullptr, known, energy,
                             share, sums);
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
__global__ void k_turn_on(float4 *__restrict__ u, float4 *__restrict__ v,
                          uint32_t *__restrict__ noted, int64_t count,
                          const float *__restrict__ settings) {
  constexpr int Q = O / 4;
  const int64_t here = (int64_t)blockIdx.x * VOXELS + threadIdx.x;
  if (here >= count)
    return;
  float4 a[Q];
  uint32_t bits;
  if (u) {
#pragma unroll
    for (int q = 0; q < Q; q++)
      a[q] = u[here * Q + q];
    bits = mrlang_networks::curved<O>(&a[0].x, settings);
    if (noted)
      noted[here] = bits;
  } else {
    bits = noted[here];
  }
#pragma unroll
  for (int q = 0; q < Q; q++)
    a[q] = v[here * Q + q];
  mrlang_networks::turn_on<O>(&a[0].x, bits, settings);
  float4 *to = u ? u : v;
#pragma unroll
  for (int q = 0; q < Q; q++)
    to[here * Q + q] = a[q];
}

const char *launched() {
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}

struct Filter3 {
  const float *in;
  float *out;
  int at, turn, nz, ny, nx;
  const float *settings;
  float *energy;
  float share;
  int add;
  cudaStream_t stream;

  template <int I, int O> void run() const {
    const int64_t parts = (ny + ROWS<I, O> - 1) / ROWS<I, O>;
    const int blocks = (nz * nx * parts + VOXELS - 1) / VOXELS;
    k_filter3<I, O><<<blocks, VOXELS, 0, stream>>>(
        in, out, at, turn, nz, ny, nx, settings, energy, share, add);
  }
};

// x and y advance by up to eight in the device loops. Keep even
// the unblocked voxel count within the grid limit before narrowing.
constexpr int64_t MAX_VOXELS = int64_t(INT32_MAX) * VOXELS;
bool valid_planes(const int64_t *shape) {
  const int64_t z = shape[2], y = shape[3], x = shape[4];
  return z > 0 && y > 0 && x > 0 && z <= INT32_MAX &&
         y <= INT32_MAX - 8 && x <= INT32_MAX - 8 &&
         z <= MAX_VOXELS / y / x;
}

/// Whose filters are in constant memory, on every card.
std::mutex held;
std::vector<int64_t> version;

/// Puts those of `wanted` there.  Every kernel that reads the ones before has
/// to end first, and the copy before the next begins, on whichever stream: a
/// wait of both sides, when a network has learned something or another one has
/// its turn.
const char *place(const float *filters, const int32_t *taps, int64_t wanted,
                  cudaStream_t stream) {
  int card = 0;
  if (cudaError_t status = cudaGetDevice(&card); status != cudaSuccess)
    return cudaGetErrorString(status);
  if ((int)version.size() <= card)
    version.resize(card + 1, 0);
  if (version[card] == wanted)
    return nullptr;
  for (int i = 0; i < 4 * 27; ++i)
    if (taps[i] < 0 || taps[i] >= 27)
      return cudaGetErrorString(cudaErrorInvalidValue);
  version[card] = 0;
  cudaError_t error = cudaDeviceSynchronize();
  if (error == cudaSuccess)
    error = cudaMemcpyToSymbolAsync(FILTERS, filters, sizeof(FILTERS), 0,
                                    cudaMemcpyDeviceToDevice, stream);
  if (error == cudaSuccess)
    error = cudaMemcpyToSymbolAsync(TAPS, taps, sizeof(TAPS), 0,
                                    cudaMemcpyHostToDevice, stream);
  if (error == cudaSuccess)
    error = cudaStreamSynchronize(stream);
  if (error != cudaSuccess)
    return cudaGetErrorString(error);
  version[card] = wanted;
  return nullptr;
}

} // namespace

/// One of the pairs of channels of the published network; not supported
/// otherwise. With `settings`, `share` and `add` are of the energy, else of the
/// output. `filters` are all of the network, on the card, and `shape` says
/// which one it is.
extern "C" MRLANG_API const char *mrlang_cuda_filter3(
    const float *in, float *out, const float *filters,
    const int64_t *shape /* channels in, out; z of out, y, x; where it begins
                            in `filters`; the turn; their version, not 0 */
    ,
    const int32_t *taps /* 4 x 27 */, const float *settings, float *energy,
    float share, int add, cudaStream_t stream) {
  if (!shape || !valid_planes(shape) || !in || (!out && !settings) ||
      !filters || !taps || shape[7] <= 0 || shape[6] < 0 || shape[6] >= 4 ||
      shape[0] <= 0 || shape[0] > 16 || shape[1] <= 0 || shape[1] > 16 ||
      shape[5] < 0 || shape[5] > int64_t(sizeof(FILTERS) / sizeof(float)) -
                                     27 * shape[0] * ((shape[1] + 3) / 4 * 4))
    return cudaGetErrorString(cudaErrorInvalidValue);
  const std::lock_guard<std::mutex> lock(held); // until the kernel is launched
  if (const char *failed = place(filters, taps, shape[7], stream))
    return failed;
  const Filter3 launch3{in,
                        out,
                        (int)shape[5],
                        (int)shape[6],
                        (int)shape[2],
                        (int)shape[3],
                        (int)shape[4],
                        settings,
                        energy,
                        share,
                        add,
                        stream};
  if (mrlang_networks::filter_of(shape[0], shape[1], launch3))
    return launched();
  return cudaGetErrorString(cudaErrorInvalidValue);
}

/// The gradient of the weights of a filter, `rows` of partial sums, a block
/// each.  `in` is what entered the filter, as above, and `back` the derivative
/// of what left it.
extern "C" MRLANG_API const char *mrlang_cuda_weights3(
    const float *in, const float *back,
    const int64_t *shape /* channels in, out; z of back, y, x */,
    const int32_t *turn, float *partial, int rows, cudaStream_t stream) {
  if (!shape || !valid_planes(shape) || !in || !back || !turn || !partial ||
      rows <= 0 || shape[2] * shape[3] * shape[4] > INT64_MAX / rows)
    return cudaGetErrorString(cudaErrorInvalidValue);
  mrlang_networks::Turn to;
  unsigned seen = 0;
  for (int i = 0; i < 27; i++) {
    // Duplicate destinations would race within a block.
    if (turn[i] < 0 || turn[i] >= 27 || (seen & (1u << turn[i])))
      return cudaGetErrorString(cudaErrorInvalidValue);
    seen |= 1u << turn[i];
    to.to[i] = turn[i];
  }
  const int ny = shape[3], nx = shape[4];
  const Weights3 step{in,   back,  shape[2] * ny * nx, ny, nx, to, partial,
                      rows, stream};
  if (shape[0] < shape[1] &&
      mrlang_networks::filter_of(shape[0], shape[1], step))
    return launched();
  return cudaGetErrorString(cudaErrorInvalidValue);
}

/// `bend` for `count` voxels of 16 channels; `rows` is a multiple of the
/// block's 128.
extern "C" MRLANG_API const char *
mrlang_cuda_bend_and_sum(float *u, float *v, int64_t count,
                         const float *settings, float energy, float share,
                         float *partial, int rows, cudaStream_t stream) {
  if (rows <= 0 || rows % VOXELS || count <= 0 || count > MAX_VOXELS ||
      !u || !settings || !partial)
    return cudaGetErrorString(cudaErrorInvalidValue);
  k_bend<16><<<rows / VOXELS, VOXELS, 0, stream>>>(u, v, count, settings,
                                                   energy, share, partial);
  return launched();
}

/// `u` becomes the second derivative of the potential there times `v`, for `count`
/// voxels of 16 channels; where it is curved is written to `noted` if that is given.
/// Without `u`, `v` becomes that, by what was `noted` before.
extern "C" MRLANG_API const char *
mrlang_cuda_turn_on(float *u, float *v, uint32_t *noted, int64_t count,
                    const float *settings, cudaStream_t stream) {
  if (count <= 0 || count > MAX_VOXELS || !v || (!u && !noted) || !settings)
    return cudaGetErrorString(cudaErrorInvalidValue);
  const int blocks = (count + VOXELS - 1) / VOXELS;
  k_turn_on<16><<<blocks, VOXELS, 0, stream>>>(reinterpret_cast<float4 *>(u),
                                               reinterpret_cast<float4 *>(v),
                                               noted, count, settings);
  return launched();
}

#endif
