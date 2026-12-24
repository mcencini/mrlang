// Group normalisation with a scale and shift and SiLU on NVIDIA cards: see
// ../group_norm.h.
//
// The forward passes are bartorch's (src/csrc/ops/groupnorm.cu): statistics in
// float32 by Welford's method, a group spread over several thread blocks whose
// partial sums a second kernel merges, then one read and one write for all the
// rest.  Activations are float, half or bfloat16, contiguous or channels last.
// The gradient, which bartorch leaves to PyTorch, takes the same two layouts.

#include "../group_norm.h"
#include "elements.cuh"

namespace {

using namespace mrlang_networks;

const int THREADS = 256;
/* Elements of a group each statistics block takes, at least. */
const int64_t CHUNK = 16384;
const int MAX_PARTS = 64;

int64_t parts_of(int64_t group_size) {
  int64_t p = (group_size + CHUNK - 1) / CHUNK;
  return (p < 1) ? 1 : (p > MAX_PARTS) ? MAX_PARTS : p;
}

/*
 * Channels last, a block reads all of an item's channels over a run of voxels, so
 * an item is split by its whole size, not a group's, and into smaller runs: with
 * few items and many channels (a UNet's deep levels) a split by group would leave
 * the card with a handful of blocks.
 */
const int64_t CHUNK_LAST = 4096;
const int MAX_PARTS_LAST = 256;

int64_t parts_last(int64_t channels, int64_t voxels) {
  int64_t p = (channels * voxels + CHUNK_LAST - 1) / CHUNK_LAST;
  p = (p > voxels) ? voxels : p;
  return (p < 1) ? 1 : (p > MAX_PARTS_LAST) ? MAX_PARTS_LAST : p;
}

struct welford {
  float count, mean, m2;
};

__device__ __forceinline__ welford merge(welford a, welford b) {
  const float count = a.count + b.count;
  if (count == 0.f)
    return a;
  const float delta = b.mean - a.mean;
  const float fb = b.count / count;
  welford r;
  r.count = count;
  r.mean = a.mean + delta * fb;
  r.m2 = a.m2 + b.m2 + delta * delta * a.count * fb;
  return r;
}

__device__ __forceinline__ welford shuffle_down(welford w, int offset) {
  welford r;
  r.count = __shfl_down_sync(0xffffffffu, w.count, offset);
  r.mean = __shfl_down_sync(0xffffffffu, w.mean, offset);
  r.m2 = __shfl_down_sync(0xffffffffu, w.m2, offset);
  return r;
}

__device__ welford block_merge(welford w) {
  __shared__ welford warps[THREADS / 32];

  for (int offset = 16; offset > 0; offset /= 2)
    w = merge(w, shuffle_down(w, offset));

  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  if (lane == 0)
    warps[warp] = w;
  __syncthreads();

  if (warp == 0) {
    w = (lane < THREADS / 32) ? warps[lane] : welford{0.f, 0.f, 0.f};
    for (int offset = 16; offset > 0; offset /= 2)
      w = merge(w, shuffle_down(w, offset));
  }
  return w; /* valid in thread 0 */
}

/* Partial statistics of part blockIdx.y of group blockIdx.x (an item's group). */
template <typename T>
__global__ void partial_stats(const T *__restrict__ x, int64_t group_size, int parts,
                              float *__restrict__ partial) {
  const int64_t group = blockIdx.x;
  const int part = blockIdx.y;
  const int64_t per = (group_size + parts - 1) / parts;
  const int64_t lo = part * per;
  const int64_t hi = (lo + per < group_size) ? lo + per : group_size;
  const T *base = x + group * group_size;

  welford w = {0.f, 0.f, 0.f};
  for (int64_t i = lo + threadIdx.x; i < hi; i += THREADS) {
    const float v = to_float(base[i]);
    w.count += 1.f;
    const float delta = v - w.mean;
    w.mean += delta / w.count;
    w.m2 += delta * (v - w.mean);
  }
  w = block_merge(w);

  if (threadIdx.x == 0) {
    float *out = partial + (group * parts + part) * 3;
    out[0] = w.count;
    out[1] = w.mean;
    out[2] = w.m2;
  }
}

/* Mean and reciprocal standard deviation of group blockIdx.x from its parts, which the threads
 * share: one after the other they took as long as a convolution. */
__global__ void finish_stats(const float *__restrict__ partial, int parts, float eps,
                             float *__restrict__ stats) {
  const int64_t g = blockIdx.x;
  welford w = {0.f, 0.f, 0.f};
  for (int p = threadIdx.x; p < parts; p += THREADS) {
    const float *in = partial + (g * parts + p) * 3;
    w = merge(w, welford{in[0], in[1], in[2]});
  }
  w = block_merge(w);
  if (threadIdx.x == 0) {
    stats[2 * g] = w.mean;
    stats[2 * g + 1] = rsqrtf(w.m2 / ((w.count > 0.f) ? w.count : 1.f) + eps);
  }
}

/* y = act(x * a + b), with a and b worked out once for each row (an item's channel, blockIdx.x). */
template <typename T>
__global__ void apply(const T *x, T *y, int64_t channels, int64_t voxels, int per_group,
                      const float *__restrict__ stats, const float *__restrict__ weight,
                      const float *__restrict__ bias, const float *__restrict__ scale,
                      const float *__restrict__ shift, int silu) {
  const int64_t row = blockIdx.x; /* item * channels + channel */
  const int64_t c = row % channels;
  const int64_t item = row / channels;
  const int64_t group = item * (channels / per_group) + c / per_group;

  const float mean = stats[2 * group], rstd = stats[2 * group + 1];
  const float w = weight ? weight[c] : 1.f;
  const float b = bias ? bias[c] : 0.f;
  const float s = scale ? 1.f + scale[row] : 1.f;
  const float t = shift ? shift[row] : 0.f;
  const float a = rstd * w * s;
  const float d = (b - mean * rstd * w) * s + t;

  const T *in = x + row * voxels;
  T *out = y + row * voxels;
  for (int64_t i = blockIdx.y * (int64_t)THREADS + threadIdx.x; i < voxels;
       i += (int64_t)THREADS * gridDim.y) {
    float v = to_float(in[i]) * a + d;
    if (silu)
      v = v / (1.f + __expf(-v));
    out[i] = from_float<T>(v);
  }
}

/*
 * Channels-last (items, voxels, channels): the partial statistics of every group of an
 * item over part blockIdx.y of its voxels.  Each thread follows one channel down the
 * voxels (or several, when there are more channels than threads), so a row of channels
 * is read whole by neighbouring threads; the channels of each group are merged at the end.
 */
template <typename T>
__global__ void partial_stats_last(const T *__restrict__ x, int64_t voxels, int channels,
                                   int groups, int parts, float *__restrict__ partial) {
  extern __shared__ welford entries[];

  const int64_t item = blockIdx.x;
  const int part = blockIdx.y;
  const int64_t per = (voxels + parts - 1) / parts;
  const int64_t lo = part * per;
  const int64_t hi = (lo + per < voxels) ? lo + per : voxels;
  const T *base = x + item * voxels * channels;
  const int rows = (channels <= THREADS) ? THREADS / channels : 1;

  if (channels <= THREADS) {
    const int t = threadIdx.x;
    if (t < rows * channels) {
      const int r = t / channels, c = t % channels;
      welford w = {0.f, 0.f, 0.f};
      for (int64_t v = lo + r; v < hi; v += rows) {
        const float value = to_float(base[v * channels + c]);
        w.count += 1.f;
        const float delta = value - w.mean;
        w.mean += delta / w.count;
        w.m2 += delta * (value - w.mean);
      }
      entries[t] = w;
    }
  } else {
    for (int c = threadIdx.x; c < channels; c += THREADS) {
      welford w = {0.f, 0.f, 0.f};
      for (int64_t v = lo; v < hi; v++) {
        const float value = to_float(base[v * channels + c]);
        w.count += 1.f;
        const float delta = value - w.mean;
        w.mean += delta / w.count;
        w.m2 += delta * (value - w.mean);
      }
      entries[c] = w;
    }
  }
  __syncthreads();

  const int per_group = channels / groups;
  for (int g = threadIdx.x; g < groups; g += THREADS) {
    welford w = {0.f, 0.f, 0.f};
    for (int r = 0; r < rows; r++)
      for (int j = 0; j < per_group; j++)
        w = merge(w, entries[r * channels + g * per_group + j]);
    float *out = partial + ((item * groups + g) * parts + part) * 3;
    out[0] = w.count;
    out[1] = w.mean;
    out[2] = w.m2;
  }
}

/* Each item's channel as one multiply-add: y = act(x * ab[0] + ab[1]). */
__global__ void coefficients(int64_t items, int channels, int per_group,
                             const float *__restrict__ stats, const float *__restrict__ weight,
                             const float *__restrict__ bias, const float *__restrict__ scale,
                             const float *__restrict__ shift, float *__restrict__ ab) {
  for (int64_t row = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; row < items * channels;
       row += (int64_t)blockDim.x * gridDim.x) {
    const int64_t c = row % channels, item = row / channels;
    const int64_t group = item * (channels / per_group) + c / per_group;
    const float mean = stats[2 * group], rstd = stats[2 * group + 1];
    const float w = weight ? weight[c] : 1.f;
    const float b = bias ? bias[c] : 0.f;
    const float s = scale ? 1.f + scale[row] : 1.f;
    const float t = shift ? shift[row] : 0.f;
    ab[2 * row] = rstd * w * s;
    ab[2 * row + 1] = (b - mean * rstd * w) * s + t;
  }
}

template <typename T>
__global__ void apply_last(const T *x, T *y, int64_t items, int64_t voxels, int channels,
                           const float *__restrict__ ab, int silu) {
  const int64_t total = items * voxels * channels;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total;
       i += (int64_t)blockDim.x * gridDim.x) {
    const int64_t c = i % channels, item = i / (voxels * channels);
    const int64_t row = item * channels + c;
    float v = to_float(x[i]) * ab[2 * row] + ab[2 * row + 1];
    if (silu)
      v = v / (1.f + __expf(-v));
    y[i] = from_float<T>(v);
  }
}

template <typename T>
cudaError_t run_last(const void *x, void *y, int64_t items, int64_t channels, int64_t voxels,
                     int groups, const float *weight, const float *bias, const float *scale,
                     const float *shift, float eps, int silu, float *stats, float *workspace,
                     cudaStream_t stream) {
  const int per_group = (int)(channels / groups);
  const int parts = (int)parts_last(channels, voxels);
  const int64_t n_groups = items * groups;
  float *partial = workspace;
  float *ab = partial + n_groups * parts * 3;
  const int entries = (channels <= THREADS) ? (int)(THREADS / channels * channels) : (int)channels;

  partial_stats_last<T>
      <<<dim3((unsigned)items, parts), THREADS, entries * sizeof(welford), stream>>>(
          (const T *)x, voxels, (int)channels, groups, parts, partial);
  finish_stats<<<(unsigned)n_groups, THREADS, 0, stream>>>(partial, parts, eps, stats);
  coefficients<<<(unsigned)((items * channels + 127) / 128), 128, 0, stream>>>(
      items, (int)channels, per_group, stats, weight, bias, scale, shift, ab);

  int64_t blocks = (items * voxels * channels + THREADS * 8 - 1) / (THREADS * 8);
  blocks = (blocks < 1) ? 1 : (blocks > 65535 * 16) ? 65535 * 16 : blocks;
  apply_last<T><<<(unsigned)blocks, THREADS, 0, stream>>>((const T *)x, (T *)y, items, voxels,
                                                          (int)channels, ab, silu);

  return cudaGetLastError();
}

template <typename T>
cudaError_t run(const void *x, void *y, int64_t items, int64_t channels, int64_t voxels, int groups,
                const float *weight, const float *bias, const float *scale, const float *shift,
                float eps, int silu, float *stats, float *workspace, cudaStream_t stream) {
  const int per_group = (int)(channels / groups);
  const int64_t group_size = per_group * voxels;
  const int parts = (int)parts_of(group_size);
  const int64_t n_groups = items * groups;
  float *partial = workspace;

  partial_stats<T><<<dim3((unsigned)n_groups, parts), THREADS, 0, stream>>>(
      (const T *)x, group_size, parts, partial);
  finish_stats<<<(unsigned)n_groups, THREADS, 0, stream>>>(partial, parts, eps, stats);

  int64_t ychunks = (voxels + THREADS * 8 - 1) / (THREADS * 8);
  ychunks = (ychunks < 1) ? 1 : (ychunks > 65535) ? 65535 : ychunks;
  apply<T><<<dim3((unsigned)(items * channels), (unsigned)ychunks), THREADS, 0, stream>>>(
      (const T *)x, (T *)y, channels, voxels, per_group, stats, weight, bias, scale, shift, silu);

  return cudaGetLastError();
}

/* The gradient.  h = g act'(y): S0 = sum h and S1 = sum h z of part blockIdx.y of row blockIdx.x.
 */
template <int Silu> __device__ __forceinline__ float slope(float y) {
  if (!Silu)
    return 1.f;
  const float s = 1.f / (1.f + __expf(-y));
  return s * (1.f + y * (1.f - s));
}

/* The sums of a block's threads, in thread 0. */
__device__ float2 block_sum(float2 s) {
  __shared__ float2 warps[THREADS / 32];

  for (int offset = 16; offset > 0; offset /= 2) {
    s.x += __shfl_down_sync(0xffffffffu, s.x, offset);
    s.y += __shfl_down_sync(0xffffffffu, s.y, offset);
  }
  if (threadIdx.x % 32 == 0)
    warps[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x == 0)
    for (int w = 1; w < THREADS / 32; w++)
      s = make_float2(s.x + warps[w].x, s.y + warps[w].y);
  return s;
}

template <typename T, int Silu>
__global__ void pull_sums(const T *__restrict__ x, const T *__restrict__ g, int64_t channels,
                          int64_t voxels, int per_group, int parts, Affine affine,
                          const float *__restrict__ stats, float *__restrict__ partial) {
  const int64_t row = blockIdx.x, c = row % channels;
  const int64_t group = row / channels * (channels / per_group) + c / per_group;
  const Channel k = affine.channel(stats, row, c, group);
  const float a = k.a(), d = k.d();
  const int64_t per = (voxels + parts - 1) / parts, lo = blockIdx.y * per;
  const int64_t hi = (lo + per < voxels) ? lo + per : voxels;
  const T *in = x + row * voxels, *by = g + row * voxels;

  float s0 = 0.f, s1 = 0.f;
  for (int64_t i = lo + threadIdx.x; i < hi; i += THREADS) {
    const float v = to_float(in[i]), h = to_float(by[i]) * slope<Silu>(v * a + d);
    s0 += h;
    s1 += h * ((v - k.mean) * k.rstd);
  }
  const float2 sum = block_sum(make_float2(s0, s1));
  if (threadIdx.x == 0) {
    partial[2 * (row * parts + blockIdx.y)] = sum.x;
    partial[2 * (row * parts + blockIdx.y) + 1] = sum.y;
  }
}

/*
 * The same sums with the channels last, for part blockIdx.y of the voxels of item
 * blockIdx.x.  As in partial_stats_last, a thread follows one channel, or several.
 */
template <typename T, int Silu>
__global__ void pull_sums_last(const T *__restrict__ x, const T *__restrict__ g, int channels,
                               int64_t voxels, int per_group, int parts, Affine affine,
                               const float *__restrict__ stats, float *__restrict__ partial) {
  __shared__ float2 lines[THREADS];

  const int64_t item = blockIdx.x, start = item * voxels * channels;
  const int64_t per = (voxels + parts - 1) / parts, lo = blockIdx.y * per;
  const int64_t hi = (lo + per < voxels) ? lo + per : voxels;
  const T *in = x + start, *by = g + start;
  const int rows = (channels <= THREADS) ? THREADS / channels : 1;
  const int line = threadIdx.x / channels;

  for (int c = threadIdx.x % channels; line < rows && c < channels; c += THREADS) {
    const int64_t row = item * channels + c;
    const Channel k = affine.channel(stats, row, c, item * (channels / per_group) + c / per_group);
    const float a = k.a(), d = k.d();
    float s0 = 0.f, s1 = 0.f;
    for (int64_t v = lo + line; v < hi; v += rows) {
      const float value = to_float(in[v * channels + c]);
      const float h = to_float(by[v * channels + c]) * slope<Silu>(value * a + d);
      s0 += h;
      s1 += h * ((value - k.mean) * k.rstd);
    }
    if (channels > THREADS) {
      partial[2 * (row * parts + blockIdx.y)] = s0;
      partial[2 * (row * parts + blockIdx.y) + 1] = s1;
    } else {
      lines[threadIdx.x] = make_float2(s0, s1);
    }
  }
  if (channels > THREADS)
    return;
  __syncthreads();
  if (threadIdx.x < channels) {
    float s0 = 0.f, s1 = 0.f;
    for (int r = 0; r < rows; r++) {
      s0 += lines[r * channels + threadIdx.x].x;
      s1 += lines[r * channels + threadIdx.x].y;
    }
    const int64_t row = item * channels + threadIdx.x;
    partial[2 * (row * parts + blockIdx.y)] = s0;
    partial[2 * (row * parts + blockIdx.y) + 1] = s1;
  }
}

/* S0 and S1 of row blockIdx.x. */
__global__ void pull_rows(const float *__restrict__ partial, int parts, float *__restrict__ sums) {
  const int64_t row = blockIdx.x;
  float2 s = make_float2(0.f, 0.f);
  for (int p = threadIdx.x; p < parts; p += THREADS) {
    s.x += partial[2 * (row * parts + p)];
    s.y += partial[2 * (row * parts + p) + 1];
  }
  s = block_sum(s);
  if (threadIdx.x == 0) {
    sums[2 * row] = s.x;
    sums[2 * row + 1] = s.y;
  }
}

/* m0 and m1 of group blockIdx.x. */
__global__ void pull_groups(const float *__restrict__ sums, int64_t channels, int64_t voxels,
                            int per_group, Affine affine, const float *__restrict__ stats,
                            float *__restrict__ back) {
  const int64_t g = blockIdx.x, per_item = channels / per_group;
  float2 m = make_float2(0.f, 0.f);
  for (int j = threadIdx.x; j < per_group; j += THREADS) {
    const int64_t c = g % per_item * per_group + j, row = g / per_item * channels + c;
    const Channel k = affine.channel(stats, row, c, g);
    m.x += k.w * k.s * sums[2 * row];
    m.y += k.w * k.s * sums[2 * row + 1];
  }
  m = block_sum(m);
  if (threadIdx.x == 0) {
    back[2 * g] = m.x / ((float)per_group * voxels);
    back[2 * g + 1] = m.y / ((float)per_group * voxels);
  }
}

template <typename T, int Silu>
__global__ void pull(const T *x, const T *g, T *dx, int64_t channels, int64_t voxels, int per_group,
                     Affine affine, const float *__restrict__ stats,
                     const float *__restrict__ back) {
  const int64_t row = blockIdx.x, c = row % channels;
  const int64_t group = row / channels * (channels / per_group) + c / per_group;
  const Channel k = affine.channel(stats, row, c, group);
  const float a = k.a(), d = k.d(), m0 = k.rstd * back[2 * group],
              m1 = k.rstd * back[2 * group + 1];
  const T *in = x + row * voxels, *by = g + row * voxels;
  T *out = dx + row * voxels;
  for (int64_t i = blockIdx.y * (int64_t)THREADS + threadIdx.x; i < voxels;
       i += (int64_t)THREADS * gridDim.y) {
    const float v = to_float(in[i]), h = to_float(by[i]) * slope<Silu>(v * a + d);
    out[i] = from_float<T>(h * a - m0 - (v - k.mean) * k.rstd * m1);
  }
}

/* Each item's channel as dx = h table.x + x table.y + table.z, h = g act'(x table.x + table.w). */
__global__ void pull_coefficients(int64_t rows, int64_t channels, int per_group, Affine affine,
                                  const float *__restrict__ stats, const float *__restrict__ back,
                                  float *__restrict__ table) {
  for (int64_t row = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; row < rows;
       row += (int64_t)blockDim.x * gridDim.x) {
    const int64_t c = row % channels;
    const int64_t group = row / channels * (channels / per_group) + c / per_group;
    const Channel k = affine.channel(stats, row, c, group);
    const float m0 = k.rstd * back[2 * group], m1 = k.rstd * back[2 * group + 1];
    table[4 * row] = k.a();
    table[4 * row + 1] = -k.rstd * m1;
    table[4 * row + 2] = k.mean * k.rstd * m1 - m0;
    table[4 * row + 3] = k.d();
  }
}

template <typename T, int Silu>
__global__ void pull_last(const T *x, const T *g, T *dx, int64_t items, int64_t voxels,
                          int channels, const float *__restrict__ table) {
  const int64_t total = items * voxels * channels;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total;
       i += (int64_t)blockDim.x * gridDim.x) {
    const int64_t c = i % channels, item = i / (voxels * channels);
    const float *k = table + 4 * (item * channels + c);
    const float v = to_float(x[i]), a = k[0];
    const float h = to_float(g[i]) * slope<Silu>(v * a + k[3]);
    dx[i] = from_float<T>(h * a + v * k[1] + k[2]);
  }
}

/* Blocks of 8 voxels per thread, as many as a launch takes along y. */
unsigned voxel_blocks(int64_t voxels) {
  const int64_t n = (voxels + THREADS * 8 - 1) / (THREADS * 8);
  return (unsigned)((n < 1) ? 1 : (n > 65535) ? 65535 : n);
}

template <typename T, int Silu>
cudaError_t run_pull(const void *x, const void *g, void *dx, int64_t items, int64_t channels,
                     int64_t voxels, int groups, Affine affine, const float *stats, float *sums,
                     float *workspace, int last, cudaStream_t stream) {
  const int per_group = (int)(channels / groups);
  const int parts = (int)(last ? parts_last(channels, voxels) : parts_of(voxels));
  const int64_t rows = items * channels, n_groups = items * groups;
  float *partial = workspace, *back = workspace + 2 * rows * parts;

  if (last)
    pull_sums_last<T, Silu><<<dim3((unsigned)items, parts), THREADS, 0, stream>>>(
        (const T *)x, (const T *)g, (int)channels, voxels, per_group, parts, affine, stats,
        partial);
  else
    pull_sums<T, Silu><<<dim3((unsigned)rows, parts), THREADS, 0, stream>>>(
        (const T *)x, (const T *)g, channels, voxels, per_group, parts, affine, stats, partial);
  pull_rows<<<(unsigned)rows, THREADS, 0, stream>>>(partial, parts, sums);
  pull_groups<<<(unsigned)n_groups, THREADS, 0, stream>>>(sums, channels, voxels, per_group, affine,
                                                          stats, back);
  if (last) {
    float *table = back + 2 * n_groups;
    pull_coefficients<<<(unsigned)((rows + 127) / 128), 128, 0, stream>>>(
        rows, channels, per_group, affine, stats, back, table);
    int64_t blocks = (rows * voxels + THREADS * 8 - 1) / (THREADS * 8);
    blocks = (blocks > 65535 * 16) ? 65535 * 16 : blocks;
    pull_last<T, Silu><<<(unsigned)blocks, THREADS, 0, stream>>>(
        (const T *)x, (const T *)g, (T *)dx, items, voxels, (int)channels, table);
    return cudaGetLastError();
  }
  pull<T, Silu><<<dim3((unsigned)rows, voxel_blocks(voxels)), THREADS, 0, stream>>>(
      (const T *)x, (const T *)g, (T *)dx, channels, voxels, per_group, affine, stats, back);
  return cudaGetLastError();
}

} // namespace

extern "C" {

/* Floats of workspace the two calls below need. */
MRLANG_API int64_t mrlang_cuda_group_norm_workspace(const int64_t *shape) {
  const int64_t items = shape[0], channels = shape[1], voxels = shape[2], groups = shape[3];
  const int64_t a = parts_of(channels / groups * voxels), b = parts_last(channels, voxels);
  const int64_t forward = items * groups * ((a > b) ? a : b) * 3 + 2 * items * channels;
  const int64_t p = parts_of(voxels), rows = items * channels;
  const int64_t back = 2 * rows * ((p > b) ? p : b) + 2 * items * groups + 4 * rows;
  return (forward > back) ? forward : back;
}

/* y (which may be x), and the mean and reciprocal deviation of every group. */
MRLANG_API const char *mrlang_cuda_group_norm(const void *x, void *y, const int64_t *shape,
                                              const float *w, const float *b, const float *s,
                                              const float *t, float eps, int silu, float *stats,
                                              int channels_last, int dtype, float *workspace,
                                              void *queue) {
  const cudaStream_t stream = (cudaStream_t)queue;
  const int64_t items = shape[0], channels = shape[1], voxels = shape[2];
  const int groups = (int)shape[3];
  return element(dtype, [&](auto zero) {
    using T = decltype(zero);
    return (channels_last ? run_last<T> : run<T>)(x, y, items, channels, voxels, groups, w, b, s, t,
                                                  eps, silu, stats, workspace, stream);
  });
}

/* The gradient by x (dx may be g), and S0 and S1 of every item and channel. */
MRLANG_API const char *mrlang_cuda_group_norm_vjp(const void *x, const void *g, void *dx,
                                                  const int64_t *shape, const float *w,
                                                  const float *b, const float *s, const float *t,
                                                  int silu, const float *stats, float *sums,
                                                  int channels_last, int dtype, float *workspace,
                                                  void *queue) {
  return element(dtype, [&](auto zero) {
    using T = decltype(zero);
    return (silu ? run_pull<T, 1> : run_pull<T, 0>)(x, g, dx, shape[0], shape[1], shape[2],
                                                    (int)shape[3], Affine{w, b, s, t}, stats, sums,
                                                    workspace, channels_last, (cudaStream_t)queue);
  });
}
}
