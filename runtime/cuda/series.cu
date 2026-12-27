// Images of few samples, and the systems within a voxel, on a card: see ../series.h.
//
// On the caller's stream, in the CUDA context of the calling thread
// (PyTorch's).  Nothing is allocated.

#include <cuda_runtime.h>

#include "../series.h"
#ifdef MRLANG_CARD_ON_HOST // the tests'
#define MRLANG_SYNC() __syncthreads()
#endif
#include "../cuda/lines/transform.h"

using namespace mrlang_series;

// A block takes some rows of one image in shared memory: of one coil, or for one known
// coil after the other.  What comes from several blocks is added atomically.
using mrlang_lines::cplx;
extern __shared__ cplx tile[];

/// Threads of a block at most.  The kernels are compiled for four blocks at a time,
/// 64 registers a thread, with nothing to speak of moved to memory for it.
constexpr int THREADS = 256;

template <int T, bool KNOWN> struct Block {
  const Samples &q;
  const int tid = threadIdx.x, threads = blockDim.x;
  const int64_t tiles = (q.rows + T - 1) / T, y = blockIdx.x % tiles * T;
  const int64_t rest = blockIdx.x / tiles, t = rest % q.frames;
  const int64_t from = rest / q.frames, coils = KNOWN ? q.coils : 1; // of this block
  const int L = int(q.grid), M = int(q.samples), items = int(q.columns) * T;
  cplx *const grid = tile, *const image = tile + L * T; // the images of known coils
  // `_grid` in _samples.py takes powers of two times 1, 3 or 5.  `Length`, which
  // takes any factor, has every thread hold twice the registers, and a card half
  // the blocks.
  mrlang_lines::Light length;

  __device__ Block(const Samples &q) : q(q) { mrlang_lines::length_of(L, &length); }

  __device__ bool inside(int i) const { return y + i < q.rows; }
  __device__ int64_t voxel(int k) const { return (y + k % T) * q.columns + k / T; }

  /// The column that lies at a place of the fine grid, or -1.
  __device__ int column(int place) const {
    const int half = int(q.columns) / 2, x = place < q.columns - half ? place + half : place - L + half;
    return x >= half || (x >= 0 && place >= L - half) ? x : -1;
  }
  __device__ int place(int x) const { return x -= int(q.columns) / 2, x < 0 ? x + L : x; }

  /// f(where, q) for the places in the tile of a sample's width, which the
  /// transform left in an order of its own (transform.h, `spot`), of a length whose odd
  /// factor is one stage (`_grid` in _samples.py: 1, 3 or 5).
  template <class F> __device__ __forceinline__ void around(int first, F f) const {
    int part = first % int(length.odd), k = first / int(length.odd);
#pragma unroll 1 // the steps of a sample are long already
    for (int i = 0; i < q.width; ++i) {
      f(((part << length.log2) + int(__brev(unsigned(k)) >> (32 - length.log2))) * T, i);
      if (++part == int(length.odd))
        part = 0, k = (k + 1) & ((1 << length.log2) - 1);
    }
  }

  /// f(row, exp(-2 pi i across y)).
  template <class F> __device__ __forceinline__ void along(int j, F f) const {
    const float across = q.across[t * M + j];
    cx phase, step;
    turn(-across * float(y - q.rows / 2), phase);
    turn(-across, step);
#pragma unroll
    for (int c = 0; c < T; ++c, phase = phase * step)
      f(c, phase); // the rows past the last are zeros
  }
  __device__ static void turn(float r, cx &to) {
    r -= rintf(r);
    sincospif(2.f * r, &to.y, &to.x);
  }
};

template <int T, bool KNOWN>
__global__ void __launch_bounds__(THREADS, 4) k_there(Samples q, const cx *in, cx *out) {
  const Block<T, KNOWN> b(q);
  for (int k = b.tid; KNOWN && k < b.items; k += b.threads) {
    const cx a = b.inside(k % T) ? in[q.image(0, b.t) + b.voxel(k)] : cx{};
    b.image[k] = {q.roll[k / T] * a.x, q.roll[k / T] * a.y};
  }
  for (int64_t c = b.from; c < b.from + b.coils; ++c) {
    __syncthreads();
    for (int e = b.tid; e < b.L * T; e += b.threads) {
      const int x = b.column(e / T), k = x * T + e % T;
      cx a = {};
      if (x >= 0 && b.inside(e % T))
        a = KNOWN ? q.S[c * q.rows * q.columns + b.voxel(k)] * cx{b.image[k].x, b.image[k].y}
                : q.roll[x] * in[q.image(c, b.t) + b.voxel(k)];
      b.grid[e] = {a.x, a.y};
    }
    __syncthreads();
    mrlang_lines::forward(b.grid, T, T, b.length, reinterpret_cast<const cplx *>(q.turns), b.L, b.tid, b.threads);
    for (int j = b.tid; j < b.M; j += b.threads) {
      const float *taps = q.taps + (b.t * b.M + j) * q.width;
      cx line[T] = {}, sum = {};
      b.around(q.first[b.t * b.M + j], [&](int at, int i) {
#pragma unroll
        for (int k = 0; k < T; ++k)
          line[k].x += taps[i] * b.grid[at + k].x, line[k].y += taps[i] * b.grid[at + k].y;
      });
      b.along(j, [&](int k, cx phase) { add(sum, line[k] * phase); });
      cx *to = out + (b.t * q.coils + c) * b.M + j;
      atomicAdd(&to->x, sum.x);
      atomicAdd(&to->y, sum.y);
    }
  }
}

/// The samples are spread in whole numbers, which shared memory adds in one
/// instruction (nufft_points.cuh), on a scale that no sum of them exceeds.
template <int T, bool KNOWN>
__global__ void __launch_bounds__(THREADS, 4) k_back(Samples q, const cx *in, cx *out) {
  __shared__ int peak;
  const Block<T, KNOWN> b(q);
  for (int k = b.tid; KNOWN && k < b.items; k += b.threads)
    b.image[k] = {0.f, 0.f};
  for (int64_t c = b.from; c < b.from + b.coils; ++c) {
    const auto sample = [&](int j) {
      const cx d = in[(b.t * q.coils + c) * b.M + j];
      return q.energy ? q.energy[b.t * b.M + j] * d : d;
    };
    __syncthreads();
    if (b.tid == 0)
      peak = 0;
    for (int e = b.tid; e < b.L * T; e += b.threads)
      b.grid[e] = {0.f, 0.f}; // zeros as whole numbers too
    __syncthreads();
    float most = 0.f;
    for (int j = b.tid; j < b.M; j += b.threads) {
      const cx d = sample(j);
      most = fmaxf(most, fabsf(d.x) + fabsf(d.y));
    }
    int bits;
    memcpy(&bits, &most, 4); // the order of floats that are not negative
    atomicMax(&peak, bits);
    __syncthreads();
    memcpy(&most, &peak, 4);
    const float scale = 1073741824.f / ((most > 0.f ? most : 1.f) * float(b.M));
    for (int j = b.tid; j < b.M; j += b.threads) {
      const float *taps = q.taps + (b.t * b.M + j) * q.width;
      const cx d = scale * sample(j);
      cx line[T] = {};
      b.along(j, [&](int k, cx phase) { line[k] = d * conj(phase); });
      b.around(q.first[b.t * b.M + j], [&](int at, int i) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
          int *to = reinterpret_cast<int *>(b.grid + at + k);
          atomicAdd(to, int(rintf(taps[i] * line[k].x)));
          atomicAdd(to + 1, int(rintf(taps[i] * line[k].y)));
        }
      });
    }
    __syncthreads();
    for (int e = b.tid; e < b.L * T; e += b.threads) {
      int whole[2];
      memcpy(whole, b.grid + e, 8);
      b.grid[e] = {float(whole[0]) / scale, float(whole[1]) / scale};
    }
    __syncthreads();
    mrlang_lines::inverse(b.grid, T, T, b.length, reinterpret_cast<const cplx *>(q.turns), b.L, b.tid, b.threads);
#pragma unroll 1 // else 92 bytes a thread go to slow memory
    for (int k = b.tid; k < b.items; k += b.threads) {
      if (!b.inside(k % T))
        continue;
      const cplx g = b.grid[b.place(k / T) * T + k % T];
      const cx u = {q.roll[k / T] * g.x, q.roll[k / T] * g.y};
      if (!KNOWN) {
        out[q.image(c, b.t) + b.voxel(k)] = u;
        continue;
      }
      const cx a = conj(q.S[c * q.rows * q.columns + b.voxel(k)]) * u;
      b.image[k].x += a.x, b.image[k].y += a.y;
    }
  }
  for (int k = b.tid; KNOWN && k < b.items; k += b.threads)
    if (b.inside(k % T))
      out[q.image(0, b.t) + b.voxel(k)] = {b.image[k].x, b.image[k].y};
}

/// The rows of a block are a constant of its kernel, so that what a sample
/// holds of them is in registers.
template <bool KNOWN, int T = 16> static int run(const Samples &q, const cx *in, cx *out, cudaStream_t stream) {
  if constexpr (T == 0) {
    return 1;
  } else {
    const size_t held = size_t(T) * size_t(q.grid + (KNOWN ? q.columns : 0)) * sizeof(cx);
    if (held > 47 * 1024 || (q.tile && T > q.tile))
      return run<KNOWN, T / 2>(q, in, out, stream);
    const int threads = q.threads && q.threads < THREADS ? q.threads : THREADS;
    const unsigned blocks = unsigned(q.frames * (KNOWN ? 1 : q.coils) * ((q.rows + T - 1) / T));
    if (q.there == q.back)
      return 1;
    if (q.there) {
      cudaMemsetAsync(out, 0, size_t(q.frames * q.coils * q.samples) * sizeof(cx), stream);
      k_there<T, KNOWN><<<blocks, threads, held, stream>>>(q, in, out);
    } else {
      k_back<T, KNOWN><<<blocks, threads, held, stream>>>(q, in, out);
    }
    return 0;
  }
}

// Few samples an image, there or back.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_samples(const cx *in, const cx *, cx *out, cx *, const Samples *q, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  if (q->S ? run<true>(*q, in, out, stream) : run<false>(*q, in, out, stream))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

// What a system couples within a voxel (Within), a thread each.
template <int P> __global__ void k_factor(Within q, const float *in, Half *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.voxels; v += int64_t(gridDim.x) * blockDim.x)
    factor<P>(q, in, out, v);
}
template <int P> __global__ void k_within(Within q, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.voxels; v += int64_t(gridDim.x) * blockDim.x)
    within<P>(q, in, out, v);
}
template <int P> __global__ void k_halfway(Within q, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < q.voxels; v += int64_t(gridDim.x) * blockDim.x)
    halfway<P>(q, in, out, v);
}
__global__ void k_behind(Within q, int64_t count, const cx *in, cx *out) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x)
    behind(q, in, out, i);
}

static unsigned blocks_of(int64_t count) {
  const int64_t want = (count + 255) / 256;
  return unsigned(want < 65535 * 16 ? want : 65535 * 16);
}

/// act(q, in, out, stream), of one of these for each number that `count` may be; false
/// where it is not compiled.
template <template <int> class Act, int P = 1, class... Args> static bool of_voxels(int count, const Args &...args) {
  if constexpr (P > MOST)
    return false;
  else
    return count == P ? (Act<P>::run(args...), true) : of_voxels<Act, P + 1>(count, args...);
}

template <int P> struct Factor {
  static void run(const Within &q, const float *in, Half *out, cudaStream_t stream) {
    k_factor<P><<<blocks_of(q.voxels), 256, 0, stream>>>(q, in, out);
  }
};
template <int P> struct Divided {
  static void run(const Within &q, const cx *in, cx *out, cudaStream_t stream) {
    if (q.part)
      k_halfway<P><<<blocks_of(q.voxels), 256, 0, stream>>>(q, in, out);
    else
      k_within<P><<<blocks_of(q.voxels), 256, 0, stream>>>(q, in, out);
  }
};

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_factor(const float *in, const cx *, Half *out, cx *, const Within *q, void *queue) {
  if (!of_voxels<Factor>(q->count, *q, in, out, static_cast<cudaStream_t>(queue)))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_within(const cx *in, const cx *, cx *out, cx *, const Within *q, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  const int64_t maps = q->maps * q->voxels, rest = q->pages * q->voxels - maps;
  if (rest > 0 && q->part != BACK)
    k_behind<<<blocks_of(rest), 256, 0, stream>>>(*q, rest, in + maps, out + maps);
  if (!of_voxels<Divided>(q->count, *q, in, out, stream))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}
