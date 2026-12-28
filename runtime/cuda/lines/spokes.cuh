// Images of few samples on a card (../../series.h, `Samples`): a gridded transform along
// each row and the plain sum from row to row, a launch for all images there and one back.
//
// What stands between the caller's arrays and the images of the coils is a type:
//
//   Seen       an image, seen by known coils
//   Made<B>    maps, of which a model `B` makes images and signals, and the changes of the
//              coils' maps; `B` is what the compiler writes (mri-emit-spokes)
//
// so that no images of coils are held: a block makes an image once, in shared memory, and
// takes one coil after the other.
#pragma once

#include <cuda_runtime.h>

#include "../../series.h"
#if defined(MRLANG_CARD_ON_HOST) && !defined(MRLANG_SYNC) // the tests'
#define MRLANG_SYNC() __syncthreads()
#endif
#include "transform.h"

namespace mrlang_series {

/// The bits of a number as one of another type: the compiler's `arith.bitcast`.
template <class To, class From> MRLANG_HD To as_bits(From from) {
  static_assert(sizeof(To) == sizeof(From));
  To to;
  memcpy(&to, &from, sizeof to);
  return to;
}

// A block takes some rows of one image in shared memory, for one coil after the other.
// What comes from several blocks is added atomically.
using mrlang_lines::cplx;
extern __shared__ cplx tile[];

/// Threads of a block at most.  The kernels are compiled for four blocks at a time,
/// 64 registers a thread, with nothing to speak of moved to memory for it.
constexpr int THREADS = 256;

template <int T, class A> struct Block {
  const Samples &q;
  const int tid = threadIdx.x, threads = blockDim.x;
  const int64_t tiles = (q.rows + T - 1) / T, y = blockIdx.x % tiles * T;
  const int64_t t = blockIdx.x / tiles;
  const int L = int(q.grid), M = int(q.samples), items = int(q.columns) * T;
  // The image that all coils see, and what the changes of their maps are multiplied by.
  cplx *const grid = tile, *const image = grid + L * T, *const signal = image + items;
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

MRLANG_HD cx number(cplx a) { return {a.x, a.y}; }
MRLANG_HD cplx number(cx a) { return {a.x, a.y}; }

__device__ __forceinline__ void add_atomic(cx *to, cx a) {
  atomicAdd(&to->x, a.x);
  atomicAdd(&to->y, a.y);
}

/// Each of these: how many numbers of a voxel are held beside the grid (`HELD`); the image
/// and the signal of voxel v, for all coils; the image of coil c, from what is held; and
/// backwards what a coil says of the image, and what the image says of the caller's arrays.
struct Seen {
  static constexpr int HELD = 1;
  __device__ cx image(const Samples &q, const cx *in, int64_t t, int64_t v, cx &) const { return in[t * q.rows * q.columns + v]; }
  __device__ cx signal(int64_t, int64_t) const { return {}; }
  __device__ cx seen(const Samples &q, const cx *, int64_t c, int64_t, int64_t v, cx image, const cplx *, float) const {
    return q.S[c * q.rows * q.columns + v] * image;
  }
  __device__ cx heard(const Samples &q, cx *, int64_t c, int64_t, int64_t v, cx u, const cplx *) const {
    return conj(q.S[c * q.rows * q.columns + v]) * u;
  }
  __device__ void gather(const Samples &q, cx *out, int64_t t, int64_t v, cx u) const { out[t * q.rows * q.columns + v] = u; }
};

/// `B::MADE`: the signal takes arithmetic, so it is held; else it is read for each coil.
template <class B> struct Made {
  static constexpr int HELD = B::MADE ? 2 : 1;
  B b;
  __host__ __device__ Made(B b) : b(b) {}
  __device__ cx image(const Samples &, const cx *, int64_t t, int64_t v, cx &signal) const {
    cx seen;
    b.load(v, t, seen, signal);
    return seen;
  }
  __device__ cx signal(int64_t t, int64_t v) const { return b.signal(v, t); }
  __device__ __forceinline__ cx known(int64_t t, int64_t v, const cplx *held) const {
    return B::MADE ? number(*held) : b.signal(v, t);
  }
  __device__ cx seen(const Samples &q, const cx *in, int64_t c, int64_t t, int64_t v, cx image, const cplx *held,
                     float roll) const {
    const int64_t voxels = q.rows * q.columns;
    return q.S[c * voxels + v] * image + roll * (known(t, v, held) * in[(B::MAPS + c) * voxels + v]);
  }
  __device__ cx heard(const Samples &q, cx *out, int64_t c, int64_t t, int64_t v, cx u, const cplx *held) const {
    const int64_t voxels = q.rows * q.columns;
    add_atomic(out + (B::MAPS + c) * voxels + v, conj(known(t, v, held)) * u);
    return conj(q.S[c * voxels + v]) * u;
  }
  __device__ void gather(const Samples &q, cx *out, int64_t t, int64_t v, cx u) const {
    cx z[B::MAPS];
    b.gather(v, t, u, z);
#pragma unroll
    for (int m = 0; m < B::MAPS; ++m)
      add_atomic(out + m * q.rows * q.columns + v, z[m]);
  }
};

template <int T, class A>
__global__ void __launch_bounds__(THREADS, 4) there_kernel(Samples q, A a, const cx *in, cx *out) {
  const Block<T, A> b(q);
  for (int k = b.tid; k < b.items; k += b.threads) {
    cx signal = {};
    const cx seen = b.inside(k % T) ? a.image(q, in, b.t, b.voxel(k), signal) : cx{};
    b.image[k] = number(q.roll[k / T] * seen);
    if (A::HELD == 2)
      b.signal[k] = number(signal);
  }
  for (int64_t c = 0; c < q.coils; ++c) {
    __syncthreads();
    for (int e = b.tid; e < b.L * T; e += b.threads) {
      const int x = b.column(e / T), k = x * T + e % T;
      cx u = {};
      if (x >= 0 && b.inside(e % T))
        u = a.seen(q, in, c, b.t, b.voxel(k), number(b.image[k]), b.signal + k, q.roll[x]);
      b.grid[e] = number(u);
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
      add_atomic(out + (b.t * q.coils + c) * b.M + j, sum);
    }
  }
}

/// The samples are spread in whole numbers, which shared memory adds in one
/// instruction (nufft_points.cuh), on a scale that no sum of them exceeds.
template <int T, class A>
__global__ void __launch_bounds__(THREADS, 4) back_kernel(Samples q, A a, const cx *in, cx *out) {
  __shared__ int peak;
  const Block<T, A> b(q);
  for (int k = b.tid; k < b.items; k += b.threads) {
    b.image[k] = {0.f, 0.f};
    if (A::HELD == 2)
      b.signal[k] = number(b.inside(k % T) ? a.signal(b.t, b.voxel(k)) : cx{});
  }
  for (int64_t c = 0; c < q.coils; ++c) {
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
      const cx one = a.heard(q, out, c, b.t, b.voxel(k), u, b.signal + k);
      b.image[k].x += one.x, b.image[k].y += one.y;
    }
  }
  for (int k = b.tid; k < b.items; k += b.threads)
    if (b.inside(k % T))
      a.gather(q, out, b.t, b.voxel(k), number(b.image[k]));
}

/// How many bytes of shared memory a block of so many rows takes.
MRLANG_HD size_t held(const Samples &q, int rows, int numbers) {
  return size_t(rows) * size_t(q.grid + numbers * q.columns) * sizeof(cx);
}

/// The rows of a block are a constant of its kernel, so that what a sample
/// holds of them is in registers.
template <int T, class A> int spoked(const Samples &q, A a, const cx *in, cx *out, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  const int threads = q.threads && q.threads < THREADS ? q.threads : THREADS;
  const unsigned blocks = unsigned(q.frames * ((q.rows + T - 1) / T));
  const size_t bytes = held(q, T, A::HELD);
  if (q.there) {
    cudaMemsetAsync(out, 0, size_t(q.frames * q.coils * q.samples) * sizeof(cx), stream);
    there_kernel<T, A><<<blocks, threads, bytes, stream>>>(q, a, in, out);
  } else {
    back_kernel<T, A><<<blocks, threads, bytes, stream>>>(q, a, in, out);
  }
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

/// Which of the kernels for 16, 8, 4, 2 and 1 rows: the most that shared memory holds;
/// 5 where there is none.
inline int rows_of(const Samples &q, int numbers) {
  int i = 0;
  while (i < 5 && (held(q, 16 >> i, numbers) > 47 * 1024 || (q.tile && 16 >> i > q.tile)))
    ++i;
  return q.there == q.back ? 5 : i;
}

} // namespace mrlang_series
