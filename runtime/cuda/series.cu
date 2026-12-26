// A model's derivative seen by unknown coils, on a card: see ../series.h.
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

// A thread per voxel of an image: it reads the maps once for all coils.
template <class W> __global__ void k_images(Problem p, const cx *in, cx *out) {
  const int64_t count = p.frames * p.voxels;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x)
    images<1, W>(p, in, out, i / p.voxels, i % p.voxels, 1);
}

// A thread per voxel, which adds over the images.
template <class W> __global__ void k_gather(Problem p, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.voxels;
       v += int64_t(gridDim.x) * blockDim.x)
    for (int64_t t = 0; t < p.frames; ++t)
      gather<1, W>(p, in, out, t, v, 1);
}

__global__ void k_images_product(Product f, Problem p, const cx *in, cx *out) {
  const int64_t count = p.frames * p.voxels;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x)
    images(f, p, in, out, i / p.voxels, i % p.voxels, One{}, [](cx *to, cx a) { *to = a; });
}

__global__ void k_gather_product(Product f, Problem p, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.voxels;
       v += int64_t(gridDim.x) * blockDim.x)
    for (int64_t t = 0; t < p.frames; ++t)
      gather(f, p, in, out, t, v, One{}, [](cx *to, cx a) { add(*to, a); });
}

// A thread per voxel and one coil, whose images take turns in its registers.
template <class W, int M> __global__ void k_together(Product f, Problem p, const cx *in, cx *out) {
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < p.voxels;
       v += int64_t(gridDim.x) * blockDim.x)
    p.gather & GATHER ? gather_together<W, M>(f, p, in, out, v) : images_together<W, M>(f, p, in, out, v);
}

/// What a kernel is given of the derivative, by value: the host's `w` of a
/// Product is a pointer that a card cannot follow.
template <class W> constexpr bool PRODUCTS = false;
template <> constexpr bool PRODUCTS<Product> = true;
static Product product(const Problem &p) {
  return p.real == PRODUCT ? *static_cast<const Product *>(p.w) : Product{};
}

template <class W, int M> static bool together(const Problem &p, const cx *in, cx *out, cudaStream_t stream) {
  if (p.coils != 1 || p.maps != M)
    return false;
  if constexpr (PRODUCTS<W>)
    if (!Voxel<W, M>::serves(*static_cast<const Product *>(p.w)))
      return false;
  const int threads = 256;
  const int64_t want = (p.voxels + threads - 1) / threads;
  const unsigned blocks = unsigned(want < 65535 * 16 ? want : 65535 * 16);
  k_together<W, M><<<blocks, threads, 0, stream>>>(product(p), p, in, out);
  return true;
}

template <class W> static void run(const Problem &p, const cx *in, cx *out, cudaStream_t stream) {
  if (together<W, 3>(p, in, out, stream) || together<W, 4>(p, in, out, stream))
    return;
  const int threads = 256;
  const int64_t count = p.gather & GATHER ? p.voxels : p.frames * p.voxels;
  const int64_t want = (count + threads - 1) / threads;
  const unsigned blocks = unsigned(want < 65535 * 16 ? want : 65535 * 16);
  if constexpr (PRODUCTS<W>) {
    if (p.gather & GATHER)
      k_gather_product<<<blocks, threads, 0, stream>>>(product(p), p, in, out);
    else
      k_images_product<<<blocks, threads, 0, stream>>>(product(p), p, in, out);
  } else if (p.gather & GATHER) {
    k_gather<W><<<blocks, threads, 0, stream>>>(p, in, out);
  } else {
    k_images<W><<<blocks, threads, 0, stream>>>(p, in, out);
  }
}

// Few samples an image: a block takes some columns of one image, for one coil after
// the other, in shared memory.  What comes from several blocks is added atomically.
using mrlang_lines::cplx;
extern __shared__ cplx tile[];

/// Threads of a block at most.  The kernels are compiled for four blocks at a time,
/// 64 registers a thread, with nothing to speak of moved to memory for it.
constexpr int THREADS = 256;

template <class W, int T> struct Block {
  const Samples &q;
  const int tid = threadIdx.x, threads = blockDim.x;
  const int64_t tiles = (q.columns + T - 1) / T, t = blockIdx.x / tiles;
  const int64_t x = blockIdx.x % tiles * T;
  const int L = int(q.grid), M = int(q.samples), items = int(q.rows) * T;
  cplx *const image = tile, *const grid = tile + (1 + PRODUCTS<W>)*items;
  cplx *const signal = tile + items; // of a Product: made once for all coils
  // `_grid` in _samples.py takes powers of two times 1, 3 or 5.  `Length`, which
  // takes any factor, has every thread hold twice the registers, and a card half
  // the blocks.
  mrlang_lines::Light length;

  __device__ Block(const Samples &q) : q(q) { mrlang_lines::length_of(L, &length); }

  /// The signal at item k of the tile, voxel v of the image.
  __device__ __forceinline__ cx seen(int k, int64_t v) const {
    if constexpr (PRODUCTS<W>)
      return {signal[k].x, signal[k].y};
    else
      return q.p.s[t * q.p.voxels + v];
  }
  __device__ bool known() const { return !PRODUCTS<W> && !q.p.s; } // coil maps

  __device__ bool inside(int c) const { return x + c < q.columns; }
  __device__ int64_t voxel(int k) const { return k / T * q.columns + x + k % T; }

  /// The row that lies at a place of the fine grid, or -1.
  __device__ int row(int place) const {
    const int half = int(q.rows) / 2, y = place < q.rows - half ? place + half : place - L + half;
    return y >= half || (y >= 0 && place >= L - half) ? y : -1;
  }
  __device__ int place(int y) const { return y -= int(q.rows) / 2, y < 0 ? y + L : y; }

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

  /// f(column, exp(-2 pi i across x)).
  template <class F> __device__ __forceinline__ void along(int j, F f) const {
    const float across = q.across[t * M + j];
    cx phase, step;
    turn(-across * float(x - q.columns / 2), phase);
    turn(-across, step);
#pragma unroll
    for (int c = 0; c < T; ++c, phase = phase * step)
      f(c, phase); // the columns past the last are zeros
  }
  __device__ static void turn(float r, cx &to) {
    r -= rintf(r);
    sincospif(2.f * r, &to.y, &to.x);
  }
};

template <class T> __device__ __forceinline__ void add_atomic(cx *to, T a) {
  atomicAdd(&to->x, a.x);
  atomicAdd(&to->y, a.y);
}

template <class W, int T>
__global__ void __launch_bounds__(THREADS, 4) k_there(Samples q, Product f, const cx *in, cx *out) {
  const Block<W, T> b(q);
  const Problem &p = q.p;
  for (int k = b.tid; k < b.items; k += b.threads) {
    cx sum = {};
    if constexpr (PRODUCTS<W>) {
      cx s = {};
      if (b.inside(k % T))
        Factors(f, p, b.t).both(in, b.voxel(k), One{}, s, sum);
      b.signal[k] = {s.x, s.y};
    } else if (b.inside(k % T)) {
      const W *w = static_cast<const W *>(p.w) + b.t * p.maps * p.voxels;
      for (int64_t m = 0, v = b.voxel(k); m < p.maps; ++m, v += p.voxels)
        add(sum, value(w[v]) * in[v]);
    }
    if (b.known() && b.inside(k % T))
      sum = in[b.t * p.voxels + b.voxel(k)];
    b.image[k] = {q.roll[k / T] * sum.x, q.roll[k / T] * sum.y};
  }
  for (int64_t c = 0; c < p.coils; ++c) {
    __syncthreads();
    for (int e = b.tid; e < b.L * T; e += b.threads) {
      const int y = b.row(e / T);
      cx a = {};
      if (y >= 0 && b.inside(e % T)) {
        const int k = y * T + e % T;
        const int64_t v = b.voxel(k);
        const cx image = {b.image[k].x, b.image[k].y};
        a = p.S[c * p.voxels + v] * image;
        if (!b.known())
          add(a, q.roll[y] * (b.seen(k, v) * in[(p.maps + c) * p.voxels + v]));
      }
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
      add_atomic(out + (b.t * p.coils + c) * b.M + j, sum);
    }
  }
}

/// The samples are spread in whole numbers, which shared memory adds in one
/// instruction (nufft_points.cuh), on a scale that no sum of them exceeds.
template <class W, int T>
__global__ void __launch_bounds__(THREADS, 4) k_back(Samples q, Product f, const cx *in, cx *out) {
  __shared__ int peak;
  const Block<W, T> b(q);
  const Problem &p = q.p;
  for (int k = b.tid; k < b.items; k += b.threads) {
    b.image[k] = {0.f, 0.f};
    if constexpr (PRODUCTS<W>) {
      const cx s = b.inside(k % T) ? Factors(f, p, b.t).signal(b.voxel(k), One{}) : cx{};
      b.signal[k] = {s.x, s.y};
    }
  }
  for (int64_t c = 0; c < p.coils; ++c) {
    const auto sample = [&](int j) {
      const cx d = in[(b.t * p.coils + c) * b.M + j];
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
    if (most == 0.f)
      continue;
    const float scale = 1073741824.f / (most * float(b.M));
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
    for (int k = b.tid; k < b.items; k += b.threads) {
      if (!b.inside(k % T))
        continue;
      const int64_t v = b.voxel(k);
      const cplx g = b.grid[b.place(k / T) * T + k % T];
      const cx u = {q.roll[k / T] * g.x, q.roll[k / T] * g.y};
      const cx a = conj(p.S[c * p.voxels + v]) * u;
      b.image[k].x += a.x, b.image[k].y += a.y;
      if (!b.known())
        add_atomic(out + (p.maps + c) * p.voxels + v, conj(b.seen(k, v)) * u);
    }
  }
  for (int k = b.tid; k < b.items; k += b.threads)
    if (b.inside(k % T)) {
      const cx u = {b.image[k].x, b.image[k].y};
      if constexpr (PRODUCTS<W>) {
        const int64_t v = b.voxel(k);
        Factors(f, p, b.t).gather(u, b.seen(k, v), v, One{},
                                  [&](int64_t m, cx a) { add_atomic(out + m * p.voxels + v, a); });
      } else {
        const W *w = static_cast<const W *>(p.w) + b.t * p.maps * p.voxels;
        for (int64_t m = 0, v = b.voxel(k); m < p.maps; ++m, v += p.voxels)
          add_atomic(out + v, conj(value(w[v])) * u);
      }
    }
  for (int k = b.tid; b.known() && k < b.items; k += b.threads) // no other block's
    if (b.inside(k % T))
      add(out[b.t * p.voxels + b.voxel(k)], cx{b.image[k].x, b.image[k].y});
}

/// The columns of a block are a constant of its kernel, so that what a sample
/// holds of them is in registers.
template <class W, int T = 16>
static int run(const Samples &q, const cx *in, cx *out, cudaStream_t stream) {
  if constexpr (T == 0) {
    return 1;
  } else {
    const size_t held = size_t(T) * size_t((1 + PRODUCTS<W>)*q.rows + q.grid) * sizeof(cx);
    if (held > 47 * 1024 || (q.tile && T > q.tile))
      return run<W, T / 2>(q, in, out, stream);
    const int threads = q.threads && q.threads < THREADS ? q.threads : THREADS;
    const unsigned blocks = unsigned(q.p.frames * ((q.columns + T - 1) / T));
    if (q.there == q.back)
      return 1;
    if (q.there) {
      cudaMemsetAsync(out, 0, size_t(q.p.frames * q.p.coils * q.samples) * sizeof(cx), stream);
      k_there<W, T><<<blocks, threads, held, stream>>>(q, product(q.p), in, out);
    } else {
      k_back<W, T><<<blocks, threads, held, stream>>>(q, product(q.p), in, out);
    }
    return 0;
  }
}

// Few samples an image, there or back.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_few_samples(const cx *in, const cx *, cx *out, cx *, const Samples *q, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  if (q->p.real == PRODUCT ? run<Product>(*q, in, out, stream)
      : q->p.real          ? run<Half>(*q, in, out, stream) : run<cx>(*q, in, out, stream))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

// The arrays twice, as a compiled kernel takes them: a step of a solver.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_series(const cx *in, const cx *, cx *out, cx *, const Problem *p, void *queue) {
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  p->real == PRODUCT ? run<Product>(*p, in, out, stream)
  : p->real          ? run<Half>(*p, in, out, stream)
                     : run<cx>(*p, in, out, stream);
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

/// Tells Python that `Product` is served, with decays that are not held.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_series_decays() { return 1; }

/// And that `APART` is.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_series_apart() { return 1; }

/// And that `AMPLITUDE` is, for several images of one coil.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_series_together() { return 1; }
