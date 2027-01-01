// The samples' side of a non-uniform FFT on a card: spreading them onto the
// fine grid and reading them off it, with the sample weights inside.
//
// Both are cuFINUFFT's, over its own sorted points and with its kernel to the
// last bit (src/cuda/spread_subprob_inst.cu, interp_nupts_driven_inst.cu and
// include/cufinufft/spreadinterp.hpp of the pinned FINUFFT), changed in two
// places.
//
// Spreading adds up a block of the grid in the memory a block of threads
// shares.  cuFINUFFT adds two floats a point of the kernel there, and cards
// have no instruction for that: each is a loop that reads, adds and writes if
// nobody else did (ATOMS.CAST.SPIN in the code for an A40, for 64-bit integers
// as well).  They do have one for 32-bit integers, so a value is held as two
// fixed-point numbers.  The scale is the block's own: no sum can exceed that of its
// samples' magnitudes, which is taken as 2.1e9.  An addition is then rounded to
// 5e-10 of that sum, where single precision has 6e-8 of the number itself; for
// tolerances below `kFixedFrom` cuFINUFFT's own kernels are used (nufft_sense.cu).
//
// The weights are applied to a sample where it is read or written, so there is
// no weighted copy of the samples and no pass over them, and a transform can
// add to the samples there are, as the coefficients of a basis do.
//
// Compiled for the CPU by src/tests/card_on_host for the tests.
#pragma once

#include <cuda_runtime.h>

#ifdef MRLANG_SEPARABLE_POINTS
#include "sample_window.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#if __has_include("cufinufft/contrib/ker_horner_allw_loop.inc")
#define MRLANG_POINTS_HORNER
#endif

namespace mrlang_points {

using cx = float2;

constexpr int kWidest = 8;          // kernel widths compiled here: 2 to this
constexpr float kFixedFrom = 1e-5f; // the finest tolerance spread in fixed point
constexpr int kThreads = 256;       // of a block

// What cuFINUFFT's plan knows of the samples (`cufinufft_gpu_data`).
struct Points {
  int dim, width;       // axes; grid points the kernel spans
  int fine[3];          // the fine grid, x fastest
  int bin[3];           // grid points of a bin
  int per;              // samples a block of threads takes at most
  int blocks;           // of them
  int64_t count, grid;  // samples; points of the fine grid
  float sigma, beta;    // upsampling; the kernel's shape
  const float *places;  // the trajectory as the user has it: count x dim, kx first
  float turn[3];        // to radians per pixel
  const int *order;     // samples sorted by bin
  const int *first, *held; // a bin's first place in `order`, and how many it has
  const int *bin_of, *block_of; // a block's bin; a bin's first block
  const float2 *row;    // the samples' weights once more, one value for `each` of them, or null
  int64_t each;
};

#ifdef __CUDA_ARCH__
__device__ __forceinline__ float fused(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ int rounded(float a) { return __float2int_rn(a); }
__device__ __forceinline__ float down(float a, float b) { return __fsub_rd(a, b); }
__device__ __forceinline__ float times_down(float a, float b) { return __fmul_rd(a, b); }
template <class T> __device__ __forceinline__ T read(const T *p) { return __ldg(p); }
#else
// The host's side of nvcc parses these and never runs them; the tests do.
__device__ inline float fused(float a, float b, float c) { return std::fma(a, b, c); }
__device__ inline int rounded(float a) { return (int)std::lrintf(a); }
__device__ inline float down(float a, float b) { return a - b; }
__device__ inline float times_down(float a, float b) { return a * b; }
template <class T> __device__ inline T read(const T *p) { return *p; }
#endif

__device__ __forceinline__ cx times(cx a, cx b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// What sample j is multiplied with, where that is not one.
__device__ __forceinline__ bool weighted(const Points &p, const cx *weights) {
  return weights || p.row;
}
__device__ __forceinline__ cx weight(const Points &p, const cx *weights, int j) {
  if (!p.row)
    return read(weights + j);
  const cx u = read(p.row + (unsigned)j / (unsigned)p.each);
  return weights ? times(read(weights + j), u) : u;
}

// A coordinate in radians per pixel, rounded alike where the samples are sorted
// (`k_radians`, nufft_sense.cu) and where they are used.  The three lie side by
// side: cuFINUFFT's arrays, one an axis, would be a copy, read in three places.
__device__ __forceinline__ float radians(const Points &p, int64_t j, int d) {
  return read(p.places + p.dim * j + d) * p.turn[d];
}

// A coordinate on the fine grid, in [0, n) (`fold_rescale`).
__device__ __forceinline__ float placed(float x, int n) {
  float r = fused(x, 0.159154943091895345554011992339482617f, 0.5f);
  return times_down(down(r, floorf(r)), (float)n);
}

// The kernel at x + j, j = 0 .. w-1 (`eval_kernel_vec_horner`, and
// `evaluate_kernel` where the upsampling has no polynomials).  At 1.25 it is the
// prolate function FINUFFT has on the CPU, at half the error of cuFINUFFT's own
// for the same width: tools/nufft_kernel.py, which its kernels are given as well.
template <int w>
__device__ __forceinline__ void kernel(float *ker, float x, float sigma, float beta) {
  const float z = fused(2.f, x, (float)(w - 1));
  using FLT = float;
  if (sigma == 1.25f) {
#include "nufft_kernel_125.inc"
    return;
  }
#ifdef MRLANG_POINTS_HORNER
  if (sigma == 2.f) {
#include "cufinufft/contrib/ker_horner_allw_loop.inc"
    return;
  }
#endif
  for (int j = 0; j < w; ++j) {
    const float t = 2.f / w * (x + j), s = 1.f - t * t;
    ker[j] = s > 0.f ? expf(beta * (sqrtf(s) - 1.f)) : 0.f;
  }
}

// The kernel's values along every axis about sample j, and where they start.
template <int dim, int w>
__device__ __forceinline__ void around(const Points &p, int j, float (&ker)[3][w],
                                       int (&start)[3]) {
  for (int d = 0; d < 3; ++d) {
    start[d] = 0;
    ker[d][0] = 1.f;
    if (d >= dim)
      continue;
    const float at = placed(radians(p, j, d), p.fine[d]);
    start[d] = (int)ceilf(at - w * 0.5f);
    kernel<w>(ker[d], (float)start[d] - at, p.sigma, p.beta);
  }
}

// --- onto the grid -----------------------------------------------------------

template <int dim, int w>
__global__ void k_spread(Points p, const cx *weights, const cx *samples,
                         cx *grid) {
  extern __shared__ int block[]; // real and imaginary parts in turn

  constexpr int half = (w + 1) / 2; // the bin's margin, as cuFINUFFT rounds it
  const int which = blockIdx.x % p.blocks, t = blockIdx.x / p.blocks;
  const int bin = read(p.bin_of + which);
  const int nth = which - read(p.block_of + bin);
  const int first = read(p.first + bin) + nth * p.per;
  const int left = read(p.held + bin) - nth * p.per;
  const int count = left < p.per ? left : p.per;

  int corner[3] = {0, 0, 0}, wide[3] = {1, 1, 1};
  for (int d = 0, rest = bin; d < dim; ++d) {
    const int bins = (p.fine[d] + p.bin[d] - 1) / p.bin[d];
    corner[d] = rest % bins * p.bin[d] - half;
    wide[d] = p.bin[d] + 2 * half;
    rest /= bins;
  }
  const int cells = wide[0] * wide[1] * wide[2];

  samples += t * p.count;
  grid += t * p.grid;

  auto sample = [&](int j) {
    cx v = read(samples + j);
    if (weighted(p, weights)) {
      const cx u = weight(p, weights, j);
      v = times(v, cx{u.x, -u.y});
    }
    return v;
  };

  float mine[2] = {0.f, 0.f};
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const cx v = sample(read(p.order + first + i));
    mine[0] += fabsf(v.x), mine[1] += fabsf(v.y);
  }
  // Their sum over the threads, in the block's memory before it is the block's:
  // in two steps, since 256 threads adding to one float wait for each other
  // longer than for all of this.
  float *parts = reinterpret_cast<float *>(block);
  constexpr int group = 32;
  const int me = threadIdx.x, threads = blockDim.x;
  parts[2 * me] = mine[0], parts[2 * me + 1] = mine[1];
  __syncthreads();
  if (me % group == 0) {
    for (int i = me + 1; i < me + group && i < threads; ++i)
      mine[0] += parts[2 * i], mine[1] += parts[2 * i + 1];
    parts[2 * me] = mine[0], parts[2 * me + 1] = mine[1];
  }
  __syncthreads();
  float whole[2] = {0.f, 0.f};
  for (int i = 0; i < threads; i += group)
    whole[0] += parts[2 * i], whole[1] += parts[2 * i + 1];
  __syncthreads();
  for (int i = threadIdx.x; i < cells; i += blockDim.x)
    block[2 * i] = block[2 * i + 1] = 0;
  __syncthreads();

  // The kernel is 1 at most, or some thousandths more as a polynomial of few
  // coefficients, hence not all of the 31 bits.  A sum too small for its inverse
  // is held at the scale there still is.
  constexpr float most = 2.1e9f;
  const float larger = whole[0] > whole[1] ? whole[0] : whole[1];
  const float sum = larger < 1e-28f ? 1e-28f : larger;
  const float to = most / sum, back = sum / most;

  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const int j = read(p.order + first + i);
    float ker[3][w];
    int start[3];
    around<dim, w>(p, j, ker, start);
    const cx v = sample(j);
#ifdef MRLANG_SEPARABLE_POINTS
    mrlang_sampling::Window<dim, w>{ker, start}.spread(
        wide, corner, v, to, [&](int cell, float re, float im) {
          atomicAdd(block + 2 * cell, rounded(re));
          atomicAdd(block + 2 * cell + 1, rounded(im));
        });
#else
    const int base = ((dim > 2 ? start[2] - corner[2] : 0) * wide[1] +
                      (dim > 1 ? start[1] - corner[1] : 0)) * wide[0] + start[0] - corner[0];
    for (int z = 0; z < (dim > 2 ? w : 1); ++z)
      for (int y = 0; y < (dim > 1 ? w : 1); ++y) {
        const float f = to * (dim > 2 ? ker[2][z] : 1.f) * (dim > 1 ? ker[1][y] : 1.f);
        const float re = v.x * f, im = v.y * f;
        int *line = block + 2 * (base + (z * wide[1] + y) * wide[0]);
        for (int x = 0; x < w; ++x) {
          atomicAdd(line + 2 * x, rounded(re * ker[0][x]));
          atomicAdd(line + 2 * x + 1, rounded(im * ker[0][x]));
        }
      }
#endif
  }
  __syncthreads();

  const float all = whole[0] + whole[1];
  const bool lost = !(all < INFINITY); // infinite, or not a number
  for (int i = threadIdx.x; i < cells; i += blockDim.x) {
    const int re = block[2 * i], im = block[2 * i + 1];
    if (re == 0 && im == 0 && !lost)
      continue; // no sample came here
    int rest = i, stride = 1, at = 0;
    for (int d = 0; d < dim; ++d) {
      int k = rest % wide[d] + corner[d];
      rest /= wide[d];
      k = k < 0 ? k + p.fine[d] : (k >= p.fine[d] ? k - p.fine[d] : k);
      at += k * stride;
      stride *= p.fine[d];
    }
    if (at >= p.grid) // the last bin may reach beyond the grid's end
      continue;
    atomicAdd(&grid[at].x, lost ? all - all : re * back);
    atomicAdd(&grid[at].y, lost ? all - all : im * back);
  }
}

// --- off the grid ------------------------------------------------------------

template <int dim, int w>
__global__ void k_gather(Points p, const cx *weights, const cx *grid,
                         cx *samples, bool add) {
  const int blocks = (int)((p.count + blockDim.x - 1) / blockDim.x);
  const int t = blockIdx.x / blocks;
  const int64_t i = (int64_t)(blockIdx.x % blocks) * blockDim.x + threadIdx.x;
  if (i >= p.count)
    return;

  grid += t * p.grid;
  samples += t * p.count;
  const int j = read(p.order + i);
  float ker[3][w];
  int start[3];
  around<dim, w>(p, j, ker, start);
#ifdef MRLANG_SEPARABLE_POINTS
  cx sum = mrlang_sampling::Window<dim, w>{ker, start}.template gather<cx>(
      p.fine, [&](int cell) { return read(grid + cell); });
#else
  int xs[w];
  for (int d = 0; d < dim; ++d)
    start[d] += start[d] < 0 ? p.fine[d] : 0;
  for (int x = 0; x < w; ++x)
    xs[x] = start[0] + x - (start[0] + x >= p.fine[0] ? p.fine[0] : 0);

  cx sum = {0.f, 0.f};
  for (int z = 0; z < (dim > 2 ? w : 1); ++z) {
    const int iz = dim > 2 ? start[2] + z - (start[2] + z >= p.fine[2] ? p.fine[2] : 0) : 0;
    cx plane = {0.f, 0.f};
    for (int y = 0; y < (dim > 1 ? w : 1); ++y) {
      const int iy = dim > 1 ? start[1] + y - (start[1] + y >= p.fine[1] ? p.fine[1] : 0) : 0;
      const cx *line = grid + (iz * (dim > 1 ? p.fine[1] : 1) + iy) * p.fine[0];
      cx row = {0.f, 0.f};
      for (int x = 0; x < w; ++x) {
        const cx v = read(line + xs[x]);
        row.x += v.x * ker[0][x], row.y += v.y * ker[0][x];
      }
      const float k = dim > 1 ? ker[1][y] : 1.f;
      plane.x += row.x * k, plane.y += row.y * k;
    }
    const float k = dim > 2 ? ker[2][z] : 1.f;
    sum.x += plane.x * k, sum.y += plane.y * k;
  }
#endif

  if (weighted(p, weights))
    sum = times(sum, weight(p, weights, j));
  if (add)
    sum.x += samples[j].x, sum.y += samples[j].y;
  samples[j] = sum;
}

// --- which points of the grid they touch --------------------------------------

// A bit for every four neighbours along x, as `Grid::seen` (lines/grid.cuh) reads them.
inline size_t touched_bytes(size_t x, size_t y, size_t z) {
  return (x + 127) / 128 * y * z * sizeof(unsigned);
}

template <int w> __global__ void k_touch(Points p, unsigned *bits) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.count)
    return;
  const int j = read(p.order + i), row = (p.fine[0] + 127) / 128;
  int start[3], units[w], count = 0;
  for (int d = 0; d < 3; ++d) {
    start[d] = (int)ceilf(placed(radians(p, j, d), p.fine[d]) - w * 0.5f);
    start[d] += start[d] < 0 ? p.fine[d] : 0;
  }
  for (int x = 0; x < w; ++x) {
    const int at = start[0] + x - (start[0] + x >= p.fine[0] ? p.fine[0] : 0);
    if (count == 0 || units[count - 1] != at / 4)
      units[count++] = at / 4;
  }
  for (int z = 0; z < w; ++z) {
    const int iz = start[2] + z - (start[2] + z >= p.fine[2] ? p.fine[2] : 0);
    for (int y = 0; y < w; ++y) {
      const int iy = start[1] + y - (start[1] + y >= p.fine[1] ? p.fine[1] : 0);
      unsigned *line = bits + (iz * p.fine[1] + iy) * row;
      for (int x = 0; x < count; ++x) {
        const unsigned bit = 1u << units[x] % 32;
        // Neighbours can set any bit of this word concurrently. An
        // ordinary load to skip a redundant OR races with their writes.
        atomicOr(line + units[x] / 32, bit);
      }
    }
  }
}

// --- how they are started ----------------------------------------------------

inline size_t shared_bytes(const Points &p) {
  size_t cells = 1;
  for (int d = 0; d < p.dim; ++d)
    cells *= p.bin[d] + (p.width + 1) / 2 * 2;
  return cells * 2 * sizeof(int);
}

template <int dim, int w>
void spread_launched(const Points &p, const cx *weights, const cx *samples,
                     cx *grid, int transforms, int threads, cudaStream_t s) {
  // The block, or first a number and its partner from each thread.
  const int room = (int)std::max(shared_bytes(p), threads * 2 * sizeof(float));
#ifndef MRLANG_CARD_ON_HOST
  cudaFuncSetAttribute(k_spread<dim, w>, cudaFuncAttributeMaxDynamicSharedMemorySize, room);
  cudaFuncAttributes most; // threads that its registers leave room for
  if (cudaFuncGetAttributes(&most, k_spread<dim, w>) == cudaSuccess)
    threads = std::min(threads, most.maxThreadsPerBlock);
#endif
  k_spread<dim, w><<<p.blocks * transforms, threads, room, s>>>(p, weights, samples, grid);
}

template <int dim, int w>
void gather_launched(const Points &p, const cx *weights, const cx *grid,
                     cx *samples, bool add, int transforms, cudaStream_t s) {
  const int blocks = (int)((p.count + kThreads - 1) / kThreads);
  k_gather<dim, w><<<blocks * transforms, kThreads, 0, s>>>(p, weights, grid, samples, add);
}

// f<dim, width>() for the plan's own; false where that width is not here.
template <int dim, int w = 2, class F> bool by_width(int width, F f) {
  if constexpr (w > kWidest) {
    return false;
  } else {
    if (width != w)
      return by_width<dim, w + 1>(width, f);
    f(std::integral_constant<int, dim>(), std::integral_constant<int, w>());
    return true;
  }
}

template <class F> bool by_shape(const Points &p, F f) {
  return p.dim == 1 ? by_width<1>(p.width, f)
         : p.dim == 2 ? by_width<2>(p.width, f) : by_width<3>(p.width, f);
}

// grid += the samples times the conjugate weights (null: none), spread.
inline bool spread(const Points &p, const cx *weights, const cx *samples,
                   cx *grid, int transforms, cudaStream_t s,
                   int threads = kThreads) {
  if (p.blocks == 0)
    return true; // no samples
  return by_shape(p, [&](auto dim, auto w) {
    spread_launched<dim(), w()>(p, weights, samples, grid, transforms, threads, s);
  });
}

// samples = (or +=) weights times the grid, read at the samples.
inline bool gather(const Points &p, const cx *weights, const cx *grid,
                   cx *samples, bool add, int transforms, cudaStream_t s) {
  if (p.count == 0)
    return true;
  return by_shape(p, [&](auto dim, auto w) {
    gather_launched<dim(), w()>(p, weights, grid, samples, add, transforms, s);
  });
}

// The bits of a volume's grid, from zeros.
inline bool touch(const Points &p, unsigned *bits, cudaStream_t s) {
  if (p.count == 0)
    return true;
  return by_width<3>(p.width, [&](auto, auto w) {
    k_touch<w()><<<(unsigned)((p.count + kThreads - 1) / kThreads), kThreads, 0, s>>>(p, bits);
  });
}

} // namespace mrlang_points

#ifdef MRLANG_CARD_ON_HOST
// For the tests, with the image's side over every point of a grid, in the
// place of cuFFT's callbacks.
#include "nufft_fine.cuh"

extern "C" int points_spread(const mrlang_points::Points *p, const float2 *weights,
                             const float2 *samples, float2 *grid, int transforms) {
  return mrlang_points::spread(*p, weights, samples, grid, transforms, nullptr);
}

extern "C" int points_gather(const mrlang_points::Points *p, const float2 *weights,
                             const float2 *grid, float2 *samples, int add, int transforms) {
  return mrlang_points::gather(*p, weights, grid, samples, add, transforms, nullptr);
}

extern "C" int points_touch(const mrlang_points::Points *p, unsigned *bits) {
  return mrlang_points::touch(*p, bits, nullptr);
}

extern "C" void fine_load(const mrlang_fine::Fine *a, float2 *grid) {
  for (unsigned i = 0; i < a->grid * a->batch; ++i)
    grid[i] = mrlang_fine::loaded(*a, i);
}

extern "C" void fine_store_pass(const mrlang_fine::Fine *a, const float2 *grid) {
  for (unsigned i = 0; i < a->voxels; ++i)
    mrlang_fine::store_voxel(*a, grid, i);
}

extern "C" void fine_store(const mrlang_fine::Fine *a, const float2 *grid) {
  for (unsigned i = 0; i < a->grid * a->batch; ++i)
    mrlang_fine::stored(*a, i, grid[i]);
}
#endif
