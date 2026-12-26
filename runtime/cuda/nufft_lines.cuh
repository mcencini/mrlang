// The transforms of a gridded product as passes along one axis, by the transform of
// the generated line kernels (lines/transform.h), in place in the fine grid:
//
//   forward   z: image * maps * scale / kernel into the columns of the grid it reaches
//             y: those columns in place;  x: all rows in place
//   adjoint   the same back, adding conj(maps) * scale / kernel into the image
//
// cuFFT with callbacks (nufft_fine.cuh) moves the whole grid in every pass, although
// the image fills 0.8 of an edge at an upsampling of 1.25 and half of it at 2.  It works
// in place too, so the peak is the same.  A40, one coil, ms, cuFFT and these: 256^3 on
// 320^3 forward 3.02 and 2.54, adjoint 3.28 and 2.82, 192^3 on 240^3 1.31 and 1.12,
// 1.36 and 1.28.  Whole products: 2 to 8 % less at 1.25, 20 to 29 % at 2.
#pragma once

#include <map>
#include <utility>
#include <vector>

#ifdef MRLANG_CARD_ON_HOST // the tests run a block's threads as threads
#define MRLANG_SYNC() __syncthreads()
#define __maxnreg__(n)
#endif

#include "lines/fits.h"
#include "lines/transform.h"
#include "lines/twiddles.h"
#include "nufft_fine.cuh"

namespace mrlang_fine {

using mrlang_lines::cplx;
using mrlang_lines::Light;
using mrlang_lines::Roots;
using mrlang_lines::Row;

// Where voxel i of an axis lies in the grid (frequency 0 first), and which voxel lies
// at k: the image's edge or more where there is none.
__device__ __forceinline__ unsigned lies(const Fine &a, int d, unsigned i) {
  const unsigned half = a.modes[d] / 2;
  return i >= half ? i - half : a.fine[d] - half + i;
}
__device__ __forceinline__ unsigned voxel_at(const Fine &a, int d, unsigned k) {
  const unsigned i = k + a.modes[d] / 2;
  return i >= (unsigned)a.fine[d] ? i - a.fine[d] : i;
}
__device__ __forceinline__ float kernel_at(const Fine &a, int d, unsigned i) {
  const unsigned half = a.modes[d] / 2;
  return a.kernel[d][i >= half ? i - half : half - i];
}

// The points of the grid that samples touch, a bit for four neighbours along x: a unit of
// the card's memory.  The others are neither written before the samples are read off the
// grid nor read after they were spread.  Null: all.
struct Touched {
  const unsigned *bits;

  static unsigned words(unsigned row) { return (row + 127) / 128; }
  static size_t bytes(size_t x, size_t y, size_t z) {
    return words((unsigned)x) * y * z * sizeof(unsigned);
  }
  __device__ __forceinline__ bool at(const Fine &a, unsigned x, unsigned y, unsigned z) const {
    if (!bits)
      return true;
    const unsigned row = (a.fine[0] + 127) / 128;
    return bits[(z * (unsigned)a.fine[1] + y) * row + x / 128] >> (x / 4 % 32) & 1;
  }
};

// T lines of `axis` side by side: along the image's x, or T rows.  Block `bx` of those
// and, in y and z, line `by` of the other axis.
template <int AXIS, bool FORWARD>
__global__ __maxnreg__(64) void k_lines(Fine a, Light l, const cplx *table, cplx *grid,
                                        unsigned T, Touched touched) {
  extern __shared__ __align__(16) unsigned char smem[];
  cplx *const turns = reinterpret_cast<cplx *>(smem);
  const unsigned N = a.fine[AXIS], n = a.modes[AXIS], tid = threadIdx.x;
  const unsigned nthreads = blockDim.x, by = blockIdx.y;
  const size_t row = a.fine[0], plane = row * a.fine[1];
  const size_t first = (size_t)blockIdx.x * T;
  const size_t lines = AXIS == 0 ? (size_t)a.fine[1] * a.fine[2] : a.modes[0];
  const Row Q = AXIS == 0 ? mrlang_lines::row_along(N, T) : mrlang_lines::row_across(T);
  cplx *const tile = turns + Roots::place(N - 1) + 1;

  for (unsigned k = tid; k < N; k += nthreads)
    turns[Roots::place(k)] = table[k];

  // Entry e of line c in the grid.
  const auto at = [&](unsigned c, unsigned e) -> cplx & {
    if (AXIS == 0)
      return grid[(first + c) * row + e];
    const unsigned x = lies(a, 0, (unsigned)first + c);
    return AXIS == 1 ? grid[by * plane + e * row + x]
                     : grid[e * plane + lies(a, 1, by) * row + x];
  };
  // Whether samples touch a point of a row.  The forward writes them all: leaving some out
  // gained nothing, and asking cost 4 % (A40, 240^3 and 320^3).
  const auto seen = [&](unsigned c, unsigned e) {
    const size_t line = first + c;
    return touched.at(a, e, (unsigned)(line % a.fine[1]), (unsigned)(line / a.fine[1]));
  };
  const float scale = AXIS == 2 ? a.scale / kernel_at(a, 1, by) : 1.f;
  const auto weight = [&](unsigned c, unsigned i) {
    return scale / (kernel_at(a, 0, (unsigned)first + c) * kernel_at(a, 2, i));
  };
  const auto place = [&](unsigned c, unsigned i) {
    return ((size_t)i * a.modes[1] + by) * a.modes[0] + first + c;
  };
  const cplx *const maps = reinterpret_cast<const cplx *>(a.maps);
  cplx *const image = reinterpret_cast<cplx *>(a.image);

  for (unsigned k = tid; k < N * T; k += nthreads) {
    const unsigned c = AXIS == 0 ? k / N : k % T, e = AXIS == 0 ? k % N : k / T;
    const unsigned i = voxel_at(a, AXIS, e);
    cplx v = mrlang_lines::czero();
    if (first + c >= lines || (FORWARD && i >= n)) {
      ; // no line there, or nothing on it yet
    } else if (FORWARD && AXIS == 2) {
      v = image[place(c, i)];
      if (maps)
        v = mrlang_lines::cmul(v, maps[place(c, i)]);
      v = mrlang_lines::cscale(v, weight(c, i));
    } else if (AXIS != 0 || seen(c, e)) {
      v = at(c, e);
    }
    tile[(size_t)(FORWARD ? e : spot(l, e)) * Q + c] = v;
  }
  __syncthreads();

  if (FORWARD)
    mrlang_lines::forward(tile, Q, T, l, Roots{turns}, N, tid, nthreads);
  else
    mrlang_lines::inverse(tile, Q, T, l, Roots{turns}, N, tid, nthreads);

  for (unsigned k = tid; k < N * T; k += nthreads) {
    const unsigned c = AXIS == 0 ? k / N : k % T, e = AXIS == 0 ? k % N : k / T;
    const unsigned i = voxel_at(a, AXIS, e);
    if (first + c >= lines || (!FORWARD && i >= n))
      continue;
    cplx v = tile[(size_t)(FORWARD ? spot(l, e) : e) * Q + c];
    if (FORWARD || AXIS != 2) {
      at(c, e) = v;
      continue;
    }
    cplx &to = image[place(c, i)];
    if (maps)
      v = mrlang_lines::cmulc(v, maps[place(c, i)]);
    v = mrlang_lines::cscale(v, weight(c, i));
    to = a.add ? mrlang_lines::cadd(v, to) : v;
  }
}

// Zeros where samples will be spread, in every grid of a batch.
__global__ void k_clear(Fine a, cplx *grid, Touched touched) {
  const unsigned N = a.fine[0], y = blockIdx.x % a.fine[1], z = blockIdx.x / a.fine[1] % a.fine[2];
  for (unsigned x = threadIdx.x; x < N; x += blockDim.x)
    if (touched.at(a, x, y, z))
      grid[(size_t)blockIdx.x * N + x] = mrlang_lines::czero();
}

// The table of an edge's length on a card, kept for the process.  Null: no memory.
inline const cplx *turns_of(int device, unsigned N) {
#ifdef MRLANG_CARD_ON_HOST
  static std::map<unsigned, std::vector<cplx>> held;
  return held.try_emplace(N, mrlang_lines::table_of(N)).first->second.data();
#else
  static std::map<std::pair<int, unsigned>, cplx *> kept; // under `transforms_lock`
  cplx *&table = kept[{device, N}];
  if (table)
    return table;
  const auto host = mrlang_lines::table_of(N);
  if (cudaMalloc(&table, N * sizeof(cplx)) != cudaSuccess ||
      cudaMemcpy(table, host.data(), N * sizeof(cplx), cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(table);
    cudaGetLastError();
    table = nullptr;
  }
  return table;
#endif
}

// Whether a small grid that the image fills well is left to cuFFT.  A40, 8 coils, time
// of these passes over cuFFT's, forward / adjoint, at an upsampling of 1.25: 32^3 1.72 /
// 1.48, 64^3 1.28 / 1.12, 96^3 1.03 / 0.94, 128^3 0.92 / 0.90, 192^3 0.91 / 0.94; at 2:
// 32^3 1.02 / 1.01, 64^3 0.60 / 0.68, 192^3 0.56 / 0.56.
inline bool small_and_full(const int fine[3], const int64_t modes[3]) {
#ifdef MRLANG_CARD_ON_HOST // tests of these passes are small
  return false;
#else
  const int64_t grid = (int64_t)fine[0] * fine[1] * fine[2];
  return grid < (1 << 21) && 3 * modes[0] * modes[1] * modes[2] > grid;
#endif
}

// Whether a grid is transformed so: three axes of lengths the short kernel takes, and
// an image no larger.
inline bool by_lines(int dim, const int fine[3], const int64_t modes[3], int device) {
  if (dim != 3 || small_and_full(fine, modes))
    return false;
  for (int d = 0; d < 3; ++d) {
    mrlang_lines::Length l;
    if (fine[d] > 1024 || modes[d] > fine[d] || modes[d] < 2 ||
        !mrlang_lines::length_of((unsigned)fine[d], &l) || !mrlang_lines::is_light(l) ||
        !mrlang_lines::tile_of((unsigned)fine[d]) || !turns_of(device, (unsigned)fine[d]))
      return false;
  }
  return true;
}

#ifdef MRLANG_CARD_ON_HOST
constexpr int kLineThreads = 32;
#else
constexpr int kLineThreads = 256;
#endif

template <int AXIS, bool FORWARD>
inline void line_launch(const Fine &a, cplx *grid, int device, cudaStream_t s,
                        const unsigned *touched = nullptr) {
  const unsigned N = a.fine[AXIS];
  Light l;
  mrlang_lines::length_of(N, &l);
  // The best on an A40 of 16 or 8 columns, 8, 4 or 2 rows, 128 or 256 threads, at 320
  // and at 240: within 2 %.
  const unsigned most = AXIS == 0 ? 4 : FORWARD ? 8 : 16;
  const unsigned fits = AXIS == 0 ? mrlang_lines::row_tile_of(N) : mrlang_lines::tile_of(N);
  const unsigned T = fits < most ? fits : most;
  const size_t across = AXIS == 0 ? (size_t)a.fine[1] * a.fine[2] : a.modes[0];
  const unsigned down = AXIS == 0 ? 1 : AXIS == 1 ? a.fine[2] : a.modes[1];
  const dim3 blocks((unsigned)((across + T - 1) / T), down);
  const size_t shared = mrlang_lines::shared_of(N, T);
  k_lines<AXIS, FORWARD><<<blocks, kLineThreads, shared, s>>>(a, l, turns_of(device, N), grid, T,
                                                      Touched{touched});
}

inline void clear(const Fine &a, cx *grid, const unsigned *touched, cudaStream_t s) {
  k_clear<<<a.items * a.fine[1] * a.fine[2], 128, 0, s>>>(
      a, reinterpret_cast<cplx *>(grid), Touched{touched});
}

// One coil: `a` as for the callbacks, of one item.
inline void lines(const Fine &a, cx *grid, bool forward, int device, cudaStream_t s,
                  const unsigned *touched = nullptr) {
  cplx *const g = reinterpret_cast<cplx *>(grid);
  if (forward) {
    line_launch<2, true>(a, g, device, s);
    line_launch<1, true>(a, g, device, s);
    line_launch<0, true>(a, g, device, s);
  } else {
    line_launch<0, false>(a, g, device, s, touched);
    line_launch<1, false>(a, g, device, s);
    line_launch<2, false>(a, g, device, s);
  }
}

} // namespace mrlang_fine
