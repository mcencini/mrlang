// The transforms of a gridded product in two trips over the grid in place of three
// (nufft_lines.cuh has those).  The y axis has no trip of its own: with y = r + S m and
// frequency k = j + F l, N = F S,
//
//   X[j + F l] = sum_r w_S^(r l)  w_N^(r j)  sum_m w_F^(m j) x[r + S m]
//                \-- 2nd trip --/ \------------ 1st trip --------------/
//
// a thread takes F or S values of y in its registers, before the lines along the other
// axis of the trip, x or z.  The adjoint is the same backwards.  Between the trips
// frequency j of part r waits in row j + F r of its plane, so that a trip writes the rows
// it read.  The image, the maps and the kernel are in the trip along z of the forward,
// which is its first, and in the trip along x of the adjoint, its last (IMAGE): there and
// there alone whole sectors of 32 bytes are read and written on both sides.
#pragma once

#include "lines/short.h"
#include "nufft_lines.cuh"

namespace mrlang_fine {

// V values of y, and lines along z for T places of x (Z) or whole rows (not Z).
template <int V, int T, bool Z, bool FORWARD>
__global__ __maxnreg__(128) void k_trip(Fine a, Light l, const cplx *table, const cplx *along,
                                        cplx *grid, Touched touched) {
  using namespace mrlang_lines;
  extern __shared__ __align__(16) unsigned char smem[];
  cplx *const turns = reinterpret_cast<cplx *>(smem);
  constexpr bool IMAGE = Z == FORWARD;
  constexpr int axis = Z ? 2 : 0;
  constexpr unsigned lines = V * T;
  const unsigned N = a.fine[axis], n = a.modes[axis], tid = threadIdx.x, nthreads = blockDim.x;
  // The other factor of y; which of its parts; the places across: x by T, or a plane.
  const unsigned other = a.fine[1] / V, part = blockIdx.y;
  const unsigned across = Z ? blockIdx.x * T : blockIdx.x;
  // Before the image's trip only its voxels of the other axis are there.
  const unsigned wide = IMAGE ? a.modes[2 - axis] : a.fine[2 - axis];
  const size_t row = a.fine[0], plane = row * a.fine[1];
  const Row Q = Z ? row_across(lines) : row_along(N, lines);
  cplx *const tile = turns + Roots::place(N - 1) + 1;
  const cplx *const maps = reinterpret_cast<const cplx *>(a.maps);
  cplx *const image = reinterpret_cast<cplx *>(a.image);

  for (unsigned k = tid; k < N; k += nthreads)
    turns[Roots::place(k)] = table[k];

  // Value v of y, column c, place e along the lines, as the grid has it.
  const auto at = [&](unsigned v, unsigned c, unsigned e) -> cplx & {
    const unsigned y = IMAGE ? v + V * part : part + other * v;
    const unsigned beside = IMAGE ? lies(a, 2 - axis, across + c) : across + c;
    return grid[(Z ? e : beside) * plane + y * row + (Z ? beside : e)];
  };
  // Whether samples touch it.  Between the trips every place counts.
  const auto seen = [&](unsigned v, unsigned c, unsigned e) {
    return IMAGE || touched.at(a, Z ? across + c : e, part + other * v, Z ? e : across + c);
  };
  // `each` for value m of y, column c, place e where the image has a voxel: which, and
  // what the kernel asks for there.
  const auto pixel = [&](unsigned m, unsigned c, unsigned e, auto each) {
    const unsigned i = voxel_at(a, axis, e), y = voxel_at(a, 1, part + other * m);
    if (i >= n || y >= (unsigned)a.modes[1] || across + c >= wide)
      return;
    const unsigned x = Z ? across + c : i, z = Z ? i : across + c;
    each(((size_t)z * a.modes[1] + y) * a.modes[0] + x,
         a.scale / (kernel_at(a, 0, x) * kernel_at(a, 1, y) * kernel_at(a, 2, z)));
  };

  if (FORWARD) {
    for (unsigned k = tid; k < N * T; k += nthreads) {
      const unsigned c = k % T, e = k / T;
      cplx v[V];
      MRLANG_UNROLL
      for (unsigned m = 0; m < V; ++m)
        v[m] = czero();
      if (voxel_at(a, axis, e) < n && across + c < wide) {
        MRLANG_UNROLL
        for (unsigned m = 0; m < V; ++m) {
          if constexpr (IMAGE)
            pixel(m, c, e, [&](size_t from, float by) {
              v[m] = cscale(maps ? cmul(image[from], maps[from]) : image[from], by);
            });
          else
            v[m] = at(m, c, e);
        }
        brief<V, -1>::run(v);
      }
      MRLANG_UNROLL
      for (unsigned j = 0; j < V; ++j)
        tile[(size_t)e * Q + j * T + c] = IMAGE ? cmul(v[j], along[part * j]) : v[j];
    }
    __syncthreads();
    forward(tile, Q, lines, l, Roots{turns}, N, tid, nthreads);
  }

  // The frequencies, neighbours in the grid by neighbouring threads.
  for (unsigned k = tid; k < N * lines; k += nthreads) {
    const unsigned c = Z ? k % lines : k / N, e = Z ? k / lines : k % N;
    if (across + c % T >= wide)
      continue;
    cplx &there = at(c / T, c % T, e), &here = tile[(size_t)spot(l, e) * Q + c];
    const bool some = seen(c / T, c % T, e);
    if (!FORWARD)
      here = some ? there : czero();
    else if (some)
      there = here;
  }
  if (FORWARD)
    return;

  __syncthreads();
  inverse(tile, Q, lines, l, Roots{turns}, N, tid, nthreads);
  for (unsigned k = tid; k < N * T; k += nthreads) {
    const unsigned c = k % T, e = k / T;
    if (voxel_at(a, axis, e) >= n || across + c >= wide)
      continue;
    cplx v[V];
    MRLANG_UNROLL
    for (unsigned j = 0; j < V; ++j) {
      v[j] = tile[(size_t)e * Q + j * T + c];
      if (IMAGE)
        v[j] = cmulc(v[j], along[part * j]);
    }
    brief<V, 1>::run(v);
    MRLANG_UNROLL
    for (unsigned r = 0; r < V; ++r)
      (IMAGE ? tile[(size_t)e * Q + r * T + c] : at(r, c, e)) = v[r];
  }
  if (!IMAGE)
    return;

  // The voxels by way of the tile, one a thread: V of them with their weights do not fit
  // a thread's registers (A40, 192^3: 0.76 ms in place of 0.61).
  __syncthreads();
  for (unsigned k = tid; k < N * V; k += nthreads) {
    const unsigned m = k / N, e = k % N;
    pixel(m, 0, e, [&](size_t to, float by) {
      cplx v = tile[(size_t)e * Q + m];
      if (maps)
        v = cmulc(v, maps[to]);
      v = cscale(v, by);
      image[to] = a.add ? cadd(v, image[to]) : v;
    });
  }
}

#ifdef MRLANG_CARD_ON_HOST
constexpr int kTripThreads = 32, kFewerThreads = 32;
#else
constexpr int kTripThreads = 512, kFewerThreads = 256;
#endif

// What a block of `lines` of N holds, turns included.
inline size_t trip_shared(unsigned N, unsigned lines) {
  return mrlang_lines::shared_of(N, lines) + sizeof(cplx) * N / 16;
}

// The shared memory a block may ask for.
inline size_t shared_most(int device) {
#ifdef MRLANG_CARD_ON_HOST
  return 101376;
#else
  static std::map<int, int> known; // under `transforms_lock`
  int &most = known[device];
  if (!most && cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
                   cudaSuccess) {
    cudaGetLastError();
    most = 1;
  }
  return (size_t)most;
#endif
}

constexpr int kAcross = 4; // columns of a trip along z: a sector of 32 bytes

template <int V, bool Z, bool FORWARD>
inline void trip(const Fine &a, cplx *grid, int device, cudaStream_t s, const unsigned *touched) {
  constexpr int axis = Z ? 2 : 0, T = Z ? kAcross : 1;
  Light l;
  mrlang_lines::length_of(a.fine[axis], &l);
  const size_t shared = trip_shared(a.fine[axis], V * T);
#ifndef MRLANG_CARD_ON_HOST
  cudaFuncSetAttribute(k_trip<V, T, Z, FORWARD>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       (int)shared);
#endif
  // Short rows of the forward that leave most of their writes out gain nothing from 512
  // (A40: 24 rows of 240 0.36 ms for 0.43, 36 of 320 1.37 for 0.98).
  const bool few = FORWARD && !Z && touched && a.fine[0] * V < 8192;
  const int threads = few ? kFewerThreads : kTripThreads;
  const unsigned wide = Z == FORWARD ? a.modes[2 - axis] : a.fine[2 - axis];
  const dim3 blocks((wide + T - 1) / T, a.fine[1] / V);
  k_trip<V, T, Z, FORWARD><<<blocks, threads, shared, s>>>(
      a, l, turns_of(device, a.fine[axis]), turns_of(device, a.fine[1]), grid, Touched{touched});
}

// `go` with the first of the lengths that is `v`.
template <class Go, int... V>
inline bool of_length(int v, std::integer_sequence<int, V...>, Go go) {
  return ((v == V && (go(std::integral_constant<int, V>{}), true)) || ...);
}

using ByColumns = std::integer_sequence<int, 8, 9, 10>;
using ByRows = std::integer_sequence<int, 20, 24, 25, 27, 30, 32>;

// How many values of y go with the columns, the rest with the rows; 0: three trips, on a
// card whose blocks have less memory or for a y that does not split so.  A40, 240^3, ms:
// forward 10 x 24 0.96, 12 x 20 0.98, adjoint 8 x 30 1.18, 10 x 24 1.22, by three trips
// 1.25 and 1.32.  320 along all three does not fit: 16 x 20 of 2 columns took 2.9 and
// 3.3 for 2.6 and 2.8.
inline int split(const Fine &a, bool forward, int device, bool touched) {
  const size_t most = shared_most(device);
  int best = 0;
  for (int v = 8; v <= 10; ++v) {
    const int w = a.fine[1] / v;
    if (a.fine[1] % v == 0 && of_length(w, ByRows{}, [](auto) {}) &&
        trip_shared(a.fine[2], v * kAcross) <= most && trip_shared(a.fine[0], w) <= most &&
        (forward || !best))
      best = v;
  }
  // Without `touched` most adjoints lose by it, some 4 % (A40, 160^3, 200^3, 300^3).
  if (!forward && !touched && (best != 8 || a.fine[1] / best < 27))
    return 0;
  return best;
}

// One coil as `lines`, or false.
inline bool trips(const Fine &a, cx *grid, bool forward, int device, cudaStream_t s,
                  const unsigned *touched) {
  const int v = split(a, forward, device, touched != nullptr);
  if (!v)
    return false;
  cplx *const g = reinterpret_cast<cplx *>(grid);
  const auto along = [&](auto f) {
    of_length(v, ByColumns{}, [&](auto n) { trip<n(), true, f()>(a, g, device, s, touched); });
  };
  const auto rows = [&](auto f) {
    of_length(a.fine[1] / v, ByRows{},
              [&](auto n) { trip<n(), false, f()>(a, g, device, s, touched); });
  };
  if (forward)
    along(std::true_type{}), rows(std::true_type{});
  else
    along(std::false_type{}), rows(std::false_type{});
  return true;
}

} // namespace mrlang_fine
