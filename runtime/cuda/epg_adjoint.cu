// ../epg_adjoint.h on NVIDIA cards: a thread holds one voxel, its states on
// the thread's stack and the states kept for the way back in the caller's
// memory, interleaved over the voxels of a launch.
//
// Every thread walks the same rows, so a warp adds up its voxels before it
// writes.  Each warp has its own sums: no atomics, and the same input gives
// the same bits.

#include <cuda_runtime.h>

#include "../epg_adjoint_pools.h"
#include "fitted.h"

using namespace mrlang_epg;

namespace {

constexpr int WIDTH = 128; // threads per block, at most: fewer where the card holds more so

template <class N> struct Card {
  static constexpr bool REMEMBERS = false; // a look-up costs less than the memory
  int64_t voxel, slot, stride;             // of the tissue; in the launch; voxels of it
  bool live;                               // not a repetition of the last voxel
  double *totals;                          // this warp's
  float *kept;

  template <class>
  __device__ __forceinline__ N read(const float *map, const float *direction) const {
    return Traits<N>::make(map[voxel], direction ? direction[voxel] : 0.0f);
  }
  template <class>
  __device__ __forceinline__ void readPair(const Problem &p, int64_t row, N &re, N &im) const {
    const int64_t at = 2 * (row * p.voxels + voxel);
    const float *v = p.cotangent, *d = p.cotangent_direction;
    const bool moves = live && d;
    re = Traits<N>::make(live ? v[at] : 0.0f, moves ? d[at] : 0.0f);
    im = Traits<N>::make(live ? v[at + 1] : 0.0f, moves ? d[at + 1] : 0.0f);
  }
  __device__ __forceinline__ static float wrap(float x) { return x - rintf(x); }
  __device__ __forceinline__ static Dual<float> wrap(Dual<float> x) { return {wrap(x.v), x.d}; }

  /// The knots around `place`, which becomes the distance from the first.
  __device__ __forceinline__ static float gather(const float *table, int64_t knots, float &place,
                                                 float *near, float *slope0, float *far,
                                                 float *slope1) {
    const float last = static_cast<float>(knots - 1);
    const float inside = place <= last ? 1.0f : 0.0f;
    const float at = fmaxf(0.0f, fminf(place, last));
    const int64_t knot = min(static_cast<int64_t>(at), knots - 2);
    place = at - static_cast<float>(knot);
    table += 8 * knot;
    for (int c = 0; c < 4; ++c)
      near[c] = table[c], slope0[c] = table[4 + c], far[c] = table[8 + c],
      slope1[c] = table[12 + c];
    return inside;
  }
  __device__ __forceinline__ static float gather(const float *table, int64_t knots,
                                                 Dual<float> &place, float *near, float *slope0,
                                                 float *far, float *slope1) {
    const float inside = gather(table, knots, place.v, near, slope0, far, slope1);
    place.d *= inside;
    return inside;
  }

  static constexpr int PARTS = Traits<N>::PARTS;

  __device__ __forceinline__ float *place(int64_t at, int c, int components, int64_t states) const {
    return kept + (at * components + c) * states * PARTS * stride + slot;
  }
  __device__ __forceinline__ void keep(int64_t to, const N *x, int components, int64_t states,
                                       int64_t held) {
    for (int c = 0; c < components; ++c) {
      float *at = place(to, c, components, states);
      for (int64_t k = 0; k < held; ++k)
        for (int part = 0; part < PARTS; ++part, at += stride)
          *at = Traits<N>::part(x[c * states + k], part);
    }
  }
  __device__ __forceinline__ void fetch(int64_t from, N *x, int components, int64_t states,
                                        int64_t held) {
    for (int c = 0; c < components; ++c) {
      const float *at = place(from, c, components, states);
      for (int64_t k = 0; k < held; ++k, at += PARTS * stride)
        x[c * states + k] = Traits<N>::make(at[0], PARTS > 1 ? at[stride] : 0.0f);
    }
  }
  /// The same for one number, order k of component c.
  __device__ __forceinline__ void keep(int64_t to, int c, int components, int64_t states, int64_t k,
                                       const N &v) {
    float *at = place(to, c, components, states) + k * PARTS * stride;
    for (int part = 0; part < PARTS; ++part)
      at[part * stride] = Traits<N>::part(v, part);
  }
  __device__ __forceinline__ void fetch(int64_t from, int c, int components, int64_t states,
                                        int64_t k, N &v) {
    const float *at = place(from, c, components, states) + k * PARTS * stride;
    v = Traits<N>::make(at[0], PARTS > 1 ? at[stride] : 0.0f);
  }
  __device__ __forceinline__ void total(int64_t at, N v) {
    for (int part = 0; part < PARTS; ++part) {
      float f = Traits<N>::part(v, part);
      for (int apart = 16; apart > 0; apart /= 2)
        f += __shfl_xor_sync(0xffffffffu, f, apart);
      if ((threadIdx.x & 31) == 0)
        totals[at * PARTS + part] += f;
    }
  }
  template <class> __device__ __forceinline__ N exchange(const Problem &p, int64_t entry) const {
    const int64_t at = entry * p.wide + voxel;
    return Traits<N>::make(p.exchange[at], p.exchange_direction ? p.exchange_direction[at] : 0.0f);
  }
  __device__ __forceinline__ void give(const Problem &p, int64_t entry, N v) const {
    if (live)
      for (int part = 0; part < PARTS; ++part)
        p.by_exchange[(part * p.intervals * entries(p) + entry) * p.wide + voxel] +=
            Traits<N>::part(v, part);
  }
  /// Adds to a row of (parts, rows, voxels).
  __device__ __forceinline__ void gain(float *to, int64_t rows, int64_t voxels, int64_t row,
                                       N v) const {
    if (live)
      for (int part = 0; part < PARTS; ++part)
        to[(part * rows + row) * voxels + voxel] += Traits<N>::part(v, part);
  }
  __device__ __forceinline__ void write(const Problem &p, int which, N v) const {
    if (live)
      for (int part = 0; part < PARTS; ++part)
        p.by_tissue[(part * TISSUE + which) * p.voxels + voxel] = Traits<N>::part(v, part);
  }
};

template <class N, class S, int COMPONENTS, int CAPACITY>
__global__ void k_adjoint(Problem p, int64_t first, int64_t count, int64_t stride) {
  const int64_t slot = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t numbers = (PER_ROW * p.rows + PER_SAMPLE * p.samples) * Traits<N>::PARTS;
  Card<N> env{first + (slot < count ? slot : count - 1), slot,        stride, slot < count,
              p.by_train + slot / 32 * numbers,          p.trajectory};
  N x[COMPONENTS * CAPACITY], y[COMPONENTS * CAPACITY], damp[4 * CAPACITY];
  N cotangent[2 * 8];
  // Its values, which few trains need, stay on the stack: the registers are the
  // states'.
  N *slow = damp;
#ifdef __CUDA_ARCH__
  asm volatile("" : "+l"(slow));
#endif
  S sweep{p, env, x, y, slow, cotangent, nullptr};
  run(sweep);
}

template <class N, class S, int COMPONENTS, int CAPACITY>
void launch(const Problem &p, int64_t at_once, cudaStream_t stream) {
  static thread_local int device = -1;
  static thread_local mrlang::Fitted fitted;
  int here = 0;
  if (cudaGetDevice(&here) || here != device)
    fitted = mrlang::Fitted(k_adjoint<N, S, COMPONENTS, CAPACITY>), device = here;
  const int64_t stride = (at_once + WIDTH - 1) / WIDTH * WIDTH;
  for (int64_t first = 0; first < p.voxels; first += at_once) {
    const int64_t count = p.voxels - first < at_once ? p.voxels - first : at_once;
    const int threads = fitted.block(count, WIDTH);
    const dim3 blocks(static_cast<unsigned>((count + threads - 1) / threads));
    k_adjoint<N, S, COMPONENTS, CAPACITY><<<blocks, threads, 0, stream>>>(p, first, count, stride);
  }
}

/// DONE: the orders that are served elsewhere.
template <class N, class S, int COMPONENTS, int DONE = 0>
void sized(const Problem &p, int64_t at_once, cudaStream_t stream) {
  if constexpr (DONE < 12)
    if (p.states <= 12)
      return launch<N, S, COMPONENTS, 12>(p, at_once, stream);
  if constexpr (DONE < 24)
    if (p.states <= 24)
      return launch<N, S, COMPONENTS, 24>(p, at_once, stream);
  launch<N, S, COMPONENTS, 64>(p, at_once, stream);
}

/// One pool: its states in registers where there are enough, for x and y 144 numbers.
template <class N, int SETS, bool SHAPED>
void held(const Problem &p, int64_t at_once, cudaStream_t stream) {
  constexpr int WIDE = SETS * WHICH;
  if constexpr (Traits<N>::PARTS == 1) {
    if (p.states <= 12)
      return launch<N, Sweep<N, SETS, SHAPED, Card<N>, 12>, WIDE, 12>(p, at_once, stream);
    if constexpr (SETS == 1)
      if (p.states <= 24)
        return launch<N, Sweep<N, SETS, SHAPED, Card<N>, 24>, WIDE, 24>(p, at_once, stream);
  }
  constexpr int DONE = Traits<N>::PARTS > 1 ? 0 : SETS == 1 ? 24 : 12;
  sized<N, Sweep<N, SETS, SHAPED, Card<N>>, WIDE, DONE>(p, at_once, stream);
}

template <class N> void pick(const Problem &p, int64_t at_once, cudaStream_t stream) {
  using Env = Card<N>;
  if (p.pools == 5) // these two always with a semisolid pool
    sized<N, PooledSweep<N, 5, true, Env>, 32>(p, at_once, stream);
  else if (p.pools == 3)
    sized<N, PooledSweep<N, 3, true, Env>, 20>(p, at_once, stream);
  else if (p.pools == 2 && p.semisolid)
    sized<N, PooledSweep<N, 2, true, Env>, 14>(p, at_once, stream);
  else if (p.pools == 2)
    sized<N, PooledSweep<N, 2, false, Env>, 12>(p, at_once, stream);
  else if (p.pools == 1)
    sized<N, PooledSweep<N, 1, true, Env>, 8>(p, at_once, stream);
  else if (p.sets == 1)
    held<N, 1, false>(p, at_once, stream);
  else if (p.profile)
    held<N, 2, true>(p, at_once, stream);
  else
    held<N, 2, false>(p, at_once, stream);
}

} // namespace

/// As on the CPU, `at_once` voxels per launch: `trajectory` has room for that
/// many, rounded up to 128, and `by_train` a row per 32 of them.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_epg_adjoint(const Problem *p,
                                                                                  int64_t at_once,
                                                                                  int32_t dual,
                                                                                  void *stream_) {
  const auto stream = static_cast<cudaStream_t>(stream_);
  if (p->states > 64 || p->coefficients > 8)
    return -1;
  dual ? pick<Dual<float>>(*p, at_once, stream) : pick<float>(*p, at_once, stream);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
