// Singular-value shrinkage of image blocks on NVIDIA cards: see ../low_rank.h,
// and ../low_rank_everywhere.h for overlapping blocks.
//
// One thread block per image block, its matrices in shared memory: nothing is
// allocated on the card.  The launch goes to the caller's stream, in the
// CUDA context of the calling thread (PyTorch's).

#include <cuda_runtime.h>
#include <cstdint>
#define WHO "main"

#define PHASE_AT 2200
extern __shared__ int64_t scratch[];
__device__ unsigned long long phase_sums[8];
#ifdef PHASES
#define PHASE(i) do { if (threadIdx.x == 0) { const long long now_ = clock64(); scratch[PHASE_AT + i] += now_ - scratch[PHASE_AT + 8]; scratch[PHASE_AT + 8] = now_; } } while (0)
#define PHASE_FIRST() do { if (threadIdx.x == 0) { for (int i_ = 0; i_ < 8; ++i_) scratch[PHASE_AT + i_] = 0; scratch[PHASE_AT + 8] = clock64(); } } while (0)
#define PHASE_LAST() do { if (threadIdx.x == 0) for (int i_ = 0; i_ < 8; ++i_) atomicAdd(phase_sums + i_, (unsigned long long)scratch[PHASE_AT + i_]); } while (0)
#else
#define PHASE(i)
#define PHASE_FIRST()
#define PHASE_LAST()
#endif

#include "../low_rank_everywhere.h"
#include "fitted.h"
#include "matrices.h"

#include <algorithm>

using namespace mrlang_low_rank;

namespace {

/// A loop up to a number known here is written out: an array that a loop's count asks
/// for lies on the thread's stack, in the card's memory.
#define EVERY(i, from, to) _Pragma("unroll") for (int i = from; i < to; ++i)

/// Few joint entries: every thread sums the products of its own voxels.
constexpr int FEW = 8;

/// Up to this many a thread takes a whole matrix by itself (`k_shrink`), and holds its
/// arrays on the stack from 5 on; more are shared out in a block (`k_shrink_together`).
#ifndef MRLANG_ALONE
#define MRLANG_ALONE 8
#endif

} // namespace

/// The columns of a block of many joint entries (or voxels) that are in shared memory at
/// once, in the place of V, while that is free: the block, and for a derivative beside
/// it the gradient, zero where the block does not give the result.
struct Columns {
  const Problem &p;
  const Corner &from;
  const int64_t *rows;
  const cx *base, *along;
  cx *held;
  int k, n, wide;
  __device__ __forceinline__ Columns(const Problem &p, const Corner &from, const int64_t *rows,
                                     const Work<float> &w)
      : p(p), from(from), rows(rows), base(p.data + from.at),
        along(p.along ? p.along + from.at : nullptr), held(w.V), k(p.k), n((p.k + 1) & ~1),
        wide(p.along ? n / 2 : n) {}

  __device__ __forceinline__ const cx *x(int i) const { return held + i * n; }
  __device__ __forceinline__ const cx *d(int i) const { return held + i * n + wide; }
  __device__ __forceinline__ bool given(int i, int v) const {
    return inside(p, from, p.by_joint ? v : i);
  }
  __device__ __forceinline__ void load(const Threads &team, int v, int count) const {
    team.each(k, count, [&](int i, int c) {
      const int64_t o = far(p, from, v + c) + rows[i];
      held[i * n + c] = base[o];
      if (along)
        held[i * n + wide + c] = given(i, v + c) ? along[o] : cx{0.f, 0.f};
    });
    team.sync();
  }
};

/// The Gram matrix with one entry and its mirror per item; with `Q`, also D M^H + M D^H.
/// Each entry of the block is read once.
__device__ __forceinline__ void gram_by_entries(const Threads &team, const Columns &M, int l, cx *G,
                                                cx *Q) {
  const int k = M.k, n = M.n;
  for (int v = 0; v < l; v += M.wide) {
    const int count = l - v < M.wide ? l - v : M.wide;
    M.load(team, v, count);
    PHASE(1);
    team.each(k * (k + 1) / 2, [&](int e) {
      const int i = (int(sqrtf(8.f * e + 1.f)) - 1) / 2, j = e - i * (i + 1) / 2;
      const cx *a = M.x(i), *c = M.x(j), *d = M.d(i), *f = M.d(j);
      cx sum{0.f, 0.f}, cross{0.f, 0.f};
      for (int m = 0; m < count; ++m) {
        sum = sum + a[m] * conj(c[m]);
        if (Q)
          cross = cross + d[m] * conj(c[m]) + a[m] * conj(f[m]);
      }
      const auto add = [&](cx *to, cx part) {
        if (v)
          part = part + to[i * n + j];
        to[i * n + j] = part;
        to[j * n + i] = conj(part);
      };
      add(G, sum);
      if (Q)
        add(Q, cross);
    });
    team.sync();
    PHASE(2);
  }
}

/// The result: S M, or for a derivative S D + Q M.
__device__ __forceinline__ void apply(const Threads &team, const Columns &M, int l, const cx *S,
                                      const cx *Q) {
  const Problem &p = M.p;
  const int k = M.k, n = M.n;
  const bool adds = Q && p.extended && M.from.around;
  // `others`: what a derivative adds to entries that other blocks give, or this one
  // elsewhere, once those have their own result.
  const auto deliver_all = [&](int v, int count, bool others) {
    team.each(k, count, [&](int i, int c) {
      if (M.given(i, v + c) == others)
        return;
      cx sum{0.f, 0.f};
      for (int j = 0; j < k; ++j) {
        const cx x = M.held[j * n + c];
        sum = sum +
              (Q ? S[i * n + j] * M.held[j * n + M.wide + c] + Q[i * n + j] * x : S[i * n + j] * x);
      }
      const int64_t at = M.base - p.data + far(p, M.from, v + c) + M.rows[i];
      if (others) {
        atomicAdd(&p.along[at].x, sum.x);
        atomicAdd(&p.along[at].y, sum.y);
      } else
        deliver(p, p.data + at, sum);
    });
    team.sync();
  };
  for (int others = 0; others <= int(adds && p.by_joint); ++others)
    for (int v = 0; v < l; v += M.wide) {
      const int count = l - v < M.wide ? l - v : M.wide;
      M.load(team, v, count);
      PHASE(1);
      deliver_all(v, count, others);
      PHASE(4);
      if (adds && !p.by_joint)
        deliver_all(v, count, true);
    }
}

/// The same with the voxels shared among the threads: each entry is read once.
/// The threads' sums are added within a warp, and then those of the warps.  With
/// `along`, also Q = D M^H + M D^H.
template <int K, bool ALONG = false>
__device__ __forceinline__ void
gram_by_voxels(const Threads &team, const Problem &p, const Corner &from, const int64_t *rows,
               const cx *base, const cx *along, int l, const Work<float> &w) {
  constexpr int N = (K + 1) & ~1, WARPS = ALONG ? 2 : 4, FIELDS = ALONG ? 2 : 1;
  constexpr int ENTRIES = FIELDS * K * K;
  float sums[ENTRIES] = {};
  const auto count = [&](int field, int i, int j, cx a) {
    float *const to = sums + field * K * K;
    to[i * K + j] += a.x;
    if (j > i)
      to[j * K + i] += a.y;
  };
  team.each(l, [&](int v) {
    const int64_t o = far(p, from, v);
    cx x[K], d[K];
    const bool given = !ALONG || inside(p, from, v);
    EVERY(i, 0, K) {
      x[i] = base[o + rows[i]];
      if (ALONG)
        d[i] = given ? along[o + rows[i]] : cx{0.f, 0.f};
    }
    EVERY(i, 0, K)
      EVERY(j, i, K) {
        count(0, i, j, x[i] * conj(x[j]));
        if (ALONG)
          count(1, i, j, d[i] * conj(x[j]) + x[i] * conj(d[j]));
      }
  });
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int apart = 16; apart; apart /= 2)
    EVERY(e, 0, ENTRIES)
      sums[e] += __shfl_xor_sync(~0u, sums[e], apart);
  // Until G and V are there, the warps' sums lie in their place.
  float *const all = reinterpret_cast<float *>(w.G);
  static_assert(WARPS * ENTRIES <= 4 * N * N, "two matrices hold the sums of all warps");
  EVERY(e, 0, ENTRIES)
    if (e % 32 == lane)
      all[warp * ENTRIES + e] = sums[e];
  team.sync();
  if (team.first()) {
    EVERY(e, 0, ENTRIES) {
      float sum = 0.f;
      for (int q = 0; q < WARPS; ++q)
        sum += all[q * ENTRIES + e];
      sums[e] = sum;
    }
    for (int field = 0; field < FIELDS; ++field) {
      const auto at = [&](int e) { return sums[field * K * K + e]; };
      cx *const to = field ? third(w) : w.G;
      EVERY(i, 0, K)
        EVERY(j, 0, K)
          to[i * N + j] = hermitian<float>(at, K, i, j);
    }
  }
  team.sync();
}

/// The derivative along p.along for one image block (`derivative` in low_rank.h).
template <int K>
__device__ __forceinline__ double derive_block(const Problem &p, int64_t b, int64_t *rows,
                                               const Work<float> &w) {
  const Threads team;
  const int k = K ? K : p.k, n = (k + 1) & ~1, l = int(p.by_joint ? p.voxels : p.joint);
  const Corner from = corner(p, b);
  cx *const base = p.data + from.at, *const along = p.along + from.at, *const Q = third(w);
  double slope = 0.;
  team.each(k, [&](int i) { rows[i] = near(p, from, i); });
  team.sync();
  if constexpr (K > 0)
    gram_by_voxels<K, true>(team, p, from, rows, base, along, l, w);
  else
    gram_by_entries(team, Columns(p, from, rows, w), l, w.G, Q);
  derivative(team, k, p.t, w, Q, [&](int, float part) { slope += part; });
  if constexpr (K == 0) {
    apply(team, Columns(p, from, rows, w), l, w.G, Q);
    return slope;
  }
  // K joint entries, columns of voxels.
  team.each(l, [&](int v) {
    const int64_t o = far(p, from, v);
    if (!inside(p, from, v))
      return;
    cx x[K + 1], d[K + 1];
    EVERY(i, 0, K) {
      x[i] = base[o + rows[i]];
      d[i] = along[o + rows[i]];
    }
    EVERY(i, 0, K) {
      cx sum{0.f, 0.f};
      EVERY(j, 0, K)
        sum = sum + w.G[i * n + j] * d[j] + Q[i * n + j] * x[j];
      deliver(p, base + o + rows[i], sum);
    }
  });
  if (p.extended && from.around) { // added to voxels that other blocks give
    team.sync();
    team.each(l, [&](int v) {
      if (inside(p, from, v))
        return;
      const int64_t o = far(p, from, v);
      EVERY(i, 0, K) {
        cx sum{0.f, 0.f};
        EVERY(j, 0, K)
          sum = sum + Q[i * n + j] * base[o + rows[j]];
        atomicAdd(&along[o + rows[i]].x, sum.x);
        atomicAdd(&along[o + rows[i]].y, sum.y);
      }
    });
  }
  return slope;
}

template <int K> __global__ void k_derivative(Problem p, double *total) {
  double slope = 0.;
  for (int64_t b = blockIdx.x; b < p.blocks; b += gridDim.x) {
    slope += derive_block<K>(p, b, scratch, work((p.k + 1) & ~1));
    __syncthreads();
  }
  if (total)
    collect(total, slope * (p.sum ? p.part : 1.f));
}

/// K: the joint entries if they are few and the shorter side; else 0.
template <int K>
__device__ __forceinline__ void shrink_block(const Problem &p, int64_t b, int64_t *rows,
                                             const Work<float> &w) {
  const Threads team;
  const int k = K ? K : p.k, n = (k + 1) & ~1;
  const int l = int(p.by_joint ? p.voxels : p.joint);
  const Corner from = corner(p, b);
  cx *const base = p.data + from.at;

  team.each(k, [&](int i) { rows[i] = near(p, from, i); });
  team.sync();
  if constexpr (K > 0)
    gram_by_voxels<K>(team, p, from, rows, base, nullptr, l, w);
  else
    gram_by_entries(team, Columns(p, from, rows, w), l, w.G, nullptr);
  shrinkage(team, k, p.t, w);
  PHASE(3);
  if constexpr (K == 0)
    return apply(team, Columns(p, from, rows, w), l, w.G, nullptr);
  team.each(l, [&](int v) {
    if (!inside(p, from, v))
      return;
    cx *const column = base + far(p, from, v);
    cx x[K + 1];
    EVERY(i, 0, K)
      x[i] = column[rows[i]];
    EVERY(i, 0, K) {
      cx sum{0.f, 0.f};
      EVERY(j, 0, K)
        sum = sum + w.G[i * n + j] * x[j];
      deliver(p, column + rows[i], sum);
    }
  });
}

template <int K> __global__ void k_low_rank(Problem p) {
  const int n = (p.k + 1) & ~1;
  // More image blocks than one launch takes: each thread block does several.
  for (int64_t b = blockIdx.x; b < p.blocks; b += gridDim.x) {
    PHASE_FIRST();
    shrink_block<K>(p, b, scratch, work(n));
    __syncthreads();
    PHASE_LAST();
  }
}

// --- the steps of low_rank_everywhere.h ----------------------------------------------------

constexpr int SPAN = 64; // entries along x that a thread block does, a thread to each; or twice

/// Where a thread block of `grams` and `write` works: a stretch of a row.
struct Row {
  int64_t plane, y, x;
  __device__ __forceinline__ Row(const Everywhere &s, int64_t b) {
    const int64_t spans = (s.n[2] + blockDim.x - 1) / blockDim.x;
    x = b % spans * blockDim.x;
    y = b / spans % s.n[1];
    plane = b / spans / s.n[1];
  }
  __device__ __forceinline__ int count(const Everywhere &s) const {
    return s.n[2] - x < blockDim.x ? int(s.n[2] - x) : int(blockDim.x);
  }
};

__global__ void k_save(Everywhere s, cx *out, int64_t count) {
  const int64_t nx = s.n[2];
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const int64_t y = b % s.n[1], rows = b / s.n[1];
    const int all = s.fields() * s.k, i = int(rows % all);
    const cx *const in = (i < s.k ? s.data : s.along) + rows / all * s.stride[0] + y * s.stride[1] +
                         place(s.joints, i % s.k);
    for (int64_t x = threadIdx.x; x < nx; x += blockDim.x)
      out[b * nx + x] = in[x * s.stride[2]];
  }
}

__global__ void k_grams(Everywhere s, int64_t first, float *F, const cx *saved, int64_t count) {
  const Threads team;
  cx *const line = reinterpret_cast<cx *>(scratch);
  const int k = s.k, all = s.fields() * k, more = s.side[2] - 1, wide = int(blockDim.x) + more;
  const int64_t nx = s.n[2], row = s.n[1] * nx;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Row at(s, b);
    const int here = at.count(s), me = threadIdx.x;
    const int64_t z = first + at.plane;
    const bool past = z >= s.n[0];
    const int64_t step = past ? 1 : s.stride[2];
    team.each(all, here + more, [&](int i, int x) {
      int64_t from = at.x + x;
      while (from >= nx)
        from -= nx;
      const cx *const in = past ? saved + (((z - s.n[0]) * all + i) * s.n[1] + at.y) * nx
                                : (i < k ? s.data : s.along) + z * s.stride[0] +
                                      at.y * s.stride[1] + place(s.joints, i % k);
      line[i * wide + x] = in[from * step];
    });
    team.sync();
    float *const out = F + (at.plane * s.fields() * k * k * s.n[1] + at.y) * nx + at.x + me;
    const auto store = [&](float *to, int i, int j, cx value) {
      to[(i * k + j) * row] = value.x;
      if (j > i)
        to[(j * k + i) * row] = value.y;
    };
    if (me < here)
      for (int i = 0; i < k; ++i)
        for (int j = i; j < k; ++j) {
          const cx *const a = line + i * wide + me, *const c = line + j * wide + me;
          cx sum{0.f, 0.f};
          for (int e = 0; e <= more; ++e)
            sum = sum + a[e] * conj(c[e]);
          store(out, i, j, sum);
          if (s.along) {
            const cx *const d = a + k * wide, *const f = c + k * wide;
            cx cross{0.f, 0.f};
            for (int e = 0; e <= more; ++e)
              cross = cross + d[e] * conj(c[e]) + a[e] * conj(f[e]);
            store(out + k * k * row, i, j, cross);
          }
        }
    team.sync();
  }
}

/// Sums of `side` entries that follow one another (see ../low_rank_everywhere.h), of
/// `E` numbers at once for each thread of a block: `ring` in shared memory holds the
/// stretch under way, each entry the sum from it on to the stretch's end.
///
///   fill(j, value) for j < side;  now(out), next(value), now(out), next(value), ...
template <int E> struct Sliding {
  float *const held;
  const int threads, me, side;
  float before[E];
  int j = 0;
  static constexpr size_t bytes(int side, int threads) { return sizeof(float) * E * side * threads; }
  __device__ __forceinline__ Sliding(float *held, int side)
      : held(held), threads(blockDim.x), me(threadIdx.x), side(side) {
    EVERY(c, 0, E) before[c] = 0.f;
  }
  __device__ __forceinline__ float &ring(int j, int c) const {
    return held[(j * E + c) * threads + me];
  }
  template <class F> __device__ __forceinline__ void fill(int j, const F &value) const {
    EVERY(c, 0, E) ring(j, c) = value(c);
  }
  __device__ __forceinline__ void now(float *out) {
    if (j == 0) {
      for (int r = side - 2; r >= 0; --r)
        EVERY(c, 0, E) ring(r, c) += ring(r + 1, c);
      EVERY(c, 0, E) before[c] = 0.f;
    }
    EVERY(c, 0, E) out[c] = ring(j, c) + before[c];
  }
  template <class F> __device__ __forceinline__ void next(const F &value) {
    EVERY(c, 0, E) {
      const float v = value(c);
      ring(j, c) = v;
      before[c] += v;
    }
    j = j == side - 1 ? 0 : j + 1;
  }
};

/// Rows that a thread block takes one after the other in `k_grams_summed` and
/// `k_write_summed`, beside side - 1 more that it only reads.
constexpr int64_t STRETCH = 64;

/// Where such a block works: columns of `STRETCH` rows.
struct Tile {
  int64_t plane, y, x;
  __device__ __forceinline__ Tile(const Everywhere &s, int64_t b) {
    const int64_t spans = (s.n[2] + blockDim.x - 1) / blockDim.x;
    const int64_t stretches = (s.n[1] + STRETCH - 1) / STRETCH;
    x = b % spans * blockDim.x;
    y = b / spans % stretches * STRETCH;
    plane = b / spans / stretches;
  }
  __device__ __forceinline__ int count(const Everywhere &s) const {
    return s.n[2] - x < blockDim.x ? int(s.n[2] - x) : int(blockDim.x);
  }
  __device__ __forceinline__ int rows(const Everywhere &s) const {
    return s.n[1] - y < STRETCH ? int(s.n[1] - y) : int(STRETCH);
  }
};

/// Puts a row of the image or of the matrices into shared memory: entry(c, x), c < E, at
/// `x0` + 0 .. here + more, cyclic in `nx`.  A thread asks for all entries of its column,
/// and then of one behind the block's, before it waits for the first: one after the other
/// the card's memory takes a microsecond each.
template <int E, class T, class F>
__device__ __forceinline__ void row_of(T *line, int wide, int here, int more, int64_t x0,
                                       int64_t nx, const F &entry) {
  const auto put = [&](int to) {
    const int64_t x = (x0 + to) % nx;
    T held[E];
    EVERY(c, 0, E) held[c] = entry(c, x);
    EVERY(c, 0, E) line[c * wide + to] = held[c];
  };
  const int me = threadIdx.x;
  if (me < here)
    put(me);
  if (me < more)
    put(here + me);
}

/// `k_grams` and its sums along y in one pass over the card's memory: a block goes down
/// its columns with the matrices of the last rows in shared memory.
template <int K>
__global__ void k_grams_summed(Everywhere s, int64_t first, float *F, const cx *saved,
                               int64_t count) {
  constexpr int E = K * K;
  const Threads team;
  const int more = s.side[2] - 1, wide = int(blockDim.x) + more, me = threadIdx.x;
  cx *const line = reinterpret_cast<cx *>(scratch);
  float *const ring = reinterpret_cast<float *>(line + K * wide);
  const int64_t nx = s.n[2], row = s.n[1] * nx;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Tile at(s, b);
    const int here = at.count(s), rows = at.rows(s);
    const int64_t z = first + at.plane;
    const bool past = z >= s.n[0];
    const int64_t step = past ? 1 : s.stride[2], down = past ? nx : s.stride[1];
    const cx *const image = past ? saved + (z - s.n[0]) * K * row : s.data + z * s.stride[0];
    int64_t apart[K];
    EVERY(i, 0, K) apart[i] = past ? i * row : place(s.joints, i);
    float value[E], sum[E];
    // The matrices of one row, summed along x.
    const auto gram = [&](int64_t y) {
      const cx *const in = image + y % s.n[1] * down;
      team.sync();
      row_of<K>(line, wide, here, more, at.x, nx,
                [&](int i, int64_t x) { return in[apart[i] + x * step]; });
      team.sync();
      EVERY(c, 0, E) value[c] = 0.f;
      if (me < here)
        for (int e = 0; e <= more; ++e) {
          cx v[K];
          EVERY(i, 0, K) v[i] = line[i * wide + me + e];
          EVERY(i, 0, K)
            EVERY(j, i, K) {
              const cx one = v[i] * conj(v[j]);
              value[i * K + j] += one.x;
              if (j > i)
                value[j * K + i] += one.y;
            }
        }
    };
    const auto of = [&](int c) { return value[c]; };
    Sliding<E> window(ring, s.side[1]);
    for (int j = 0; j < s.side[1]; ++j) {
      gram(at.y + j);
      window.fill(j, of);
    }
    float *const out = F + (at.plane * E * s.n[1] + at.y) * nx + at.x + me;
    for (int i = 0; i < rows; ++i) {
      window.now(sum);
      if (me < here)
        EVERY(c, 0, E) out[c * row + i * nx] = sum[c];
      if (i + 1 < rows) {
        gram(at.y + i + s.side[1]);
        window.next(of);
      }
    }
    team.sync();
  }
}

/// `k_write` and the sums along y before it, in the same way.
template <int K>
__global__ void k_write_summed(Everywhere s, int64_t first, const float *F, int64_t count) {
  constexpr int E = K * K;
  const Threads team;
  const int more = s.side[2] - 1, wide = int(blockDim.x) + more, me = threadIdx.x;
  float *const line = reinterpret_cast<float *>(scratch), *const ring = line + E * wide;
  const int64_t nx = s.n[2], row = s.n[1] * nx;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Tile at(s, b);
    const int here = at.count(s), rows = at.rows(s);
    const float *const f = F + at.plane * E * row;
    int64_t apart[K];
    EVERY(i, 0, K) apart[i] = place(s.joints, i);
    float value[E], sum[E];
    // One row's matrices, summed along x.
    const auto read = [&](int64_t y) {
      const float *const in = f + (y + s.n[1]) % s.n[1] * nx;
      team.sync();
      row_of<E>(line, wide, here, more, at.x - more + nx, nx,
                [&](int c, int64_t x) { return in[c * row + x]; });
      team.sync();
      EVERY(c, 0, E) value[c] = 0.f;
      if (me < here)
        for (int e = 0; e <= more; ++e)
          EVERY(c, 0, E) value[c] += line[c * wide + me + e];
    };
    const auto of = [&](int c) { return value[c]; };
    Sliding<E> window(ring, s.side[1]);
    for (int j = 0; j < s.side[1]; ++j) {
      read(at.y + j - (s.side[1] - 1));
      window.fill(j, of);
    }
    cx *const out =
        s.data + (first + at.plane) * s.stride[0] + at.y * s.stride[1] + (at.x + me) * s.stride[2];
    for (int i = 0; i < rows; ++i) {
      window.now(sum);
      if (me < here) {
        cx x[K];
        cx *const to = out + i * s.stride[1];
        EVERY(j, 0, K) x[j] = s.part * to[apart[j]];
        EVERY(l, 0, K) {
          cx all{0.f, 0.f};
          EVERY(j, 0, K) all = all + hermitian<float>([&](int c) { return sum[c]; }, K, l, j) * x[j];
          to[apart[l]] = all;
        }
      }
      if (i + 1 < rows) {
        read(at.y + i + 1);
        window.next(of);
      }
    }
    team.sync();
  }
}

/// Each thread walks along one line, with the last `side` entries of it.
__global__ void k_sums(float *F, int64_t n, int64_t inner, int side, bool around, int64_t count) {
  const int more = side - 1;
  const int64_t spans = (inner + blockDim.x - 1) / blockDim.x;
  // Asked for by a number known at run time: in shared memory, not on the stack.
  const int me = threadIdx.x, threads = blockDim.x;
  float *const held = reinterpret_cast<float *>(scratch);
  const auto ring = [&](int j) -> float & { return held[j * threads + me]; };
  const auto head = [&](int j) -> float & { return held[(side + j) * threads + me]; };
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const int64_t x = b % spans * blockDim.x + threadIdx.x;
    if (x >= inner)
      continue;
    float *const f = F + b / spans * (around ? n : n + more) * inner + x;
    for (int j = 0; j < side; ++j) {
      ring(j) = f[j * inner];
      if (around)
        head(j) = ring(j);
    }
    float before = 0.f;
    int j = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (j == 0) { // ring: the stretch from i on; make each the sum to its end
        for (int r = more - 1; r >= 0; --r)
          ring(r) += ring(r + 1);
        before = 0.f;
      }
      f[i * inner] = ring(j) + before;
      if (i + side < n + more) {
        const int64_t next = i + side;
        const float value = around && next >= n ? head(int(next - n)) : f[next * inner];
        ring(j) = value;
        before += value;
      }
      j = j == more ? 0 : j + 1;
    }
  }
}

/// The same number, which the compiler does not see: it holds no addresses made with it for
/// later, where the registers are few.
__device__ __forceinline__ int64_t again(int64_t n) {
#ifdef __CUDA_ARCH__
  asm volatile("mov.u64 %0, %1;" : "=l"(n) : "l"(n));
#endif
  return n;
}

/// One matrix a thread, K x K; or two, for a derivative.
template <int K, bool two>
__global__ void k_shrink(float *F, int64_t row, float t, int64_t count, double *total, float part) {
  constexpr int N = (K + 1) & ~1;
  const int64_t spans = (row + blockDim.x - 1) / blockDim.x;
  double slope = 0.;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const int64_t v = b % spans * blockDim.x + threadIdx.x;
    if (v >= row)
      continue;
    float *const f = F + b / spans * (two ? 2 : 1) * K * K * row + v;
    cx G[N * N], V[N * N];
    alignas(8) float line[5 * N];
    float sums[N], bound[2];
    int more;
    const Work<float> w{G, V, sums, bound, &more, line};
    const auto load = [&](const float *from, cx *M) {
      const int64_t step = again(row);
      const auto at = [&](int c) { return from[c * step]; };
      for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
          M[i * N + j] = hermitian<float>(at, K, i, j);
    };
    const auto store = [&](float *to, const cx *M) {
      EVERY(i, 0, K) {
        const int64_t step = again(row);
        EVERY(j, i, K) {
          to[(i * K + j) * step] = M[i * N + j].x;
          if (j > i)
            to[(j * K + i) * step] = M[i * N + j].y;
        }
      }
    };
    load(f, G);
    if constexpr (two) {
      cx Q[N * N];
      load(f + K * K * row, Q);
      derivative(Single{}, K, t, w, Q, [&](int, float x) { slope += x; });
      store(f + K * K * row, Q);
    } else
      shrinkage(Single{}, K, t, w);
    store(f, G);
  }
  if (total)
    collect(total, slope * part);
}

/// Threads of a block of `k_shrink_summed`.
constexpr int SHRINKING = 128;

/// Its shared memory for sums over `side` planes, `rings` of them, of k x k entries in W columns.
constexpr size_t to_shrink(int k, int W, int side, int rings) {
  const int P = SHRINKING / W, own = (k * k + P - 1) / P;
  return sizeof(float) * (size_t(P) * k * k * W + size_t(rings) * side * own * SHRINKING);
}

/// `k_shrink` with the sums along z after it, and with those before it where not
/// `ready`, in one pass over the card's memory.  F: the matrices of `count` blocks, for
/// the sums before them of side - 1 more, become the sums; `last`: the shrunk ones of the
/// side - 1 blocks in front, and then of the last ones here.  `only`: just those.
///
/// A block has W columns and takes P planes at a time.  The P threads of a column share the
/// entries of its matrices for the sums, and then have a matrix of a plane each.  With a
/// thread a column three warps fill a processor's shared memory, and their arithmetic leaves
/// it idle most of the time.
template <int K, int W, bool ready>
__global__ void k_shrink_summed(float *F, float *last, int64_t row, float t, int side, int planes,
                                bool only, int64_t count) {
  constexpr int N = (K + 1) & ~1, E = K * K, P = SHRINKING / W, Q = (E + P - 1) / P;
  const Threads team;
  const int more = side - 1, x = threadIdx.x % W, p = threadIdx.x / W;
  float *const tile = reinterpret_cast<float *>(scratch), *const rings = tile + P * E * W;
  const auto matrix = [&](int plane, int c) -> float & { return tile[(plane * E + c) * W + x]; };
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const int64_t v = b * W + x;
    const bool here = v < row;
    float *const f = F + v, *const kept = last + v;
    Sliding<Q> after(rings, side);
    Sliding<Q> before(ready ? rings : rings + size_t(side) * Q * SHRINKING, side);
    // Of the entries that are this thread's own, the c-th.
    const auto own = [&](int c) { return here && c * P + p < E; };
    const auto plane = [&](const float *from, int64_t z) {
      return [=](int c) { return own(c) ? from[(z * E + c * P + p) * row] : 0.f; };
    };
    if (!ready)
      for (int j = 0; j < side; ++j)
        before.fill(j, plane(f, j));
    if (!only)
      for (int j = 0; j < more; ++j)
        after.fill(j, plane(kept, j));
    for (int first = 0; first < planes; first += P) {
      const int some = planes - first < P ? planes - first : P;
      float value[Q], read[P][Q];
      // All at once: the card's memory takes a microsecond for each that is waited for.
      EVERY(i, 0, P) {
        const int z = first + i + (ready ? 0 : side);
        const bool there = z < planes + (ready ? 0 : more);
        EVERY(c, 0, Q) read[i][c] = there ? plane(f, z)(c) : 0.f;
      }
      EVERY(i, 0, P) if (i < some) {
        if constexpr (ready)
          EVERY(c, 0, Q) value[c] = read[i][c];
        else {
          before.now(value);
          if (first + i + 1 < planes)
            before.next([&](int c) { return read[i][c]; });
        }
        EVERY(c, 0, Q) if (own(c)) matrix(i, c * P + p) = value[c];
      }
      team.sync();
      if (here && p < some) {
        cx G[N * N], V[N * N];
        alignas(8) float line[5 * N];
        float sums[N], bound[2];
        int far;
        const Work<float> w{G, V, sums, bound, &far, line};
        const auto of = [&](int c) { return matrix(p, c); };
        EVERY(l, 0, K)
          EVERY(j, 0, K) G[l * N + j] = hermitian<float>(of, K, l, j);
        shrinkage(Single{}, K, t, w);
        EVERY(l, 0, K)
          EVERY(j, l, K) {
            matrix(p, l * K + j) = G[l * N + j].x;
            if (j > l)
              matrix(p, j * K + l) = G[l * N + j].y;
          }
      }
      team.sync();
      for (int i = 0; i < some; ++i) {
        const int z = first + i;
        EVERY(c, 0, Q) value[c] = own(c) ? matrix(i, c * P + p) : 0.f;
        if (z >= planes - more)
          EVERY(c, 0, Q) if (own(c))
            kept[(int64_t(z - (planes - more)) * E + c * P + p) * row] = value[c];
        if (only)
          continue;
        const auto of = [&](int c) { return value[c]; };
        if (z)
          after.next(of);
        else
          after.fill(more, of);
        after.now(value);
        EVERY(c, 0, Q) if (own(c)) f[(int64_t(z) * E + c * P + p) * row] = value[c];
      }
    }
    team.sync();
  }
}

/// One matrix a thread block, or two.
__global__ void k_shrink_together(float *F, int k, int64_t row, float t, int64_t count, bool two,
                                  double *total, float part) {
  const Threads team;
  const int n = (k + 1) & ~1;
  const Work<float> w = work(n);
  double slope = 0.;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    float *const f = F + b / row * (two ? 2 : 1) * k * k * row + b % row;
    const auto load = [&](const float *from, cx *M) {
      const auto at = [&](int c) { return from[c * row]; };
      team.each(k, k, [&](int i, int j) { M[i * n + j] = hermitian<float>(at, k, i, j); });
    };
    const auto store = [&](float *to, const cx *M) {
      team.each(k, k, [&](int i, int j) {
        to[(i * k + j) * row] = i <= j ? M[i * n + j].x : M[j * n + i].y;
      });
    };
    load(f, w.G);
    if (two)
      load(f + k * k * row, third(w));
    team.sync();
    if (two) {
      derivative(team, k, t, w, third(w), [&](int, float x) { slope += x; });
      store(f + k * k * row, third(w));
    } else
      shrinkage(team, k, t, w);
    store(f, w.G);
    team.sync();
  }
  if (total)
    collect(total, slope * part);
}

/// K: the joint entries, or 0 for as many as s.k says.
template <int K>
__global__ void k_write(Everywhere s, int64_t first, const float *F, int64_t count) {
  const Threads team;
  float *const re = reinterpret_cast<float *>(scratch);
  const int k = K ? K : s.k, more = s.side[2] - 1, wide = int(blockDim.x) + more, fields = s.fields();
  float *const im = re + k * wide;
  const int64_t nx = s.n[2], row = s.n[1] * nx;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Row at(s, b);
    const int here = at.count(s), me = threadIdx.x;
    int64_t above = at.y - (s.side[1] - 1);
    if (above < 0)
      above += s.n[1];
    const float *const f = F + (at.plane * fields * k * k * s.n[1] + above) * nx;
    const int64_t offset =
        (first + at.plane) * s.stride[0] + at.y * s.stride[1] + (at.x + me) * s.stride[2];
    cx *const out = (s.along ? s.along : s.data) + offset;
    // The column in registers where K is known; what it becomes is put down a row of
    // the matrices at a time, and not held in an array asked for by that row.
    cx x[K ? K : MAX_K];
    for (int q = 0; q < fields; ++q) { // S g and B x, or S x
      const cx *const in = (fields - 1 - q ? s.along : s.data) + offset;
      if (me < here) {
        if constexpr (K > 0)
          EVERY(i, 0, K) x[i] = s.part * in[place(s.joints, i)];
        else
          for (int i = 0; i < k; ++i)
            x[i] = s.part * in[place(s.joints, i)];
      }
      for (int i = 0; i < k; ++i) { // a row of the matrices at a time
        team.each(k, here + more, [&](int j, int e) {
          int64_t from = at.x + e - more;
          if (from < 0)
            from += nx;
          const auto entry = [&](int c) { return f[(q * k * k + c) * row + from]; };
          const cx a = hermitian<float>(entry, k, i, j);
          re[j * wide + e] = a.x;
          im[j * wide + e] = a.y;
        });
        team.sync();
        if (me < here) {
          cx sum{0.f, 0.f};
          const auto add = [&](int j) {
            cx a{0.f, 0.f};
            for (int e = 0; e <= more; ++e) {
              a.x += re[j * wide + me + e];
              a.y += im[j * wide + me + e];
            }
            sum = sum + a * x[j];
          };
          if constexpr (K > 0)
            EVERY(j, 0, K) add(j);
          else
            for (int j = 0; j < k; ++j)
              add(j);
          cx &to = out[place(s.joints, i)];
          to = q ? to + sum : sum;
        }
        team.sync();
      }
    }
  }
}

namespace {

/// f(integral_constant K) for few joint entries, K = 0 for others.
template <int K = 1, class F> void with_joint(int k, F f) {
  if (k == K)
    f(std::integral_constant<int, K>{});
  else if constexpr (K < FEW)
    with_joint<K + 1>(k, f);
  else
    f(std::integral_constant<int, 0>{});
}

int threads(int k) { return k <= 8 ? 32 : k <= 16 ? 64 : 128; }

struct Card {
  cudaStream_t stream;
  Everywhere s;
  double *slope;

  /// Two sums at a time need long lines of many entries in shared memory.
  static bool takes(const Everywhere &s) {
    return s.fields() * s.k * (SPAN + s.side[2] - 1) * sizeof(cx) <= 47 * 1024;
  }
  int64_t rows(int span) const { return s.n[1] * ((s.n[2] + span - 1) / span); }
  /// SPAN threads to a block or twice that, whichever keeps more entries under way.
  template <class F> int span(const mrlang::Fitted &fitted, F bytes) const {
    return bytes(2 * SPAN) > 47 * 1024 ? SPAN : fitted.span(s.n[2], SPAN, 2 * SPAN, bytes);
  }

  /// Threads to a block that goes down columns with `numbers(threads)` floats of shared
  /// memory, or 0 where they are too many: matrices of many entries take their sums
  /// along y in passes of their own.
  template <class F> static int columns(const Everywhere &s, F numbers) {
    if (s.along || s.k > FEW || s.side[1] < 2)
      return 0;
    for (int threads = SPAN; threads >= 32; threads /= 2)
      if (numbers(threads) * sizeof(float) <= 47 * 1024)
        return threads;
    return 0;
  }
  static size_t to_gram(const Everywhere &s, int threads) {
    return size_t(s.k) * (2 * (threads + s.side[2] - 1) + s.k * s.side[1] * threads);
  }
  static size_t to_write(const Everywhere &s, int threads) {
    return size_t(s.k) * s.k * (threads + s.side[2] - 1 + s.side[1] * threads);
  }
  int64_t tiles(int threads) const {
    return (s.n[1] + STRETCH - 1) / STRETCH * ((s.n[2] + threads - 1) / threads);
  }
  /// `grams` or `write` with the sums along y; false where that is not a way.
  bool grams_summed(int64_t z, int64_t planes, float *F, const cx *saved) const {
    const int threads = columns(s, [&](int t) { return to_gram(s, t); });
    if (threads)
      with_joint(s.k, [&](auto K) {
        constexpr int k = decltype(K)::value;
        if constexpr (k > 0) {
          const int64_t count = planes * tiles(threads);
          const size_t bytes = to_gram(s, threads) * sizeof(float);
          k_grams_summed<k><<<blocks(count), threads, bytes, stream>>>(s, z, F, saved, count);
        }
      });
    return threads;
  }
  /// `shrink` with the sums along z about it, for N and the shrunk matrices before it.
  bool shrink_summed(float *F, float *last, int64_t planes, bool only) const {
    if (s.along || s.k > FEW || s.side[0] < 2 || planes < s.side[0] - 1)
      return false;
    const int64_t row = s.n[1] * s.n[2], plane = row * s.k * s.k;
    // Sixteen columns are 64 bytes of a line of the card's memory, eight are 32.  A40, 8^3
    // blocks, ms a step with sums on both sides, after it alone with 16 and with 8 columns:
    // 4 x 256^3 21.7, 25.1, 26.6; 5 x 192^3 18.1, 18.7, 19.1; 6 x 192^3 (8 columns) 37.9,
    // 32.9, 32.7.
    const auto go = [&](auto wide, auto ready) {
      constexpr int W = decltype(wide)::value;
      constexpr bool r = decltype(ready)::value;
      const size_t bytes = to_shrink(s.k, W, s.side[0], r ? 1 : 2);
      if (bytes > 47 * 1024)
        return false;
      if (r)
        sums(F, 1, planes, plane, s.side[0], false);
      const int64_t count = (row + W - 1) / W;
      with_joint(s.k, [&](auto K) {
        constexpr int k = decltype(K)::value;
        if constexpr (k > 0)
          k_shrink_summed<k, W, r><<<blocks(count), SHRINKING, bytes, stream>>>(
              F, last, row, s.t, s.side[0], int(planes), only, count);
      });
      return true;
    };
    constexpr std::integral_constant<int, 16> sixteen{};
    return go(sixteen, std::false_type{}) || go(sixteen, std::true_type{}) ||
           go(std::integral_constant<int, 8>{}, std::true_type{});
  }
  bool write_summed(int64_t z, int64_t planes, const float *F) const {
    const int threads = columns(s, [&](int t) { return to_write(s, t); });
    if (threads)
      with_joint(s.k, [&](auto K) {
        constexpr int k = decltype(K)::value;
        if constexpr (k > 0) {
          const int64_t count = planes * tiles(threads);
          const size_t bytes = to_write(s, threads) * sizeof(float);
          k_write_summed<k><<<blocks(count), threads, bytes, stream>>>(s, z, F, count);
        }
      });
    return threads;
  }

  void save(cx *at) const {
    const int64_t count = (s.side[0] - 1) * s.fields() * s.k * s.n[1];
    k_save<<<blocks(count), 128, 0, stream>>>(s, at, count);
  }
  void grams(int64_t z, int64_t planes, float *F, const cx *saved) const {
    const auto line = [&](int span) {
      return s.fields() * s.k * (span + s.side[2] - 1) * sizeof(cx);
    };
    const int threads = span(mrlang::Fitted(k_grams), line);
    const int64_t count = planes * rows(threads);
    k_grams<<<blocks(count), threads, line(threads), stream>>>(s, z, F, saved, count);
  }
  void sums(float *F, int64_t outer, int64_t n, int64_t inner, int side, bool around) const {
    const int64_t count = outer * ((inner + 127) / 128);
    const size_t bytes = (around ? 2 : 1) * side * 128 * sizeof(float);
    k_sums<<<blocks(count), 128, bytes, stream>>>(F, n, inner, side, around, count);
  }
  void shrink(float *F, int64_t planes, bool again) const {
    const int64_t row = s.n[1] * s.n[2];
    double *const total = again ? nullptr : slope;
    const bool two = s.along;
    with_joint(s.k, [&](auto K) {
      constexpr int k = decltype(K)::value;
      if constexpr (k > 0 && k <= MRLANG_ALONE) {
        const auto run = [&](auto both) {
          constexpr bool pair = decltype(both)::value;
          const int threads = mrlang::Fitted(k_shrink<k, pair>).block(planes * row, 128);
          const int64_t count = planes * ((row + threads - 1) / threads);
          k_shrink<k, pair><<<blocks(count), threads, 0, stream>>>(F, row, s.t, count, total, s.part);
        };
        two ? run(std::true_type{}) : run(std::false_type{});
      } else {
        const int64_t count = planes * row;
        const size_t bytes = scratch_bytes(s.k, two ? 3 : 2);
        k_shrink_together<<<blocks(count), threads(s.k), bytes, stream>>>(F, s.k, row, s.t, count,
                                                                          two, total, s.part);
      }
    });
  }
  void write(int64_t z, int64_t planes, const float *F) const {
    const auto lines = [&](int span) {
      return 2 * s.k * (span + s.side[2] - 1) * sizeof(float);
    };
    with_joint(s.k, [&](auto K) {
      constexpr int k = decltype(K)::value;
      const int threads = span(mrlang::Fitted(k_write<k>), lines);
      const int64_t count = planes * rows(threads);
      k_write<k><<<blocks(count), threads, lines(threads), stream>>>(s, z, F, count);
    });
  }
  void move(float *F, int64_t to, int64_t from, int64_t count) const {
    const int64_t plane = s.n[1] * s.n[2] * s.fields() * s.k * s.k;
    const int64_t apart = from - to; // what may be copied at once
    for (int64_t i = 0; i < count; i += apart)
      cudaMemcpyAsync(F + (to + i) * plane, F + (from + i) * plane,
                      std::min(apart, count - i) * plane * sizeof(float), cudaMemcpyDeviceToDevice,
                      stream);
  }
};

void every_block(const Problem &p, double *slope, cudaStream_t stream) {
  const int matrices = p.along ? 3 : 2;
  const size_t bytes = std::max<size_t>(scratch_bytes(p.k, matrices), size_t(PHASE_AT + 9) * 8);
  with_joint(p.by_joint ? p.k : 0, [&](auto K) {
    constexpr int k = decltype(K)::value;
    if (p.along)
      k_derivative<k><<<blocks(p.blocks), k ? 64 : threads(p.k), bytes, stream>>>(p, slope);
    else
      k_low_rank<k><<<blocks(p.blocks), k ? 128 : threads(p.k), bytes, stream>>>(p);
  });
}

const char *step(Problem &p, void *room, double *slope, cudaStream_t stream) {
  Card card{stream, {}, slope};
  if (p.whole && !everywhere(p))
    in_order(p, [&](const Problem &q) { every_block(q, slope, stream); });
  else if (!everywhere(p) || !all_blocks(p, card, room, room_asked<Card>(p))) {
    const size_t bytes = entries(p) * sizeof(cx);
    cudaMemsetAsync(room, 0, bytes, stream);
    if (everywhere(p))
      every_grid(p, static_cast<cx *>(room),
                 [&](const Problem &q) { every_block(q, slope, stream); });
    else {
      p.sum = static_cast<cx *>(room);
      p.part = 1.f;
      every_block(p, slope, stream);
    }
    cudaMemcpyAsync(p.along ? p.along : p.data, room, bytes, cudaMemcpyDeviceToDevice, stream);
  }
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

} // namespace

// Numbers that `room` below must hold, also for the derivative; -1: not a case for it.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_low_rank_room(int rank, const int64_t *axes, int derivative) {
  Problem p;
  if (describe(p, nullptr, rank, axes, 0.f))
    return -1;
  cx some;
  p.along = derivative ? &some : nullptr;
  return room_asked<Card>(p);
}

// `room`: only where the windows are not the blocks.
extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_low_rank(void *data, int rank, const int64_t *axes, float t, void *room, void *queue) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, t))
    return why;
  return p.blocks ? step(p, room, nullptr, static_cast<cudaStream_t>(queue)) : nullptr;
}

// The derivative of the above at `data`, which is kept: along `g`, a second array like
// it, which it replaces.  It is its own adjoint, windows apart.  `slope`, a number on
// the card or null: plus Re <g, the derivative for t>.
extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_low_rank_derivative(void *data, int rank, const int64_t *axes, float t, void *g,
                                double *slope, void *room, void *queue) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, t))
    return why;
  if (p.k > MAX_K * 5 / 6)
    return "the matrices are too large"; // three of them in shared memory
  p.along = static_cast<cx *>(g);
  return p.blocks ? step(p, room, slope, static_cast<cudaStream_t>(queue)) : nullptr;
}

#include <chrono>
#include <cstdio>
#include <vector>
#include <cstdlib>
int main(int argc, char **argv) {
  const int joint = argc > 1 ? atoi(argv[1]) : 32, n = argc > 2 ? atoi(argv[2]) : 128, side = argc > 3 ? atoi(argv[3]) : 8;
  Problem p{};
  const int64_t v = int64_t(n) * n * n, all = v * joint;
  std::vector<cx> x(all);
  unsigned r = 1;
  for (auto &a : x) { r = r * 1664525u + 1013904223u; a.x = (r >> 8) / 16777216.f - .5f; r = r * 1664525u + 1013904223u; a.y = (r >> 8) / 16777216.f - .5f; }
  cx *data; cudaMalloc(&data, all * sizeof(cx)); p.data = data;
  const int64_t N = n, axes[4][COLUMNS_OF_TABLE] = {{1, joint, v}, {2, N, N * N, 0, side, side}, {2, N, N, 0, side, side}, {2, N, 1, 0, side, side}};
  if (const char *why = describe(p, p.data, 4, axes[0], 3.f)) return puts(why);
  double least = 1e9; std::vector<double> t;
  for (int i = 0; i < 30; ++i) {
    cudaMemcpy(p.data, x.data(), all * sizeof(cx), cudaMemcpyHostToDevice);
    long long none[8] = {}; cudaMemcpyToSymbol(phase_sums, none, sizeof none);
    cudaDeviceSynchronize();
    const auto a = std::chrono::steady_clock::now();
    every_block(p, nullptr, 0);
    cudaDeviceSynchronize();
    t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
  }
  std::sort(t.begin(), t.end());
  long long s[8]; cudaMemcpyFromSymbol(s, phase_sums, sizeof s);
  printf("%s, %d x %d^3, blocks of %d: %.2f ms (median of 30), %s\n", WHO, joint, n, side, t[15], cudaGetErrorString(cudaGetLastError()));
  const char *names[8] = {"places", "loads", "products", "solve", "sums of the result", "", "", ""};
  for (int i = 0; i < 5; ++i) printf("  %-20s %9.1f thousand cycles a thread block\n", names[i], double(s[i]) / p.blocks / 1e3);
}
