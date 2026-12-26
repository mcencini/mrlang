// iGROG on a card: see ../igrog.h.
//
// bartorch's grog.cu with a target per warp.  The warp's 32 lanes interpolate
// Q from the table into the packed lower triangle of the system in shared
// memory (a lane per coil pair, so the table is read in runs), factor it by
// Cholesky (a lane per row) and solve for one coil's kernel at a time (a lane
// per entry), which a warp reduction applies to every repeat.  Single
// precision, no workspace.
//
// The grid point and the sources are found here too, and the blocks on the
// diagonal are copied from the table.  bartorch stops at 48 sources x coils,
// what four warps a block have shared memory for; larger systems run here
// with two or one.

#include <cuda_runtime.h>

#include "../igrog.h"

#include <type_traits>

using namespace mrlang;
using namespace mrlang_igrog;

namespace {

constexpr unsigned FULL = 0xffffffffu;
constexpr int64_t SHARED = 48 * 1024;

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(FULL, v, o);
  return v;
}
__device__ __forceinline__ cx warp_sum(cx v) { return {warp_sum(v.x), warp_sum(v.y)}; }

// a times the conjugate of b
__device__ __forceinline__ cx mulc(cx a, cx b) {
  return {a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y};
}

// Entry (r, c) of Q at the taps t (`run`), AT_ONCE runs of the table at a time.  Reading it
// is most of the work, and what a processor waits for.  With one run at a time a thread takes
// fewer registers (84, with four 102, with all sixteen 168) and more blocks fit a processor;
// where few fit anyway, for their shared memory, a thread asks for more (`runs_at_once`).
template <int AT_ONCE, bool FEW, bool FLAT>
__device__ __forceinline__ cx interpolate(const Problem &p, const Taps &t, int r, int c) {
  const int64_t m = nodes(p), CC = p.C * p.C;
  const cx *from = p.table + (t.turned ? c * p.C + r : r * p.C + c);
  const float far = t.part[FLAT ? 1 : 2];
  const float *along = t.cubic[FLAT ? 1 : 2];
  cx acc = {0.f, 0.f};
#pragma unroll AT_ONCE
  for (int k = 0; k < (FLAT ? 4 : 16); ++k) {
    const int i = k >> 2, j = k & 3;
    if (FEW && !FLAT && corner(i, j))
      continue;
    const Run of = FEW ? run(t, FLAT, i, j) : cubic_run(t, FLAT, i, j);
    const cx *row = from + (t.base + (FLAT ? j : i * m + j) * m) * CC;
    const cx near = row[CC], next = row[2 * CC];
    acc = acc + (of.lines * (1 - far) + of.cubics * along[1]) * near;
    acc = acc + (of.lines * far + of.cubics * along[2]) * next;
    if (!FEW || (middle(j) && (FLAT || middle(i))))
      acc = acc + (of.cubics * along[0]) * row[0] + (of.cubics * along[3]) * row[3 * CC];
  }
  return t.turned ? conj(acc) : acc;
}
template <int AT_ONCE, bool FEW>
__device__ cx interpolate(const Problem &p, const Taps &t, int r, int c) {
  return p.axes == 3 ? interpolate<AT_ONCE, FEW, false>(p, t, r, c)
                     : interpolate<AT_ONCE, FEW, true>(p, t, r, c);
}

// Packed lower triangle: entry (i, k), k <= i.
__device__ __forceinline__ int tri(int i, int k) { return i * (i + 1) / 2 + k; }

// Every lane of a warp calls it with the same values, so every branch on them
// below is the same across the warp.
__device__ void fail(int lane, int32_t *status, int code) {
  if (lane == 0)
    atomicMax(status, code);
}

// float2s a warp needs: the triangle, one coil's kernel, where the sources are and their
// displacements.
inline __host__ __device__ int64_t per_warp(int64_t n, int64_t D) {
  return n * (n + 1) / 2 + n + D + (3 * D + 1) / 2;
}

// How many runs of the table a thread asks for at once, blocks taking so many bytes of shared
// memory each.  A40, 5 M samples, one run | four | sixteen, ms: 6 coils 576 | 590 | 972, 8 coils
// 882 | 921 | 1490, 12 coils 2491 | 2410 | 3354; 16 coils, half the samples, 3775 | 3640 | 3947.
int runs_at_once(int64_t block) { return block > SHARED / 4 ? 4 : 1; }
template <int N> using AtOnce = std::integral_constant<int, N>;

} // namespace

template <int AT_ONCE, bool FEW> __global__ void k_grid(Problem p, int64_t targets) {
  extern __shared__ float2 shared[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int64_t m = int64_t(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (m >= targets)
    return;

  const int C = int(p.C), D = int(p.D), n = C * D, nd = int(p.axes);
  const int64_t P = p.samples, s = m / P, j = m - s * P;
  const float *k = p.traj + s * P * nd;
  float to[3] = {0, 0, 0};
  const int32_t at = nearest(p, k + j * nd, to);
  if (lane == 0)
    p.place[m] = at;
  if (at < 0) {
    for (int64_t e = lane; e < C * p.repeats; e += 32)
      p.out[(e * p.readouts + s) * P + j] = {0.f, 0.f};
    if (lane == 0)
      p.noise[m] = 0.f;
    return;
  }

  cx *A = reinterpret_cast<cx *>(shared + warp * per_warp(n, D)); // packed triangle
  cx *z = A + n * (n + 1) / 2;                                    // one coil's kernel
  int64_t *js = reinterpret_cast<int64_t *>(z + n);               // the sources
  float *off = reinterpret_cast<float *>(js + D);                 // (D, 3)

  if (lane == 0)
    sources(p, p.arc ? p.arc + s * P : nullptr, j, js);
  __syncwarp();
  for (int e = lane; e < 3 * D; e += 32) {
    const int i = e / 3, a = e % 3;
    off[e] = a < nd ? k[js[i] * nd + a] - (a == 0 ? to[0] : a == 1 ? to[1] : to[2]) : 0.f;
  }
  __syncwarp();

  float far = 0;
  bool near = true;
  for (int i = 0; i < D; ++i)
    for (int l = -1; l < i; ++l)
      for (int a = 0; a < nd; ++a) {
        const float d = fabsf(off[3 * i + a] - (l < 0 ? 0.f : off[3 * l + a]));
        near = near && d <= limit(p); // false for what is not a number, too
        far = fmaxf(far, d);
      }
  if (!near) {
    fail(lane, p.status + 1, int(fminf(far, 1e6f) * 1000.f));
    return fail(lane, p.status, TOO_FAR);
  }

  // Block (r, l), r > l: Q(d_r - d_l), a lane per coil pair; Q(0) + mu I on
  // the diagonal.
  const cx *zero = at_zero(p);
  float mu = 0;
  for (int c = 0; c < C; ++c)
    mu += zero[c * C + c].x;
  mu *= p.lam / float(C);
  for (int r = 0; r < D; ++r) {
    for (int l = 0; l < r; ++l) {
      float d[3];
      MRLANG_EACH for (int a = 0; a < 3; ++a)
        d[a] = off[3 * r + a] - off[3 * l + a];
      const Taps t = locate(p, d);
      for (int e = lane; e < C * C; e += 32)
        A[tri(r * C + e / C, l * C + e % C)] = interpolate<AT_ONCE, FEW>(p, t, e / C, e % C);
    }
    for (int e = lane; e < C * C; e += 32) {
      const int c = e / C, c2 = e % C;
      if (c2 <= c) {
        cx v = zero[e];
        v.x += c == c2 ? mu : 0.f;
        A[tri(r * C + c, r * C + c2)] = v;
      }
    }
  }
  __syncwarp();

  // Cholesky, left-looking: column c, a lane per row below it.
  for (int c = 0; c < n; ++c) {
    float part = 0;
    for (int l = lane; l < c; l += 32)
      part += A[tri(c, l)].x * A[tri(c, l)].x + A[tri(c, l)].y * A[tri(c, l)].y;
    const float d2 = A[tri(c, c)].x - warp_sum(part);
    if (!(d2 > 0))
      return fail(lane, p.status, NOT_DEFINITE);
    const float d = sqrtf(d2), inv = 1.f / d;
    for (int i = c + 1 + lane; i < n; i += 32) {
      cx acc = A[tri(i, c)];
      for (int l = 0; l < c; ++l)
        acc = acc - mulc(A[tri(i, l)], A[tri(c, l)]);
      A[tri(i, c)] = inv * acc;
    }
    __syncwarp();
    if (lane == 0)
      A[tri(c, c)] = {d, 0.f};
    __syncwarp();
  }

  // A coil's kernel z = A^-1 B[:, c], B[(i, c2), c] = Q(d_i)[c2, c], and its
  // value z^H (the sources) for every repeat.
  float gain = 0;
  for (int c = 0; c < C; ++c) {
    for (int e = lane; e < n; e += 32)
      z[e] = interpolate<AT_ONCE, FEW>(p, locate(p, off + 3 * (e / C)), e % C, c);
    __syncwarp();
    for (int i = 0; i < n; ++i) { // L y = z, a column at a time
      const cx zi = (1.f / A[tri(i, i)].x) * z[i];
      __syncwarp();
      if (lane == 0)
        z[i] = zi;
      for (int r = i + 1 + lane; r < n; r += 32)
        z[r] = z[r] - A[tri(r, i)] * zi;
      __syncwarp();
    }
    for (int i = n - 1; i >= 0; --i) { // L^H w = y, from the bottom
      const cx zi = (1.f / A[tri(i, i)].x) * z[i];
      __syncwarp();
      if (lane == 0)
        z[i] = zi;
      for (int r = lane; r < i; r += 32)
        z[r] = z[r] - conj(A[tri(i, r)]) * zi;
      __syncwarp();
    }
    float g = 0;
    for (int e = lane; e < n; e += 32)
      g += z[e].x * z[e].x + z[e].y * z[e].y;
    gain += warp_sum(g);
    for (int64_t e = 0; e < p.repeats; ++e) {
      cx acc = {0.f, 0.f};
      for (int q = lane; q < n; q += 32) {
        const int64_t c2 = q % C;
        acc = acc + mulc(p.in[((c2 * p.repeats + e) * p.readouts + s) * P + js[q / C]], z[q]);
      }
      acc = warp_sum(acc);
      if (lane == 0)
        p.out[((c * p.repeats + e) * p.readouts + s) * P + j] = acc;
    }
    __syncwarp();
  }
  if (lane == 0)
    p.noise[m] = gain / float(C);
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_igrog(const Problem *given,
                                                                            void *queue) {
  const Problem p = *given;
  const cudaStream_t stream = static_cast<cudaStream_t>(queue);
  const int64_t targets = p.count * p.samples;
  const int64_t each = per_warp(p.C * p.D, p.D) * int64_t(sizeof(float2));
  int warps = 4;
  while (warps > 1 && warps * each > SHARED)
    warps /= 2;
  if (warps * each > SHARED || targets > int64_t(warps) << 30)
    return NO_MEMORY;
  if (targets < 1)
    return FINE;
  const unsigned blocks = unsigned((targets + warps - 1) / warps);
  const auto run = [&](auto at_once, auto few) {
    k_grid<decltype(at_once)::value, decltype(few)::value>
        <<<blocks, warps * 32, int(warps * each), stream>>>(p, targets);
  };
  const bool one = (p.at_once ? p.at_once : runs_at_once(warps * each)) == 1;
  const auto pick = [&](auto few) { one ? run(AtOnce<1>{}, few) : run(AtOnce<4>{}, few); };
  p.few ? pick(std::true_type{}) : pick(std::false_type{});
  // What the targets met is in `status`, for the caller to read later.
  return cudaSuccess == cudaGetLastError() ? FINE : -1;
}
