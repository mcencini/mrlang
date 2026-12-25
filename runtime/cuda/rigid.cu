// Rigid motion on the card: see ../rigid.h.
//
// The kernels after bartorch's src/csrc/ops/rows.cu: read_rows, spread_rows,
// fold_rows and shear_ramp.  What is new is said in ../rigid.h, and:
// - a pass of a shear is one kernel, which reads and writes the volume once: its
//   transforms are the line kernels' (lines/transform.h).  Only for a length
//   that these do not take is it the runtime's transform, ramp, and transform;
// - what is held between two kernels, a few coils' rows, goes to `room`, and
//   its size says how many coils and partitions are done at a time;
// - the normal works on coupled partitions in place: no second volume.
//
// All of it runs on the default stream, as the runtime's transforms do.

#include <cuda_runtime.h>

#include "../cuda/lines/transform.h"
#include "../rigid.h"

#include <algorithm>
#include <cstdint>
#include <utility>

using namespace mrlang_rigid;

namespace {

#ifndef MRLANG_CARD_ON_HOST
constexpr int WIDE = 32;             // values of x a warp has, side by side in memory
constexpr int LANES = 4;             // warps a block has
constexpr int ROWS = 32;             // rows that one pass over the coil maps makes
constexpr int SPAN = 4;              // positions of a folded line staged at a time
constexpr int SEEN = 64;             // and the most values along y that they are
constexpr int EACH = 8;              // values along y that a thread has at a time
constexpr int MOST = 12;             // warps of a block that sums over the coils
constexpr int SIDE = 4;              // coils side by side in the registers of a thread
constexpr size_t SHARED = 46 * 1024; // of a block's 48 KiB, for what a kernel stages
#else
constexpr int WIDE = 4, LANES = 2, ROWS = 4, SPAN = 2, EACH = 2, MOST = 3, SIDE = 2,
              SEEN = 1 << 20; // a test's lanes are threads
constexpr size_t SHARED = 1024;
#endif
constexpr int BLOCK = WIDE * LANES, PASS = 2 * BLOCK; // threads of a block, of a shear's

// acc += a b, and acc += conj(a) b
__device__ __forceinline__ void add_times(cx &acc, cx a, cx b) {
  acc.x = fmaf(a.x, b.x, fmaf(-a.y, b.y, acc.x));
  acc.y = fmaf(a.x, b.y, fmaf(a.y, b.x, acc.y));
}
__device__ __forceinline__ void add_conj_times(cx &acc, cx a, cx b) {
  acc.x = fmaf(a.x, b.x, fmaf(a.y, b.y, acc.x));
  acc.y = fmaf(a.x, b.y, fmaf(-a.y, b.x, acc.y));
}
__device__ __forceinline__ void unit(float half_turns, float *im, float *re) {
#ifdef MRLANG_CARD_ON_HOST
  *im = float(std::sin(M_PI * half_turns)), *re = float(std::cos(M_PI * half_turns));
#else
  sincospif(half_turns, im, re);
#endif
}

/// Where a thread is: a block has a tile of x and a `unit` of work, a lane its
/// `own` unit where the lanes of a block have one each.  In 32 bits: dividing 64
/// takes a card longer than what most of these kernels do.
struct Place {
  int tx, lane, x;
  uint32_t unit, own;
  __device__ Place(int64_t nx, int wide, int lanes = LANES) {
    const uint32_t tiles = (uint32_t(nx) + wide - 1) / wide, block = blockIdx.x;
    unit = block / tiles;
    tx = threadIdx.x % wide, lane = threadIdx.x / wide;
    x = int(block - unit * tiles) * wide + tx;
    own = unit * lanes + lane;
  }
};
/// The blocks for `units` of work, `each` of them done by a block.
__host__ unsigned blocks(int64_t nx, int64_t units, int each = LANES, int wide = WIDE) {
  return unsigned((nx + wide - 1) / wide * ((units + each - 1) / each));
}

/// The coils and the partitions (a stretch of `member`) that a kernel works on.
/// Rows (coil, partition, row, x) are in `room` for the partitions from `base`
/// on, `held` of them; what kernels have on x (coil, partition, ky, x) for the
/// batch alone, where maps are kernels.
struct Batch {
  int64_t coil, coils, first, many, base, held;
  const cx *lines;
};

/// The batch's coil kernels taken onto x: `my` lines of a coil's partition.
__global__ void k_onto_x(Read p, Batch b, cx *lines) {
  const Place at(p.nx, WIDE);
  const uint32_t my = uint32_t(p.my), many = uint32_t(b.many);
  const uint32_t k = at.own % my, plane = at.own / my, i = plane % many, c = plane / many;
  if (c >= b.coils || at.x >= p.nx)
    return;
  const cx *of = p.kernels + (((b.coil + c) * p.nz + p.member[b.first + i]) * p.my + k) * p.mx;
  cx v{0, 0};
  for (int m = 0; m < p.mx; ++m)
    add_times(v, of[m], p.onto_x[m * p.nx + at.x]);
  lines[at.own * p.nx + at.x] = v;
}

/// one[r], for an r that is not known when the numbers are given registers.
template <int R> __device__ __forceinline__ cx pick(const cx (&one)[R], int r) {
  cx v = one[0];
#pragma unroll
  for (int k = 1; k < R; ++k)
    if (r == k)
      v = one[k];
  return v;
}

/// How a block of the two kernels below is laid out: `lanes` warps and `span`
/// places of the folded line at a time.
struct Shape {
  int lanes, span;
};

/// Partitions of the image, seen by a coil a lane, onto the rows.  `R`: the most
/// residues that the rows have, their folded lines in registers, or 0: any number,
/// in shared memory.
template <int R> __global__ void k_read(Read p, Batch b, cx *rows, Shape by) {
  // small[ROWS][span], fold[residues][g], image[g][span][WIDE], folded[residues][threads]
  extern __shared__ cx staged[];
  __shared__ int residue[ROWS];
  const Place at(p.nx, WIDE);
  const int tid = threadIdx.x, threads = blockDim.x, m = int(p.ny / p.g), g = int(p.g);
  const int nx = int(p.nx), residues = int(p.residues), span = by.span;
  const uint32_t many = uint32_t(b.many), i = at.unit % many;
  const int64_t c = at.unit / many * by.lanes + at.lane, z = p.member[b.first + i];
  const bool within = at.x < nx, live = within && c < b.coils;
  const cx *map = live ? p.maps + ((b.coil + c) * p.nz + z) * p.ny * nx + at.x : nullptr;
  const cx *image = p.image + z * p.ny * nx + at.x;
  cx *fold = staged + ROWS * span, *seen = fold + residues * g;
  cx *folded = seen + g * span * WIDE + tid;

  for (int k = tid; k < residues * g; k += threads)
    fold[k] = p.fold[k];
  for (int64_t j0 = 0; j0 < p.rows; j0 += ROWS) {
    const int left = int(p.rows - j0 < ROWS ? p.rows - j0 : ROWS);
    cx acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j)
      acc[j] = cx{0, 0};
    __syncthreads();
    for (int j = tid; j < left; j += threads)
      residue[j] = p.residue[j0 + j];
    for (int t0 = 0; t0 < m; t0 += span) {
      const int some = m - t0 < span ? m - t0 : span;
      // The map's values are asked for one step before they are used, so that
      // waiting for them and working on the last ones go on together.
      const auto ask = [&](int t, int s0, cx(&v)[EACH]) {
#pragma unroll
        for (int e = 0; e < EACH; ++e)
          v[e] =
              live && t < some && s0 + e < g ? map[int64_t((s0 + e) * m + t0 + t) * nx] : cx{0, 0};
      };
      cx next[EACH];
      ask(0, 0, next);
      __syncthreads();
      for (int k = tid; k < ROWS * span; k += threads) {
        const int j = k / span, t = k % span;
        staged[k] = j < left && t < some ? p.small[(j0 + j) * m + t0 + t] : cx{0, 0};
      }
      for (int k = at.lane; k < g * span; k += by.lanes) {
        const int64_t y = k / span * m + t0 + k % span;
        seen[k * WIDE + at.tx] = within && k % span < some ? image[y * nx] : cx{0, 0};
      }
      __syncthreads();
      if (!live)
        continue;
      for (int t = 0; t < some; ++t) {
        cx one[R ? R : 1];
#pragma unroll
        for (int r = 0; r < (R ? R : 1); ++r)
          one[r] = cx{0, 0};
        if (!R)
          for (int r = 0; r < residues; ++r)
            folded[r * threads] = cx{0, 0};
        for (int s0 = 0; s0 < g; s0 += EACH) {
          cx v[EACH];
#pragma unroll
          for (int e = 0; e < EACH; ++e)
            v[e] = next[e];
          const bool more = s0 + EACH < g;
          ask(more ? t : t + 1, more ? s0 + EACH : 0, next);
#pragma unroll
          for (int e = 0; e < EACH; ++e) {
            const int s = s0 + e;
            if (s >= g)
              continue;
            const cx x = v[e] * seen[(s * span + t) * WIDE + at.tx];
#pragma unroll
            for (int r = 0; r < R; ++r)
              if (r < residues)
                add_times(one[r], fold[r * g + s], x);
            if (!R)
              for (int r = 0; r < residues; ++r)
                add_times(folded[r * threads], fold[r * g + s], x);
          }
        }
#pragma unroll
        for (int j = 0; j < ROWS; ++j)
          if (j < left)
            add_times(acc[j], staged[j * span + t],
                      R ? pick(one, residue[j]) : folded[residue[j] * threads]);
      }
    }
    if (live)
#pragma unroll
      for (int j = 0; j < ROWS; ++j)
        if (j < left)
          rows[((c * b.held + b.first - b.base + i) * p.rows + j0 + j) * nx + at.x] = acc[j];
  }
}
/// The rows of a batch from the image.
void read(const Read &p, const Batch &b, cx *rows) {
  const cudaStream_t stream = nullptr;
  const int R = p.residues <= 2 ? int(p.residues) : p.residues <= 4 ? 4 : 0;
  Shape by{LANES, SPAN};
  const auto room = [&] {
    return sizeof(cx) * size_t((ROWS + p.g * WIDE) * by.span + p.residues * p.g +
                               (R ? 0 : p.residues * WIDE * by.lanes));
  };
  while (by.span > 1 && (room() > SHARED || p.g * by.span > SEEN))
    by.span /= 2;
  while (by.lanes > 1 && room() > SHARED)
    by.lanes /= 2;
  const unsigned all = blocks(p.nx, b.many * ((b.coils + by.lanes - 1) / by.lanes), 1);
  const int threads = WIDE * by.lanes;
#define READ_ROWS(r)                                                                               \
  if (R == r) {                                                                                    \
    k_read<r><<<all, threads, room(), stream>>>(p, b, rows, by);                                   \
  }
  READ_ROWS(1) READ_ROWS(2) READ_ROWS(4) READ_ROWS(0)
#undef READ_ROWS
}

/// The adjoint, summed over the coils of the batch and added to `out`, whose
/// partitions lie as in the batch (`packed`) or as in the image.  A block does
/// `span` places of the folded line and so `span` g values along y, `EACH` to a
/// thread, which stay in its registers while the coils pass.
__global__ void k_spread(Read p, Batch b, const cx *rows, cx *out, bool packed, Shape by) {
  // row[ROWS][WIDE], small[ROWS][span], turned[residues][span][WIDE],
  // fold[residues][g]
  extern __shared__ cx staged[];
  __shared__ int residue[ROWS];
  const Place at(p.nx, WIDE);
  const int m = int(p.ny / p.g), g = int(p.g), nx = int(p.nx);
  const int residues = int(p.residues), lanes = by.lanes, span = by.span;
  const int tid = threadIdx.x, threads = blockDim.x;
  const uint32_t many = uint32_t(b.many), i = at.unit % many;
  const int t0 = int(at.unit / many) * span;
  const bool live = at.x < nx;
  const int64_t z = p.member[b.first + i];
  cx *small = staged + ROWS * WIDE, *turned = small + ROWS * span;
  cx *fold = turned + residues * span * WIDE;
  // The thread's values along y: piece s of the line, at place t.
  int s[EACH], t[EACH];
  bool has[EACH];
  cx acc[EACH];
#pragma unroll
  for (int e = 0; e < EACH; ++e) {
    const int n = at.lane + e * lanes;
    s[e] = n % g, t[e] = n / g;
    has[e] = live && t[e] < span && t0 + t[e] < m;
    acc[e] = cx{0, 0};
  }
  for (int k = tid; k < residues * g; k += threads)
    fold[k] = p.fold[k];
  for (int64_t c = 0; c < b.coils; ++c) {
    const cx *row = rows + (c * b.held + b.first - b.base + i) * p.rows * nx + at.x;
    // Asked for here, used at the end: the wait for the map is that for the rows.
    const cx *map = p.maps + ((b.coil + c) * p.nz + z) * p.ny * nx + at.x;
    cx v[EACH];
#pragma unroll
    for (int e = 0; e < EACH; ++e)
      v[e] = has[e] ? map[int64_t(s[e] * m + t0 + t[e]) * nx] : cx{0, 0};
    for (int64_t j0 = 0; j0 < p.rows; j0 += ROWS) {
      const int left = int(p.rows - j0 < ROWS ? p.rows - j0 : ROWS);
      __syncthreads();
      for (int j = at.lane; j < left; j += lanes)
        staged[j * WIDE + at.tx] = live ? row[(j0 + j) * nx] : cx{0, 0};
      if (c == 0 || p.rows > ROWS) {
        for (int j = tid; j < left; j += threads)
          residue[j] = p.residue[j0 + j];
        for (int k = tid; k < left * span; k += threads)
          small[k] = t0 + k % span < m ? p.small[(j0 + k / span) * m + t0 + k % span] : cx{0, 0};
      }
      __syncthreads();
      for (int k = at.lane; k < residues * span; k += lanes) {
        const int r = k / span, of = k % span;
        cx v = j0 ? turned[k * WIDE + at.tx] : cx{0, 0};
        for (int j = 0; j < left; ++j)
          if (residue[j] == r)
            add_conj_times(v, small[j * span + of], staged[j * WIDE + at.tx]);
        turned[k * WIDE + at.tx] = v;
      }
    }
    __syncthreads();
    if (!live)
      continue;
#pragma unroll
    for (int e = 0; e < EACH; ++e)
      if (has[e]) {
        cx x{0, 0};
        for (int r = 0; r < residues; ++r)
          add_conj_times(x, fold[r * g + s[e]], turned[(r * span + t[e]) * WIDE + at.tx]);
        add_conj_times(acc[e], v[e], x);
      }
  }
  const int64_t plane = p.ny * nx;
  cx *to = out + (packed ? int64_t(i) : z) * plane + at.x;
#pragma unroll
  for (int e = 0; e < EACH; ++e)
    if (has[e]) {
      const int64_t y = int64_t(s[e] * m + t0 + t[e]) * nx;
      to[y] = to[y] + acc[e];
    }
}
void spread(const Read &p, const Batch &b, const cx *rows, cx *out, bool packed) {
  const cudaStream_t stream = nullptr;
  const int m = int(p.ny / p.g), g = int(p.g);
  Shape by{1, std::min({m, ROWS * 2, std::max(1, MOST * EACH / g)})};
  const auto room = [&] {
    return sizeof(cx) * size_t(ROWS * (WIDE + by.span) + p.residues * (by.span * WIDE + g));
  };
  while (by.span > 1 && room() > SHARED)
    --by.span;
  by.lanes = (by.span * g + EACH - 1) / EACH;
  const unsigned all = blocks(p.nx, b.many * ((m + by.span - 1) / by.span), 1);
  k_spread<<<all, WIDE * by.lanes, room(), stream>>>(p, b, rows, out, packed, by);
}

// ------------------------------------------------ coils as kernels: the spectrum

/// A transform along y in two halves: the image, or each coil's (with maps), to
/// lines folded for every residue, (coil, partition, residue, place, x), and
/// from there to `places` at its other end, (coil, partition, place, x).  Unlike
/// the kernels above it makes any number of places in one pass over the maps.
struct Halves {
  const cx *fold, *small;
  const int32_t *first; // the stretches of places of a residue
  int64_t places, residues, g;
  int64_t held, before; // partitions of a coil at the other end, those in front
  bool maps;
  __host__ int64_t half(const Read &p) const { return residues * (p.ny / g) * p.nx; }
  __host__ int64_t coils(const Batch &b) const { return maps ? b.coils : 1; }
};
__host__ Halves of_rows(const Read &p, const Batch &b) {
  return {p.fold, p.small, p.small_first, p.rows, p.residues, p.g, b.held, b.first - b.base, true};
}
__host__ Halves of_spectrum(const Read &p, const Batch &b) {
  return {p.deep_fold, p.deep_small, p.deep_first, p.places, p.deep_residues, p.deep_g, b.many,
          0,           false};
}

/// The first half (SMALL false), the second, or the adjoint of the second (BACK).
template <bool SMALL, bool BACK>
__global__ void k_half(Read p, Batch b, Halves h, const cx *from, cx *to, int wide, int lanes) {
  extern __shared__ cx staged[]; // (inputs, wide)
  const Place at(p.nx, wide);
  const int m = int(p.ny / h.g), g = int(h.g), residues = int(h.residues);
  // A block has a residue of a partition, or a place of its folded line.
  const uint32_t each = SMALL ? uint32_t(residues) : uint32_t(m);
  const int64_t unit = at.unit / each, i = unit % b.many, c = unit / b.many, nx = p.nx;
  const int own = int(at.unit % each), lane = at.lane;
  if (at.x >= nx) {
    __syncthreads();
    return;
  }
  const int64_t image = (int64_t(p.member[b.first + i]) * p.ny + own) * nx + at.x, step = m * nx;
  const int q0 = SMALL ? h.first[own] : 0;
  const int outer = SMALL ? h.first[own + 1] - q0 : residues, inner = SMALL ? m : g;
  const int inputs = BACK ? outer : inner, outputs = BACK ? inner : outer;
  // The half way, and the other end.
  const int64_t half = ((unit * residues + (SMALL ? own : 0)) * m + (SMALL ? 0 : own)) * nx + at.x;
  const int64_t end = ((c * h.held + h.before + i) * h.places + q0) * nx + at.x;
  if (SMALL) {
    const cx *in = from + (BACK ? end : half);
    for (int k = lane; k < inputs; k += lanes)
      staged[k * wide + at.tx] = in[k * nx];
  } else {
    const cx *map = h.maps ? p.maps + (b.coil + c) * p.nz * p.ny * nx + image : nullptr;
    const float *scale = !h.maps && p.scale ? p.scale + image : nullptr;
    for (int k = lane; k < inputs; k += lanes) {
      const cx v = from[image + k * step];
      staged[k * wide + at.tx] = map ? map[k * step] * v : scale ? scale[k * step] * v : v;
    }
  }
  __syncthreads();
  const cx *matrix = SMALL ? h.small + int64_t(q0) * m : h.fold;
  cx *out = to + (SMALL && !BACK ? end : half);
  for (int o = lane; o < outputs; o += lanes) {
    cx v{0, 0};
    for (int k = 0; k < inputs; k += 4) {
      cx w[4], x[4];
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (k + e < inputs) {
          w[e] = BACK ? matrix[(k + e) * inner + o] : matrix[o * inner + k + e];
          x[e] = staged[(k + e) * wide + at.tx];
        }
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (k + e < inputs) {
          if (BACK)
            add_conj_times(v, w[e], x[e]);
          else
            add_times(v, w[e], x[e]);
        }
    }
    out[o * (SMALL ? nx : step)] = v;
  }
}

/// The adjoint of the first half, summed over the coils: it `add`s to the image,
/// or replaces it.  `packed`: the partitions of `to` lie as in the batch.
__global__ void k_unfold(Read p, Batch b, Halves h, const cx *from, cx *to, int wide, int lanes,
                         bool packed, bool add) {
  extern __shared__ cx staged[]; // folded[residues][wide], sum[g][wide]
  const Place at(p.nx, wide);
  const int m = int(p.ny / h.g), g = int(h.g), residues = int(h.residues), lane = at.lane;
  const int64_t i = at.unit / uint32_t(m), nx = p.nx, step = m * nx;
  const int own = int(at.unit % uint32_t(m)), coils = h.maps ? int(b.coils) : 1;
  const bool live = at.x < nx;
  const int64_t line = int64_t(own) * nx + at.x, z = p.member[b.first + i];
  const int64_t image = z * p.ny * nx + line;
  cx *sum = staged + residues * wide + at.tx;
  for (int s = lane; s < g; s += lanes)
    sum[s * wide] = cx{0, 0};
  for (int c = 0; c < coils; ++c) {
    const cx *in = from + (c * b.many + i) * residues * step + line;
    const cx *map = h.maps ? p.maps + (b.coil + c) * p.nz * p.ny * nx + image : nullptr;
    __syncthreads();
    for (int r = lane; r < residues; r += lanes)
      staged[r * wide + at.tx] = live ? in[r * step] : cx{0, 0};
    __syncthreads();
    if (!live)
      continue;
    for (int s = lane; s < g; s += lanes) {
      const cx of = map ? map[s * step] : cx{1, 0};
      cx v{0, 0};
      for (int r = 0; r < residues; ++r)
        add_conj_times(v, h.fold[r * g + s], staged[r * wide + at.tx]);
      add_conj_times(sum[s * wide], of, v);
    }
  }
  if (!live)
    return;
  const float *scale = !h.maps && p.scale ? p.scale + image : nullptr;
  cx *out = to + (packed ? i : z) * p.ny * nx + line;
  for (int s = lane; s < g; s += lanes) {
    const cx v = scale ? scale[s * step] * sum[s * wide] : sum[s * wide];
    out[s * step] = add ? out[s * step] + v : v;
  }
}

/// A batch's rows: every coil's kernels on x with the image's spectrum around a
/// row.  A lane has a row at a time, for `SIDE` coils.
__global__ void k_meet(Read p, Batch b, const cx *spectrum, cx *rows, int lanes, bool kept) {
  extern __shared__ cx staged[]; // (SIDE, my, WIDE)
  const Place at(p.nx, WIDE);
  const uint32_t many = uint32_t(b.many);
  const int64_t i = at.unit % many, c0 = int64_t(at.unit / many) * SIDE, nx = p.nx;
  const int my = int(p.my);
  if (at.x >= nx) {
    __syncthreads();
    return;
  }
  const auto line = [&](int c, int k) {
    return b.lines + (((c0 + c) * b.many + i) * my + k) * nx + at.x;
  };
  if (kept)
    for (int k = at.lane; k < SIDE * my; k += lanes)
      staged[k * WIDE + at.tx] = c0 + k / my < b.coils ? *line(k / my, k % my) : cx{0, 0};
  __syncthreads();
  const cx *of = spectrum + i * p.places * nx + at.x;
  for (int j = at.lane; j < p.rows; j += lanes) {
    const int32_t *meet = p.meet + int64_t(j) * my;
    cx acc[SIDE];
#pragma unroll
    for (int c = 0; c < SIDE; ++c)
      acc[c] = cx{0, 0};
    for (int k = 0; k < my; k += 4) {
      cx v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e)
        v[e] = k + e < my ? of[meet[k + e] * nx] : cx{0, 0};
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (k + e < my)
#pragma unroll
          for (int c = 0; c < SIDE; ++c)
            if (c0 + c < b.coils)
              add_times(acc[c], kept ? staged[(c * my + k + e) * WIDE + at.tx] : *line(c, k + e),
                        v[e]);
    }
#pragma unroll
    for (int c = 0; c < SIDE; ++c)
      if (c0 + c < b.coils)
        rows[(((c0 + c) * b.held + b.first - b.base + i) * p.rows + j) * nx + at.x] = acc[c];
  }
}

/// The adjoint, summed over the coils of the batch and added to the spectrum.  A
/// block has `lanes` EACH places of a partition, which stay in its registers
/// while the coils pass.
__global__ void k_part(Read p, Batch b, const cx *rows, cx *spectrum, int lanes, bool kept) {
  extern __shared__ cx staged[]; // row[rows][WIDE], line[my][WIDE]
  const Place at(p.nx, WIDE);
  const uint32_t many = uint32_t(b.many);
  const int64_t i = at.unit % many, nx = p.nx;
  const int my = int(p.my), all = int(p.rows);
  const int q0 = int(at.unit / many) * lanes * EACH + at.lane;
  const bool live = at.x < nx;
  int from[EACH], to[EACH];
  cx acc[EACH];
#pragma unroll
  for (int e = 0; e < EACH; ++e) {
    const int q = q0 + e * lanes;
    const bool has = live && q < p.places;
    from[e] = has ? p.meets[q] : 0, to[e] = has ? p.meets[q + 1] : 0;
    acc[e] = cx{0, 0};
  }
  for (int64_t c = 0; c < b.coils; ++c) {
    const cx *row = rows + (c * b.held + b.first - b.base + i) * p.rows * nx + at.x;
    const cx *line = b.lines + (c * b.many + i) * my * nx + at.x;
    if (kept) {
      __syncthreads();
      for (int k = at.lane; k < all + my; k += lanes)
        staged[k * WIDE + at.tx] = live ? (k < all ? row[k * nx] : line[(k - all) * nx]) : cx{0, 0};
      __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < EACH; ++e)
      for (int n = from[e]; n < to[e]; ++n) {
        const int j = p.pair[n] >> 16, k = p.pair[n] & 0xffff;
        add_conj_times(acc[e], kept ? staged[(all + k) * WIDE + at.tx] : line[k * nx],
                       kept ? staged[j * WIDE + at.tx] : row[j * nx]);
      }
  }
  cx *out = spectrum + i * p.places * nx + at.x;
#pragma unroll
  for (int e = 0; e < EACH; ++e)
    if (live && q0 + e * lanes < p.places) {
      cx *one = out + (q0 + e * lanes) * nx;
      *one = *one + acc[e];
    }
}

/// The width of a tile of which `many` numbers fit into shared memory; 0 if
/// none does.
int width(int64_t many) {
  int wide = WIDE;
  while (wide && many * wide * int64_t(sizeof(cx)) > 32 * 1024)
    wide /= 2;
  return wide;
}

/// Whether the rows of a shot are more than `k_read` makes in one pass.
bool in_halves(const Read &p) { return !p.kernels && p.rows > ROWS; }

/// Numbers half way, for a partition, or with maps for a coil's.
int64_t half_room(const Read &p) {
  const Batch b{};
  return p.kernels ? of_spectrum(p, b).half(p) : in_halves(p) ? of_rows(p, b).half(p) : 0;
}

/// The batch's partitions to the other end, by way of `half`, or back.
void there(const Read &p, const Batch &b, const Halves &h, cx *half, cx *end) {
  const cudaStream_t stream = nullptr;
  const int64_t m = p.ny / h.g, many = b.many * h.coils(b);
  const int one = width(h.g), two = width(m);
  k_half<false, false>
      <<<blocks(p.nx, many * m, 1, one), BLOCK, sizeof(cx) * size_t(h.g * one), stream>>>(
          p, b, h, p.image, half, one, BLOCK / one);
  k_half<true, false>
      <<<blocks(p.nx, many * h.residues, 1, two), BLOCK, sizeof(cx) * size_t(m * two), stream>>>(
          p, b, h, half, end, two, BLOCK / two);
}
void back(const Read &p, const Batch &b, const Halves &h, const cx *end, cx *half, cx *image,
          bool packed, bool add) {
  const cudaStream_t stream = nullptr;
  const int64_t m = p.ny / h.g;
  const int one = width(m), two = width(h.residues + h.g);
  k_half<true, true>
      <<<blocks(p.nx, b.many * h.coils(b) * h.residues, 1, one), BLOCK,
         sizeof(cx) * size_t(m * one), stream>>>(p, b, h, end, half, one, BLOCK / one);
  k_unfold<<<blocks(p.nx, b.many * m, 1, two), BLOCK, sizeof(cx) * size_t((h.residues + h.g) * two),
             stream>>>(p, b, h, half, image, two, BLOCK / two, packed, add);
}

void meet(const Read &p, const Batch &b, const cx *spectrum, cx *rows) {
  const cudaStream_t stream = nullptr;
  const size_t room = sizeof(cx) * size_t(SIDE * p.my * WIDE);
  const bool kept = room <= SHARED;
  const int lanes = int(std::min<int64_t>(p.rows, 2 * LANES));
  k_meet<<<blocks(p.nx, b.many * ((b.coils + SIDE - 1) / SIDE), 1), WIDE * lanes, kept ? room : 0,
           stream>>>(p, b, spectrum, rows, lanes, kept);
}
void part(const Read &p, const Batch &b, const cx *rows, cx *spectrum) {
  const cudaStream_t stream = nullptr;
  const size_t room = sizeof(cx) * size_t((p.rows + p.my) * WIDE);
  const bool kept = room <= SHARED;
  const int lanes = int(std::min<int64_t>((p.places + EACH - 1) / EACH, MOST));
  const int64_t each = lanes * EACH;
  k_part<<<blocks(p.nx, b.many * ((p.places + each - 1) / each), 1), WIDE * lanes, kept ? room : 0,
           stream>>>(p, b, rows, spectrum, lanes, kept);
}

/// What the normal does along z, on whole groups of partitions in place.
__global__ void k_couple(Read p, Batch b, cx *rows, int wide, int lanes) {
  extern __shared__ cx staged[]; // (partitions of the batch, wide)
  const Place at(p.nx, wide);
  const int64_t c = at.unit / uint32_t(p.rows), j = at.unit % uint32_t(p.rows);
  const bool live = c < b.coils && at.x < p.nx;
  cx *of = rows + (c * b.many * p.rows + j) * p.nx + at.x;
  const int64_t step = p.rows * p.nx;
  const int lane = at.lane; // the lanes of a block share its partitions
  if (live)
    for (int64_t i = lane; i < b.many; i += lanes)
      staged[i * wide + at.tx] = of[i * step];
  __syncthreads();
  if (!live)
    return;
  for (int64_t i = lane; i < b.many; i += lanes) {
    const int64_t e = int64_t(p.kind[j]) * p.nz + p.member[b.first + i];
    cx v{0, 0};
    for (int k = p.along.start[e]; k < p.along.start[e + 1]; ++k)
      add_times(v, p.along.value[k], staged[(p.place[p.along.column[k]] - b.first) * wide + at.tx]);
    of[i * step] = v;
  }
}

/// The lines from the rows of all partitions.
__global__ void k_lines(Read p, Batch b, const cx *rows) {
  const Place at(p.nx, WIDE);
  const int64_t c = at.own / uint32_t(p.count), l = at.own % uint32_t(p.count);
  if (c >= b.coils || at.x >= p.nx)
    return;
  const int from = p.across.start[p.partition[l]], to = p.across.start[p.partition[l] + 1];
  cx v{0, 0};
  for (int k = from; k < to; ++k)
    add_times(v, p.across.value[k],
              rows[((c * p.nz + p.place[p.across.column[k]]) * p.rows + p.row[l]) * p.nx + at.x]);
  p.lines[((b.coil + c) * p.count + l) * p.nx + at.x] = v;
}

/// The adjoint: a row of all partitions from the lines that read it.
__global__ void k_rows(Read p, Batch b, cx *rows, int wide, int lanes) {
  extern __shared__ cx staged[]; // (partitions, wide)
  const Place at(p.nx, wide);
  const int64_t c = at.unit / uint32_t(p.rows), j = at.unit % uint32_t(p.rows);
  if (c >= b.coils || at.x >= p.nx)
    return;
  const int lane = at.lane;
  for (int64_t i = lane; i < p.nz; i += lanes)
    staged[i * wide + at.tx] = cx{0, 0};
  for (int n = p.first[j]; n < p.first[j + 1]; ++n) {
    const int64_t l = p.line[n];
    const cx v = p.lines[((b.coil + c) * p.count + l) * p.nx + at.x];
    const int to = p.across.start[p.partition[l] + 1];
    for (int k = p.across.start[p.partition[l]]; k < to; ++k) {
      const int i = p.place[p.across.column[k]];
      if (i % lanes == lane)
        add_conj_times(staged[i * wide + at.tx], p.across.value[k], v);
    }
  }
  for (int64_t i = lane; i < p.nz; i += lanes)
    rows[((c * p.nz + i) * p.rows + j) * p.nx + at.x] = staged[i * wide + at.tx];
}

/// Partitions from where the batch has them into the image.
__global__ void k_back(Read p, Batch b, const cx *from) {
  const Place at(p.nx, WIDE);
  const int64_t i = at.own / uint32_t(p.ny), y = at.own % uint32_t(p.ny);
  if (i < b.many && at.x < p.nx)
    p.image[(int64_t(p.member[b.first + i]) * p.ny + y) * p.nx + at.x] = from[at.own * p.nx + at.x];
}

// ------------------------------------------------------------------ the passes

/// One pass, as its kernels take it.
struct Shear {
  cx *a, *b; // the volumes
  Pass pass, rate;
  double *sums; // of the pass: lo, hi, moved
  int64_t what;
  int size[3]; // x, y, z
};

/// What a line along the pass's axis is multiplied by: its shift in voxels, its
/// change, and where it is.
struct Along {
  float d, rate, lo, hi;
  __device__ __forceinline__ Along(const Shear &r, int axis, const int (&where)[3]) {
    const int o = axis == 0 ? 1 : 0, u = axis == 2 ? 1 : 2;
    lo = float(where[o] - r.size[o] / 2), hi = float(where[u] - r.size[u] / 2);
    d = float(r.pass.moved) + float(r.pass.lo) * lo + float(r.pass.hi) * hi;
    rate = r.what == TANGENT ? float(r.rate.moved) + float(r.rate.lo) * lo + float(r.rate.hi) * hi
                             : 0.f;
  }
};
__device__ __forceinline__ int k_of(int k, int n) { return k < (n + 1) / 2 ? k : k - n; }
/// Entry k of a line's spectrum, or of two: returns its part of the gradient.
__device__ __forceinline__ double ramp(const Shear &r, const Along &of, int k, int n, cx &a,
                                       cx *b) {
  const float f = float(k_of(k, n)) / float(n), scale = 1.f / float(n);
  const cx x = a, y = b ? *b : cx{0, 0};
  double by = 0;
  cx turn, dy{0, 0};
  unit((r.what == ADJOINT || r.what == GRADIENT ? 2.f : -2.f) * f * of.d, &turn.y, &turn.x);
  turn = scale * turn;
  if (r.what == TANGENT) {
    const float c = -2 * float(M_PI) * of.rate * f;
    dy = cx{-c * x.y, c * x.x};
  } else if (r.what == GRADIENT) {
    by = 2 * M_PI * k_of(k, n) * (double(y.x) * x.y - double(y.y) * x.x) / (double(n) * n);
  }
  a = turn * x;
  if (b)
    *b = turn * (y + dy);
  return by;
}
/// The threads' parts of the gradient, over `part` (3 x threads), to the sums.
__device__ void add_up(double *sums, double *part, double lo, double hi, double by) {
  const int tid = threadIdx.x, all = blockDim.x;
  part[tid] = lo, part[all + tid] = hi, part[2 * all + tid] = by;
  __syncthreads();
  if (tid < 3) {
    double sum = 0;
    for (int i = 0; i < all; ++i)
      sum += part[tid * all + i];
    atomicAdd(sums + tid, sum);
  }
}

/// The ramp alone, between the runtime's transforms.
__global__ void k_ramp(Shear r) {
  __shared__ double part[3 * BLOCK];
  const Place at(r.size[0], WIDE);
  double by = 0, lo = 0, hi = 0;
  if (at.x < r.size[0] && at.own < uint32_t(r.size[1] * r.size[2])) {
    const int where[3] = {at.x, int(at.own % uint32_t(r.size[1])),
                          int(at.own / uint32_t(r.size[1]))};
    const Along of(r, int(r.pass.axis), where);
    const int64_t e = int64_t(at.own) * r.size[0] + at.x;
    by = ramp(r, of, where[r.pass.axis], r.size[r.pass.axis], r.a[e], r.b ? r.b + e : nullptr);
    if (r.what == GRADIENT)
      lo = of.lo * by, hi = of.hi * by;
  }
  if (r.what == GRADIENT)
    add_up(r.sums, part, lo, hi, by);
}

/// A number of a volume from the images, and one back into them.
__device__ __forceinline__ cx taken(const Move &m, int v, int64_t e) {
  cx sum = m.load[v][e];
  if (m.basis) {
    const int64_t size = m.nz * m.ny * m.nx;
    sum = m.basis[0] * sum;
    for (int64_t k = 1; k < m.K; ++k)
      add_times(sum, m.basis[k], m.load[v][k * size + e]);
  }
  return m.phase ? m.phase[e] * sum : sum;
}
__device__ __forceinline__ void given(const Move &m, int v, int64_t e, cx x) {
  if (m.phase)
    x = conj(m.phase[e]) * x;
  for (int64_t k = 0; k < m.K; ++k) {
    cx &o = m.add[v][k * m.nz * m.ny * m.nx + e];
    o = o + (m.basis ? conj(m.basis[k]) * x : x);
  }
}

/// cos and sin of 2 pi k / M, for a compiler to put into the code.
constexpr double PI = 3.14159265358979323846;
constexpr double series(double x, double term, int n) {
  double sum = 0;
  for (int k = n; k < 40; k += 2) {
    sum += term;
    term *= -x * x / ((k + 1) * (k + 2));
  }
  return sum;
}
constexpr double angle(int k, int M) { return 2 * PI * (2 * k < M ? k : k - M) / M; }
template <int M, int k> constexpr float COS = float(series(angle(k % M, M), 1, 0));
template <int M, int k> constexpr float SIN = float(series(angle(k % M, M), angle(k % M, M), 1));

/// The transform of an odd number M of values, in registers from start to end:
/// lines/transform.h's `odd`, whose loops over a table are written out here.  A
/// line of 496 is 31 x 16, and with its 31 values in a thread's local memory its
/// pass took three times as long as cuFFT's.
template <int M, int SIGN> struct Odd {
  // a[t] + a[M - t] at t, a[t] - a[M - t] at M - t: frequencies r and M - r.
  template <int r, int... t>
  static __device__ __forceinline__ void pair(const cx (&a)[M], cx (&y)[M],
                                              std::integer_sequence<int, t...>) {
    const cx even = {a[0].x + ((COS<M, r *(t + 1)> * a[t + 1].x) + ...),
                     a[0].y + ((COS<M, r *(t + 1)> * a[t + 1].y) + ...)};
    const cx uneven = {((SIN<M, r *(t + 1)> * a[M - 1 - t].x) + ...),
                       ((SIN<M, r *(t + 1)> * a[M - 1 - t].y) + ...)};
    constexpr float way = SIGN < 0 ? 1.f : -1.f;
    y[r] = {even.x + way * uneven.y, even.y - way * uneven.x};
    y[M - r] = {even.x - way * uneven.y, even.y + way * uneven.x};
  }
  template <int... r>
  static __device__ __forceinline__ void all(const cx (&a)[M], cx (&y)[M],
                                             std::integer_sequence<int, r...>) {
    (pair<r + 1>(a, y, std::make_integer_sequence<int, M / 2>{}), ...);
  }
  static __device__ __forceinline__ void run(cx (&a)[M], cx (&y)[M]) {
    y[0] = a[0];
#pragma unroll
    for (int t = 1; t <= M / 2; ++t) {
      const cx sum = a[t] + a[M - t], less = a[t] - a[M - t];
      a[t] = sum, a[M - t] = less;
      y[0] = y[0] + sum;
    }
    all(a, y, std::make_integer_sequence<int, M / 2>{});
  }
};

using mrlang_lines::cplx;
using mrlang_lines::Length;
#ifdef MRLANG_CARD_ON_HOST
#define ONCE static
#else
#define ONCE static __device__ __noinline__
#endif

/// The stage of an odd factor on runs of L values: odd_forward and odd_inverse
/// of lines/transform.h.
template <int M, int SIGN>
ONCE void odd_stage(cx *tile, int Q, int P, int L, const cx *tw, int tid, int threads) {
  const int N = L / M, step = P / L, log2 = 31 - __builtin_clz(unsigned(Q));
  for (int k = tid; k < P / M * Q; k += threads) {
    const int c = k & (Q - 1), at = k >> log2, j = at % N;
    cx *const p = tile + size_t(at / N * L + j) * Q + c;
    cx a[M], y[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
      a[t] = p[size_t(t * N) * Q];
      if (SIGN > 0 && t)
        a[t] = conj(tw[t * j * step]) * a[t];
    }
    Odd<M, SIGN>::run(a, y);
#pragma unroll
    for (int r = 0; r < M; ++r)
      p[size_t(r * N) * Q] = SIGN < 0 && r ? tw[r * j * step] * y[r] : y[r];
  }
}
template <int SIGN>
__device__ void odd_any(cx *tile, int Q, int P, int L, int M, const cx *tw, int tid, int threads) {
  switch (M) {
#define STAGE(m)                                                                                   \
  case m:                                                                                          \
    return odd_stage<m, SIGN>(tile, Q, P, L, tw, tid, threads);
    STAGE(3) STAGE(5) STAGE(7) STAGE(9) STAGE(11) STAGE(13) STAGE(15) STAGE(25) STAGE(31)
#undef STAGE
  }
  cplx *const lines = reinterpret_cast<cplx *>(tile);
  const cplx *const table = reinterpret_cast<const cplx *>(tw);
  if (SIGN < 0)
    mrlang_lines::odd_forward<0>(lines, Q, Q, P, L, M, table, P, tid, threads);
  else
    mrlang_lines::odd_inverse<0>(lines, Q, Q, P, L, M, table, P, tid, threads);
}

/// `forward` and `inverse` of lines/transform.h, with these stages.
ONCE void forward(cx *tile, int Q, Length l, const cx *tw, int tid, int threads) {
  const int P = int(l.P), outer = int(l.outer), odd = int(l.odd);
  cplx *const lines = reinterpret_cast<cplx *>(tile);
  const cplx *const table = reinterpret_cast<const cplx *>(tw);
  if (odd > 1) {
    odd_any<-1>(tile, Q, P, P, outer, tw, tid, threads);
    MRLANG_SYNC();
    if (outer != odd) {
      odd_any<-1>(tile, Q, P, P / outer, odd / outer, tw, tid, threads);
      MRLANG_SYNC();
    }
  }
  const unsigned S = mrlang_lines::local_steps(l.log2);
  for (unsigned h = P / odd / 2; h >= (1u << S); h /= 4) {
    mrlang_lines::shared4::forward(lines, Q, Q, P, h, table, P, tid, threads);
    MRLANG_SYNC();
  }
  switch (S) {
  case 1:
    mrlang_lines::local<1>::forward(lines, Q, Q, P, table, P, tid, threads);
    break;
  case 2:
    mrlang_lines::local<2>::forward(lines, Q, Q, P, table, P, tid, threads);
    break;
  case 3:
    mrlang_lines::local<3>::forward(lines, Q, Q, P, table, P, tid, threads);
    break;
  default:
    mrlang_lines::local<4>::forward(lines, Q, Q, P, table, P, tid, threads);
  }
  MRLANG_SYNC();
}
ONCE void inverse(cx *tile, int Q, Length l, const cx *tw, int tid, int threads) {
  const int P = int(l.P), outer = int(l.outer), odd = int(l.odd);
  cplx *const lines = reinterpret_cast<cplx *>(tile);
  const cplx *const table = reinterpret_cast<const cplx *>(tw);
  const unsigned S = mrlang_lines::local_steps(l.log2);
  switch (S) {
  case 1:
    mrlang_lines::local<1>::inverse(lines, Q, Q, P, table, P, tid, threads);
    break;
  case 2:
    mrlang_lines::local<2>::inverse(lines, Q, Q, P, table, P, tid, threads);
    break;
  case 3:
    mrlang_lines::local<3>::inverse(lines, Q, Q, P, table, P, tid, threads);
    break;
  default:
    mrlang_lines::local<4>::inverse(lines, Q, Q, P, table, P, tid, threads);
  }
  MRLANG_SYNC();
  for (unsigned h = 1u << (S + 1); h <= unsigned(P / odd / 2); h *= 4) {
    mrlang_lines::shared4::inverse(lines, Q, Q, P, h, table, P, tid, threads);
    MRLANG_SYNC();
  }
  if (odd > 1) {
    if (outer != odd) {
      odd_any<1>(tile, Q, P, P / outer, odd / outer, tw, tid, threads);
      MRLANG_SYNC();
    }
    odd_any<1>(tile, Q, P, P, outer, tw, tid, threads);
    MRLANG_SYNC();
  }
}

/// A whole pass on a tile of `wide` lines of each volume, side by side: read,
/// transformed, turned, transformed back, written.  The first pass reads the
/// images, where the volume starts from them, and the last adds to them.
template <int AXIS, int VOLUMES>
__global__ void k_shear(Move m, Shear r, Length l, int wide, bool first, bool last) {
  extern __shared__ cx staged[]; // tile[n][volumes x wide], then the transform's table
  const int tid = threadIdx.x, threads = blockDim.x;
  const int n = int(l.P), nx = r.size[0], ny = r.size[1], nz = r.size[2];
  const int Q = VOLUMES * wide, log2 = 31 - __builtin_clz(unsigned(wide));
  cx *const table = staged + n * Q;
  // Line c of the block starts at `start` + c `next`, and goes on by `step`.
  const uint32_t block = blockIdx.x, tiles = (uint32_t(nx) + wide - 1) / wide;
  const uint32_t across = AXIS ? block % tiles * wide : 0, other = AXIS ? block / tiles : 0;
  const int64_t step = AXIS == 0 ? 1 : AXIS == 1 ? nx : int64_t(ny) * nx;
  const int64_t next = AXIS ? 1 : nx;
  const int64_t start = AXIS == 0   ? int64_t(block) * wide * nx
                        : AXIS == 1 ? int64_t(other) * ny * nx + across
                                    : int64_t(other) * nx + across;
  const auto live = [&](int c) {
    return AXIS ? int(across) + c < nx : int64_t(block) * wide + c < int64_t(ny) * nz;
  };
  // Threads that are neighbours are so in memory too: along the lines of x, and
  // across the others.
  const auto every = [&](const auto &what) {
    if (AXIS == 0) {
      for (int c = 0; c < wide; ++c)
        for (int j = tid; j < n; j += threads)
          what(j, c);
    } else {
      for (int k = tid; k < n * wide; k += threads)
        what(k >> log2, k & (wide - 1));
    }
  };
  const auto from = [&](int v) { return v ? r.b : r.a; };
  every([&](int j, int c) {
    const int64_t e = start + c * next + j * step;
#pragma unroll
    for (int v = 0; v < VOLUMES; ++v)
      staged[j * Q + v * wide + c] = !live(c)             ? cx{0, 0}
                                     : first && m.load[v] ? taken(m, v, e)
                                                          : from(v)[e];
  });
  for (int k = tid; k < n; k += threads)
    unit(-2.f * float(2 * k < n ? k : k - n) / float(n), &table[k].y, &table[k].x);
  __syncthreads();
#ifdef MRLANG_CARD_ON_HOST // where the transform is written for one thread
  if (!tid)
    forward(staged, Q, l, table, 0, 1);
  __syncthreads();
#else
  forward(staged, Q, l, table, tid, threads);
#endif
  double by = 0, lo = 0, hi = 0; // touched for the gradient alone: a card's doubles are slow
  for (int k = tid; k < n * wide; k += threads) {
    const int c = k & (wide - 1), at = k >> log2;
    if (!live(c))
      continue;
    const uint32_t row = AXIS ? 0 : block * wide + c;
    const int where[3] = {int(across) + c, int(AXIS == 0 ? row % uint32_t(ny) : other),
                          int(AXIS == 0 ? row / uint32_t(ny) : other)};
    const Along of(r, AXIS, where);
    cx *const x = staged + at * Q + c;
    const double g =
        ramp(r, of, int(mrlang_lines::order(l, at)), n, *x, VOLUMES == 2 ? x + wide : nullptr);
    if (r.what == GRADIENT)
      lo += of.lo * g, hi += of.hi * g, by += g;
  }
  __syncthreads();
#ifdef MRLANG_CARD_ON_HOST
  if (!tid)
    inverse(staged, Q, l, table, 0, 1);
  __syncthreads();
#else
  inverse(staged, Q, l, table, tid, threads);
#endif
  every([&](int j, int c) {
    if (!live(c))
      return;
    const int64_t e = start + c * next + j * step;
#pragma unroll
    for (int v = 0; v < VOLUMES; ++v) {
      const cx x = staged[j * Q + v * wide + c];
      if (last && m.add[v])
        given(m, v, e, x);
      else
        from(v)[e] = x;
    }
  });
  if (r.what == GRADIENT) {
    __syncthreads();
    add_up(r.sums, reinterpret_cast<double *>(staged), lo, hi, by);
  }
}

/// The same on their own, beside the runtime's transforms.
__global__ void k_take(Move m, int v) {
  const Place at(m.nx, WIDE);
  if (at.x < m.nx && at.own < uint32_t(m.nz * m.ny))
    m.work[v][at.own * m.nx + at.x] = taken(m, v, at.own * m.nx + at.x);
}
__global__ void k_give(Move m, int v) {
  const Place at(m.nx, WIDE);
  if (at.x < m.nx && at.own < uint32_t(m.nz * m.ny))
    given(m, v, at.own * m.nx + at.x, m.work[v][at.own * m.nx + at.x]);
}

/// The runtime's transform along one axis of a volume.
void transform(const Move &m, cx *volume, int64_t axis, bool inverse) {
  struct {
    void *allocated, *aligned;
    int64_t offset, size[3], stride[3];
  } h = {volume, volume, 0, {m.nz, m.ny, m.nx}, {m.ny * m.nx, m.nx, 1}};
  using Fft = void (*)(int64_t, void *, int64_t, int64_t);
  reinterpret_cast<Fft>(m.fft)(3, &h, int64_t(1) << (2 - axis), inverse ? 1 : 0);
}

/// Lines of each volume that a block has of a pass along an axis of `n`; 0 if
/// its transform is not one that a kernel does.
int tile_of(int64_t n, int volumes, Length *l) {
  if (!mrlang_lines::length_of(unsigned(n), l))
    return 0;
  int wide = WIDE / volumes;
  while (wide > 1 && sizeof(cx) * size_t(n * (volumes * wide + 1)) > SHARED)
    wide /= 2;
  // Fewer than four neighbours are a fraction of what the card fetches.
  return wide < 4 / volumes ? 0 : wide;
}

void move(const Move &m) {
  const int volumes = m.what >= TANGENT ? 2 : 1;
  const unsigned all = blocks(m.nx, m.nz * m.ny);
  const cudaStream_t stream = nullptr;
  const int64_t size[3] = {m.nx, m.ny, m.nz}, voxels = m.nz * m.ny * m.nx;
  double *sums = reinterpret_cast<double *>(m.room);
  if (m.what == GRADIENT)
    cudaMemsetAsync(sums, 0, sizeof(double) * size_t(3 * m.count), stream);
  bool taken = false, given = false;
  const auto take = [&] {
    for (int v = 0; v < volumes; ++v)
      if (m.load[v]) {
        k_take<<<all, BLOCK, 0, stream>>>(m, v);
      }
    taken = true;
  };
  for (int64_t n = 0; n < m.count; ++n) {
    const int64_t i = m.what == ADJOINT || m.what == GRADIENT ? m.count - 1 - n : n;
    Shear r{};
    r.a = m.work[0], r.b = volumes == 2 ? m.work[1] : nullptr;
    r.pass = m.passes[i], r.what = m.what, r.sums = sums + 3 * i;
    if (m.rates)
      r.rate = m.rates[i];
    for (int a = 0; a < 3; ++a)
      r.size[a] = int(size[a]);
    const int64_t axis = r.pass.axis, along = size[axis];
    Length l;
    if (const int wide = tile_of(along, volumes, &l)) {
      const size_t room = std::max(sizeof(cx) * size_t(along * (volumes * wide + 1)),
                                   sizeof(double) * size_t(3 * PASS));
      const int64_t lines = voxels / along;
      const unsigned count = axis ? unsigned((m.nx + wide - 1) / wide * (lines / m.nx))
                                  : unsigned((lines + wide - 1) / wide);
      given = n == m.count - 1;
#define SHEAR(a, v)                                                                                \
  if (axis == a && volumes == v) {                                                                 \
    k_shear<a, v><<<count, PASS, room, stream>>>(m, r, l, wide, !taken, given);                    \
  }
      SHEAR(0, 1)
      SHEAR(1, 1)
      SHEAR(2, 1)
      SHEAR(0, 2)
      SHEAR(1, 2) SHEAR(2, 2)
#undef SHEAR
          taken = true;
      continue;
    }
    if (!taken)
      take();
    for (int v = 0; v < volumes; ++v)
      transform(m, m.work[v], axis, false);
    k_ramp<<<all, BLOCK, 0, stream>>>(r);
    for (int v = 0; v < volumes; ++v)
      transform(m, m.work[v], axis, true);
  }
  if (!taken)
    take();
  for (int v = 0; v < volumes; ++v)
    if (m.add[v] && !given) {
      k_give<<<all, BLOCK, 0, stream>>>(m, v);
    }
  if (m.what == GRADIENT && m.count) {
    cudaMemcpyAsync(m.gradient, sums, sizeof(double) * size_t(3 * m.count), cudaMemcpyDeviceToHost,
                    stream);
    cudaStreamSynchronize(stream);
  }
}

// ------------------------------------------------------------- a shot's lines

/// The numbers that a coil's partition takes where maps are kernels.
int64_t map_room(const Read &p) { return p.kernels ? p.my * p.nx : 0; }

/// The batch's kernels on x, at `room`; none where maps are given.
const cx *make_lines(const Read &p, Batch b, cx *room) {
  if (!p.kernels)
    return nullptr;
  const cudaStream_t stream = nullptr;
  k_onto_x<<<blocks(p.nx, b.coils * b.many * p.my), BLOCK, 0, stream>>>(p, b, room);
  return room;
}

int64_t normal(const Read &p) {
  const cudaStream_t stream = nullptr;
  int64_t most = 1;
  for (int64_t q = 0; q < p.groups; ++q)
    most = std::max<int64_t>(most, p.group[q + 1] - p.group[q]);
  // What a partition takes once, and for each coil: with kernels, its spectrum
  // there and back, and half way to it what the coils then use.
  const bool halves = in_halves(p); // half the way a coil, or once
  const int64_t half = p.kernels ? half_room(p) : 0;
  const int64_t line = p.rows * p.nx + map_room(p) + (halves ? half_room(p) : 0);
  const int64_t plane = (p.kernels ? 2 * p.places : p.ny) * p.nx;
  // All coils of as many partitions as there is room for, or fewer coils.
  int64_t coils = p.coils, many = p.space / (plane + std::max(coils * line, half));
  many = std::min<int64_t>(many, 32 * 1024 / (WIDE * int64_t(sizeof(cx))));
  if (many < most) {
    many = most;
    coils = std::min((p.space / many - plane) / line, p.coils);
    if (p.space / many - plane < half)
      return 1;
  }
  const int wide = width(many), lanes = wide ? BLOCK / wide : 0;
  if (coils < 1 || !wide)
    return 1;
  for (int64_t q = 0; q < p.groups;) {
    Batch b{0, 0, p.group[q], 0, p.group[q], 0, nullptr};
    for (; q < p.groups && p.group[q + 1] - b.first <= many; ++q)
      b.held = b.many = p.group[q + 1] - b.first;
    cx *const sum = p.room, *const rows = sum + b.many * plane;
    cx *const spectrum = sum + b.many * p.places * p.nx; // with kernels
    if (p.kernels)
      there(p, b, of_spectrum(p, b), rows, spectrum);
    cudaMemsetAsync(sum, 0, sizeof(cx) * size_t(b.many * plane / (p.kernels ? 2 : 1)), stream);
    for (b.coil = 0; b.coil < p.coils; b.coil += coils) {
      b.coils = std::min(coils, p.coils - b.coil);
      b.lines = make_lines(p, b, rows + b.coils * b.many * p.rows * p.nx);
      if (p.kernels)
        meet(p, b, spectrum, rows);
      else if (halves)
        there(p, b, of_rows(p, b), rows + b.coils * b.many * p.rows * p.nx, rows);
      else
        read(p, b, rows);
      const size_t column = sizeof(cx) * size_t(b.many * wide);
      k_couple<<<blocks(p.nx, b.coils * p.rows, 1, wide), BLOCK, column, stream>>>(p, b, rows, wide,
                                                                                   lanes);
      if (p.kernels)
        part(p, b, rows, sum);
      else if (halves)
        back(p, b, of_rows(p, b), rows, rows + b.coils * b.many * p.rows * p.nx, sum, true, true);
      else
        spread(p, b, rows, sum, true);
    }
    if (p.kernels) {
      back(p, b, of_spectrum(p, b), sum, rows, p.image, false, false);
      continue;
    }
    k_back<<<blocks(p.nx, b.many * p.ny), BLOCK, 0, stream>>>(p, b, sum);
  }
  return 0;
}

int64_t there_or_back(const Read &p) {
  const cudaStream_t stream = nullptr;
  // The rows of all partitions, and the kernels of as many as leave room for a
  // coil; of these the spectrum too, and what is half way to it.
  const bool halves = in_halves(p);
  const int64_t held = p.nz * p.rows * p.nx, half = p.kernels ? half_room(p) : 0;
  const int64_t line = halves ? half_room(p) : map_room(p); // a coil's partition
  const int64_t once = p.kernels ? p.places * p.nx : 0;
  int64_t some = p.kernels || halves ? (p.nz + 3) / 4 : p.nz, coils;
  const auto fitting = [&] {
    int64_t c = std::min((p.space - some * once) / (held + some * line), p.coils);
    return std::min(c, (p.space - some * (once + half)) / held);
  };
  while ((coils = fitting()) < 1 && some > 1)
    some = (some + 1) / 2;
  const int wide = width(p.nz), lanes = wide ? BLOCK / wide : 0;
  if (coils < 1 || !wide)
    return 1;
  const size_t column = sizeof(cx) * size_t(p.nz * wide);
  if (p.way == SPREAD)
    cudaMemsetAsync(p.image, 0, sizeof(cx) * size_t(p.nz * p.ny * p.nx), stream);
  Batch b{0, 0, 0, p.nz, 0, p.nz, nullptr};
  for (; b.coil < p.coils; b.coil += coils) {
    b.coils = std::min(coils, p.coils - b.coil);
    const auto each = [&](const auto &call) { // a stretch of partitions
      for (int64_t first = 0; first < p.nz; first += some) {
        Batch a = b;
        a.first = first, a.many = std::min(some, p.nz - first);
        cx *const spectrum = p.room + b.coils * held, *const rest = spectrum + a.many * once;
        if (p.kernels && p.way == READ)
          there(p, a, of_spectrum(p, a), rest, spectrum);
        a.lines = make_lines(p, a, rest);
        call(a, spectrum, rest);
      }
    };
    if (p.way == READ) {
      each([&](Batch a, cx *spectrum, cx *rest) {
        if (p.kernels)
          meet(p, a, spectrum, p.room);
        else if (halves)
          there(p, a, of_rows(p, a), rest, p.room);
        else
          read(p, a, p.room);
      });
      k_lines<<<blocks(p.nx, b.coils * p.count), BLOCK, 0, stream>>>(p, b, p.room);
    } else {
      k_rows<<<blocks(p.nx, b.coils * p.rows, 1, wide), BLOCK, column, stream>>>(p, b, p.room, wide,
                                                                                 lanes);
      each([&](Batch a, cx *spectrum, cx *rest) {
        if (halves)
          return back(p, a, of_rows(p, a), p.room, rest, p.image, false, true);
        if (!p.kernels)
          return spread(p, a, p.room, p.image, false);
        cudaMemsetAsync(spectrum, 0, sizeof(cx) * size_t(a.many * once), stream);
        part(p, a, p.room, spectrum);
        back(p, a, of_spectrum(p, a), spectrum, rest, p.image, false, true); // over the kernels
      });
    }
  }
  return 0;
}

} // namespace

/// The passes of a `Move`, or the lines of a `Read`: one of the two is given.
/// The caller's stream, which every module of the card is given, is not used.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_rigid(const Move *m,
                                                                            const Read *p,
                                                                            void * /*stream*/) {
  if (m)
    move(*m);
  else if (const int64_t error = p->way == NORMAL ? normal(*p) : there_or_back(*p))
    return error;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_rigid_version() {
  return VERSION;
}
