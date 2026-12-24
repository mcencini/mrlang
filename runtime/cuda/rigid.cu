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

using namespace mrlang_rigid;

namespace {

#ifndef MRLANG_CARD_ON_HOST
constexpr int WIDE = 32;             // values of x a warp has, side by side in memory
constexpr int LANES = 4;             // warps a block has
constexpr int ROWS = 32;             // rows that one pass over the coil maps makes
constexpr int SPAN = 4;              // positions of a folded line staged at a time
constexpr int EACH = 4;              // values along y that a thread makes at a time
constexpr size_t SHARED = 46 * 1024; // of a block's 48 KiB, for what a kernel stages
#else
constexpr int WIDE = 4, LANES = 2, ROWS = 4, SPAN = 2, EACH = 2; // a test's lanes are threads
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
/// on, `held` of them; maps that are kernels for the batch alone.
struct Batch {
  int64_t coil, coils, first, many, base, held;
  const cx *maps;
};

/// The map of the batch's coil c on its partition i, which is z, at y = 0.
__device__ __forceinline__ const cx *map_of(const Read &p, const Batch &b, int64_t c, int64_t i,
                                            int64_t z) {
  return b.maps ? b.maps + (c * b.many + i) * p.ny * p.nx
                : p.maps + ((b.coil + c) * p.nz + z) * p.ny * p.nx;
}

/// Kernels to the batch's maps, along x and then along y.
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
/// A block has a plane's lines of its tile staged, and makes `EACH` rows a lane.
__global__ void k_onto_y(Read p, Batch b, const cx *lines, cx *maps) {
  extern __shared__ cx staged[]; // (my, WIDE)
  const Place at(p.nx, WIDE);
  const uint32_t sets = (uint32_t(p.ny) + LANES * EACH - 1) / (LANES * EACH);
  const uint32_t plane = at.unit / sets, i = plane % uint32_t(b.many);
  const int y0 = int(at.unit % sets) * LANES * EACH + at.lane, my = int(p.my);
  const bool live = at.x < p.nx;
  for (int k = at.lane; k < my; k += LANES)
    staged[k * WIDE + at.tx] = live ? lines[(int64_t(plane) * my + k) * p.nx + at.x] : cx{0, 0};
  __syncthreads();
  if (!live)
    return;
  cx v[EACH];
#pragma unroll
  for (int e = 0; e < EACH; ++e)
    v[e] = cx{0, 0};
  for (int k = 0; k < my; ++k) {
    const cx line = staged[k * WIDE + at.tx];
#pragma unroll
    for (int e = 0; e < EACH; ++e)
      if (y0 + e * LANES < p.ny)
        add_times(v[e], p.onto_y[(y0 + e * LANES) * my + k], line);
  }
#pragma unroll
  for (int e = 0; e < EACH; ++e) {
    const int64_t y = y0 + e * LANES;
    if (y >= p.ny)
      continue;
    if (p.scale)
      v[e] = p.scale[(p.member[b.first + i] * p.ny + y) * p.nx + at.x] * v[e];
    maps[(plane * p.ny + y) * p.nx + at.x] = v[e];
  }
}

/// Partitions of the image, seen by a coil a lane, onto the rows.  `ONE`: the
/// rows are all of one residue, and the folded line is a number in a register.
template <bool ONE> __global__ void k_read(Read p, Batch b, cx *rows, int span) {
  // small[ROWS][span], image[g][span][WIDE], then folded[residues][BLOCK]
  extern __shared__ cx staged[];
  __shared__ int residue[ROWS];
  const Place at(p.nx, WIDE);
  const int tid = threadIdx.x, m = int(p.ny / p.g), g = int(p.g), nx = int(p.nx);
  const int residues = int(p.residues);
  const uint32_t many = uint32_t(b.many), i = at.unit % many;
  const int64_t c = at.unit / many * LANES + at.lane, z = p.member[b.first + i];
  const bool within = at.x < nx, live = within && c < b.coils;
  const cx *map = live ? map_of(p, b, c, i, z) + at.x : nullptr;
  const cx *image = p.image + z * p.ny * nx + at.x;
  cx *seen = staged + ROWS * span, *folded = seen + g * span * WIDE + tid;

  for (int64_t j0 = 0; j0 < p.rows; j0 += ROWS) {
    const int left = int(p.rows - j0 < ROWS ? p.rows - j0 : ROWS);
    cx acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j)
      acc[j] = cx{0, 0};
    __syncthreads();
    for (int j = tid; j < left; j += BLOCK)
      residue[j] = p.residue[j0 + j];
    for (int t0 = 0; t0 < m; t0 += span) {
      const int some = m - t0 < span ? m - t0 : span;
      __syncthreads();
      for (int k = tid; k < ROWS * span; k += BLOCK) {
        const int j = k / span, t = k % span;
        staged[k] = j < left && t < some ? p.small[(j0 + j) * m + t0 + t] : cx{0, 0};
      }
      for (int k = at.lane; k < g * span; k += LANES) {
        const int s = k / span, t = k % span;
        seen[k * WIDE + at.tx] =
            within && t < some ? image[int64_t(s * m + t0 + t) * nx] : cx{0, 0};
      }
      __syncthreads();
      if (!live)
        continue;
      for (int t = 0; t < some; ++t) {
        cx one{0, 0};
        if (!ONE)
          for (int r = 0; r < residues; ++r)
            folded[r * BLOCK] = cx{0, 0};
        for (int s = 0; s < g; ++s) {
          const cx v = map[int64_t(s * m + t0 + t) * nx] * seen[(s * span + t) * WIDE + at.tx];
          if (ONE)
            add_times(one, p.fold[s], v);
          else
            for (int r = 0; r < residues; ++r)
              add_times(folded[r * BLOCK], p.fold[r * g + s], v);
        }
#pragma unroll
        for (int j = 0; j < ROWS; ++j)
          if (j < left)
            add_times(acc[j], staged[j * span + t], ONE ? one : folded[residue[j] * BLOCK]);
      }
    }
    if (live)
#pragma unroll
      for (int j = 0; j < ROWS; ++j)
        if (j < left)
          rows[((c * b.held + b.first - b.base + i) * p.rows + j0 + j) * nx + at.x] = acc[j];
  }
}
/// The adjoint, summed over the coils of the batch and added to `out`, whose
/// partitions lie as in the batch (`packed`) or as in the image.  A block does
/// `lanes` x `E` places of the folded line, for which it stages the rows once.
template <int E>
__global__ void k_spread(Read p, Batch b, const cx *rows, cx *out, bool packed, int lanes) {
  // row[ROWS][WIDE], then for each of E and each thread turned[residues], sum[g]
  extern __shared__ cx staged[];
  const Place at(p.nx, WIDE, lanes);
  const int m = int(p.ny / p.g), g = int(p.g), nx = int(p.nx), residues = int(p.residues);
  const int all = WIDE * lanes * E, tid = threadIdx.x;
  const uint32_t many = uint32_t(b.many), i = at.unit % many;
  const int t0 = int(at.unit / many) * lanes * E + at.lane;
  const bool live = at.x < nx;
  const int64_t z = p.member[b.first + i];
  cx *turned = staged + ROWS * WIDE + tid, *sum = turned + residues * all;
  const auto each = [&](int e) { return e * WIDE * lanes; };
  const auto place = [&](int e) { return t0 + e * lanes; };
  for (int k = tid; k < g * all; k += WIDE * lanes)
    staged[ROWS * WIDE + residues * all + k] = cx{0, 0};
  for (int64_t c = 0; c < b.coils; ++c) {
    const cx *row = rows + (c * b.held + b.first - b.base + i) * p.rows * nx + at.x;
    for (int k = 0; k < residues * E; ++k)
      turned[k * WIDE * lanes] = cx{0, 0};
    for (int64_t j0 = 0; j0 < p.rows; j0 += ROWS) {
      const int left = int(p.rows - j0 < ROWS ? p.rows - j0 : ROWS);
      __syncthreads();
      for (int j = at.lane; j < left; j += lanes)
        staged[j * WIDE + at.tx] = live ? row[(j0 + j) * nx] : cx{0, 0};
      __syncthreads();
      // Rows of one residue are neighbours.
      for (int j = 0; j < left;) {
        const int r = p.residue[j0 + j];
        cx v[E];
#pragma unroll
        for (int e = 0; e < E; ++e)
          v[e] = cx{0, 0};
        for (; j < left && p.residue[j0 + j] == r; ++j)
#pragma unroll
          for (int e = 0; e < E; ++e)
            if (place(e) < m)
              add_conj_times(v[e], p.small[(j0 + j) * m + place(e)], staged[j * WIDE + at.tx]);
#pragma unroll
        for (int e = 0; e < E; ++e) {
          cx &to = turned[r * all + each(e)];
          to = to + v[e];
        }
      }
    }
    if (!live)
      continue;
    const cx *map = map_of(p, b, c, i, z) + at.x;
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (place(e) < m)
        for (int s = 0; s < g; ++s) {
          cx v{0, 0};
          for (int r = 0; r < residues; ++r)
            add_conj_times(v, p.fold[r * g + s], turned[r * all + each(e)]);
          add_conj_times(sum[s * all + each(e)], map[int64_t(s * m + place(e)) * nx], v);
        }
  }
  if (!live)
    return;
  cx *to = out + (packed ? int64_t(i) : z) * p.ny * nx + at.x;
#pragma unroll
  for (int e = 0; e < E; ++e)
    if (place(e) < m)
      for (int s = 0; s < g; ++s) {
        cx &o = to[int64_t(s * m + place(e)) * nx];
        o = o + sum[s * all + each(e)];
      }
}
/// As many places of the folded line to a block as shared memory lets it have.
void spread(const Read &p, const Batch &b, const cx *rows, cx *out, bool packed) {
  const cudaStream_t stream = nullptr;
  int lanes = 2 * LANES, each = EACH;
  const auto room = [&] {
    return sizeof(cx) * size_t(ROWS * WIDE + (p.residues + p.g) * WIDE * lanes * each);
  };
  if (room() > SHARED)
    each = 1;
  if (room() > SHARED)
    lanes = LANES;
  const unsigned all = blocks(p.nx, b.many * ((p.ny / p.g + lanes * each - 1) / (lanes * each)), 1);
  if (each == 1) {
    k_spread<1><<<all, WIDE * lanes, room(), stream>>>(p, b, rows, out, packed, lanes);
  } else {
    k_spread<EACH><<<all, WIDE * lanes, room(), stream>>>(p, b, rows, out, packed, lanes);
  }
}
/// The rows of a batch from the image.
void read(const Read &p, const Batch &b, cx *rows) {
  const cudaStream_t stream = nullptr;
  const unsigned all = blocks(p.nx, b.many * ((b.coils + LANES - 1) / LANES), 1);
  int span = SPAN;
  const auto room = [&] {
    return sizeof(cx) * size_t((ROWS + p.g * WIDE) * span + p.residues * BLOCK);
  };
  while (span > 1 && room() > SHARED)
    span /= 2;
  if (p.residues == 1) {
    k_read<true><<<all, BLOCK, room(), stream>>>(p, b, rows, span);
  } else {
    k_read<false><<<all, BLOCK, room(), stream>>>(p, b, rows, span);
  }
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
  __device__ Along(const Shear &r, const int (&where)[3]) {
    const int axis = int(r.pass.axis), o = axis == 0 ? 1 : 0, u = axis == 2 ? 1 : 2;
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
    const Along of(r, where);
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

/// A whole pass on a tile of `wide` lines of each volume, side by side: read,
/// transformed, turned, transformed back, written.  The first pass reads the
/// images, where the volume starts from them, and the last adds to them.
__global__ void k_shear(Move m, Shear r, mrlang_lines::Length l, int wide, bool first, bool last) {
  extern __shared__ cx staged[]; // tile[n][volumes x wide], then the transform's table
  using mrlang_lines::cplx;
  const int tid = threadIdx.x, threads = blockDim.x, axis = int(r.pass.axis);
  const int n = int(l.P), nx = r.size[0], ny = r.size[1], nz = r.size[2];
  const int volumes = r.b ? 2 : 1, Q = volumes * wide;
  cx *const table = staged + n * Q;
  // Line c of the block starts at `start` + c `next`, and goes on by `step`.
  const uint32_t block = blockIdx.x, tiles = (uint32_t(nx) + wide - 1) / wide;
  const uint32_t across = axis ? block % tiles * wide : 0, other = axis ? block / tiles : 0;
  const int64_t step = axis == 0 ? 1 : axis == 1 ? nx : int64_t(ny) * nx;
  const int64_t next = axis ? 1 : nx;
  const int64_t start = axis == 0   ? int64_t(block) * wide * nx
                        : axis == 1 ? int64_t(other) * ny * nx + across
                                    : int64_t(other) * nx + across;
  const auto live = [&](int c) {
    return axis ? int(across) + c < nx : int64_t(block) * wide + c < int64_t(ny) * nz;
  };
  // Threads that are neighbours are so in memory too: along the lines of x, and
  // across the others.
  const auto every = [&](const auto &what) {
    if (axis == 0) {
      for (int c = 0; c < wide; ++c)
        for (int j = tid; j < n; j += threads)
          what(j, c);
    } else {
      for (int k = tid; k < n * wide; k += threads)
        what(k / wide, k % wide);
    }
  };
  cx *const from[2] = {r.a, r.b};
  every([&](int j, int c) {
    const int64_t e = start + c * next + j * step;
    for (int v = 0; v < volumes; ++v)
      staged[j * Q + v * wide + c] = !live(c)             ? cx{0, 0}
                                     : first && m.load[v] ? taken(m, v, e)
                                                          : from[v][e];
  });
  for (int k = tid; k < n; k += threads)
    unit(-2.f * float(2 * k < n ? k : k - n) / float(n), &table[k].y, &table[k].x);
  __syncthreads();
  cplx *const tile = reinterpret_cast<cplx *>(staged), *const tw = tile + n * Q;
#ifdef MRLANG_CARD_ON_HOST // where the transform is written for one thread
  if (!tid)
    mrlang_lines::forward(tile, Q, Q, l, tw, n, 0, 1);
  __syncthreads();
#else
  mrlang_lines::forward(tile, Q, Q, l, tw, n, tid, threads);
#endif
  double by = 0, lo = 0, hi = 0; // touched for the gradient alone: a card's doubles are slow
  for (int k = tid; k < n * wide; k += threads) {
    const int c = k % wide, at = k / wide;
    if (!live(c))
      continue;
    const uint32_t row = axis ? 0 : block * wide + c;
    const int where[3] = {int(across) + c, int(axis == 0 ? row % uint32_t(ny) : other),
                          int(axis == 0 ? row / uint32_t(ny) : other)};
    const Along of(r, where);
    cx *const x = staged + at * Q + c;
    const double g = ramp(r, of, int(mrlang_lines::order(l, at)), n, *x, r.b ? x + wide : nullptr);
    if (r.what == GRADIENT)
      lo += of.lo * g, hi += of.hi * g, by += g;
  }
  __syncthreads();
#ifdef MRLANG_CARD_ON_HOST
  if (!tid)
    mrlang_lines::inverse(tile, Q, Q, l, tw, n, 0, 1);
  __syncthreads();
#else
  mrlang_lines::inverse(tile, Q, Q, l, tw, n, tid, threads);
#endif
  every([&](int j, int c) {
    if (!live(c))
      return;
    const int64_t e = start + c * next + j * step;
    for (int v = 0; v < volumes; ++v) {
      const cx x = staged[j * Q + v * wide + c];
      if (last && m.add[v])
        given(m, v, e, x);
      else
        from[v][e] = x;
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
int tile_of(int64_t n, int volumes, mrlang_lines::Length *l) {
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
    mrlang_lines::Length l;
    if (const int wide = tile_of(along, volumes, &l)) {
      const size_t room = std::max(sizeof(cx) * size_t(along * (volumes * wide + 1)),
                                   sizeof(double) * size_t(3 * PASS));
      const int64_t lines = voxels / along;
      const unsigned count = axis ? unsigned((m.nx + wide - 1) / wide * (lines / m.nx))
                                  : unsigned((lines + wide - 1) / wide);
      given = n == m.count - 1;
      k_shear<<<count, PASS, room, stream>>>(m, r, l, wide, !taken, given);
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

/// The width of a tile of which `many` partitions fit into shared memory; 0 if
/// none does.
int width(int64_t many) {
  int wide = WIDE;
  while (wide && many * wide * int64_t(sizeof(cx)) > 32 * 1024)
    wide /= 2;
  return wide;
}

/// The numbers that a coil's partition takes while its map is made.
int64_t map_room(const Read &p) { return p.kernels ? (p.ny + p.my) * p.nx : 0; }

/// The maps of a batch, at `room`; none to make where they are given.
const cx *make_maps(const Read &p, Batch b, cx *room) {
  if (!p.kernels)
    return nullptr;
  const cudaStream_t stream = nullptr;
  const int64_t all = b.coils * b.many;
  cx *const lines = room + all * p.ny * p.nx;
  k_onto_x<<<blocks(p.nx, all * p.my), BLOCK, 0, stream>>>(p, b, lines);
  k_onto_y<<<blocks(p.nx, all * ((p.ny + LANES * EACH - 1) / (LANES * EACH)), 1), BLOCK,
             sizeof(cx) * size_t(p.my * WIDE), stream>>>(p, b, lines, room);
  return room;
}

int64_t normal(const Read &p) {
  const cudaStream_t stream = nullptr;
  int64_t most = 1;
  for (int64_t q = 0; q < p.groups; ++q)
    most = std::max<int64_t>(most, p.group[q + 1] - p.group[q]);
  const int64_t plane = p.ny * p.nx, line = p.rows * p.nx + map_room(p);
  // All coils of as many partitions as there is room for, or fewer coils.
  int64_t coils = p.coils, many = p.space / (plane + coils * line);
  many = std::min<int64_t>(many, 32 * 1024 / (WIDE * int64_t(sizeof(cx))));
  if (many < most) {
    many = most;
    coils = std::min((p.space / many - plane) / line, p.coils);
  }
  const int wide = width(many), lanes = wide ? BLOCK / wide : 0;
  if (coils < 1 || !wide)
    return 1;
  for (int64_t q = 0; q < p.groups;) {
    Batch b{0, 0, p.group[q], 0, p.group[q], 0, nullptr};
    for (; q < p.groups && p.group[q + 1] - b.first <= many; ++q)
      b.held = b.many = p.group[q + 1] - b.first;
    cx *const sum = p.room, *const rows = sum + b.many * plane;
    cudaMemsetAsync(sum, 0, sizeof(cx) * size_t(b.many * plane), stream);
    for (b.coil = 0; b.coil < p.coils; b.coil += coils) {
      b.coils = std::min(coils, p.coils - b.coil);
      b.maps = make_maps(p, b, rows + b.coils * b.many * p.rows * p.nx);
      read(p, b, rows);
      const size_t column = sizeof(cx) * size_t(b.many * wide);
      k_couple<<<blocks(p.nx, b.coils * p.rows, 1, wide), BLOCK, column, stream>>>(p, b, rows, wide,
                                                                                   lanes);
      spread(p, b, rows, sum, true);
    }
    k_back<<<blocks(p.nx, b.many * p.ny), BLOCK, 0, stream>>>(p, b, sum);
  }
  return 0;
}

int64_t there_or_back(const Read &p) {
  const cudaStream_t stream = nullptr;
  // The rows of all partitions, and the maps of as many as leave room for a coil.
  const int64_t held = p.nz * p.rows * p.nx;
  int64_t some = p.kernels ? (p.nz + 3) / 4 : p.nz, coils;
  while ((coils = std::min(p.space / (held + some * map_room(p)), p.coils)) < 1 && some > 1)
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
        a.maps = make_maps(p, a, p.room + b.coils * held);
        call(a);
      }
    };
    if (p.way == READ) {
      each([&](Batch a) { read(p, a, p.room); });
      k_lines<<<blocks(p.nx, b.coils * p.count), BLOCK, 0, stream>>>(p, b, p.room);
    } else {
      k_rows<<<blocks(p.nx, b.coils * p.rows, 1, wide), BLOCK, column, stream>>>(p, b, p.room, wide,
                                                                                 lanes);
      each([&](Batch a) { spread(p, a, p.room, p.image, false); });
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
