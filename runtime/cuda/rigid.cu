// Rigid motion on the card: see ../rigid.h.
//
// The kernels after bartorch's src/csrc/ops/rows.cu: read_rows, spread_rows,
// fold_rows and shear_ramp.  What is new is said in ../rigid.h, and:
// - the transforms are the runtime's (fft.c), whose plans share one work area;
// - what is held between two kernels, a few coils' rows, goes to `room`, and
//   its size says how many coils and partitions are done at a time;
// - the normal works on coupled partitions in place: no second volume.
//
// All of it runs on the default stream, as the runtime's transforms do.

#include <cuda_runtime.h>

#include "../rigid.h"

#include <algorithm>
#include <cstdint>

using namespace mrlang_rigid;

namespace {

#ifndef MRLANG_CARD_ON_HOST
constexpr int WIDE = 32; // values of x a warp has, side by side in memory
constexpr int LANES = 4; // warps a block has
constexpr int ROWS = 32; // rows that one pass over the coil maps makes
constexpr int SPAN = 32; // positions of a folded line staged at a time
#else
constexpr int WIDE = 4, LANES = 2, ROWS = 4, SPAN = 4; // a test's lanes are threads
#endif
constexpr int BLOCK = WIDE * LANES;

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
  *im = std::sin(float(M_PI) * half_turns), *re = std::cos(float(M_PI) * half_turns);
#else
  sincospif(half_turns, im, re);
#endif
}

/// Where a thread is: a block has a tile of x, and a unit of work for each of
/// its `lanes`, or one for all.
struct Place {
  int tx, lane, x;
  int64_t unit;
  __device__ Place(int64_t nx, int wide, int lanes) {
    const int64_t tiles = (nx + wide - 1) / wide, block = blockIdx.x;
    tx = threadIdx.x % wide, lane = threadIdx.x / wide;
    x = int(block % tiles) * wide + tx;
    unit = block / tiles * lanes + (lanes > 1 ? lane : 0);
  }
};
__host__ unsigned blocks(int64_t nx, int64_t units, int wide = WIDE, int lanes = LANES) {
  return unsigned((nx + wide - 1) / wide * ((units + lanes - 1) / lanes));
}

/// The coils and the partitions (a stretch of `member`) in `room` at a time,
/// as rows (coil, partition, row, x).
struct Batch {
  int64_t coil, coils, first, many;
};

/// A coil's partition of the image onto the rows.
__global__ void k_read(Read p, Batch b, cx *rows) {
  extern __shared__ cx staged[]; // small[ROWS][SPAN], then folded[residues][BLOCK]
  __shared__ int residue[ROWS];
  const Place at(p.nx, WIDE, LANES);
  const int tid = threadIdx.x, m = int(p.ny / p.g);
  const int64_t c = at.unit / b.many, i = at.unit % b.many;
  const bool live = c < b.coils && at.x < p.nx;
  const int64_t z = live ? p.member[b.first + i] : 0;
  const cx *map = p.maps + ((b.coil + c) * p.nz + z) * p.ny * p.nx + at.x;
  const cx *image = p.image + z * p.ny * p.nx + at.x;
  cx *folded = staged + ROWS * SPAN + tid;

  for (int64_t j0 = 0; j0 < p.rows; j0 += ROWS) {
    const int many = int(p.rows - j0 < ROWS ? p.rows - j0 : ROWS);
    cx acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j)
      acc[j] = cx{0, 0};
    for (int t0 = 0; t0 < m; t0 += SPAN) {
      const int span = m - t0 < SPAN ? m - t0 : SPAN;
      __syncthreads();
      for (int k = tid; k < ROWS * SPAN; k += BLOCK) {
        const int j = k / SPAN, t = k % SPAN;
        staged[k] = j < many && t < span ? p.small[(j0 + j) * m + t0 + t] : cx{0, 0};
      }
      for (int j = tid; j < many; j += BLOCK)
        residue[j] = p.residue[j0 + j];
      __syncthreads();
      if (!live)
        continue;
      for (int t = 0; t < span; ++t) {
        for (int r = 0; r < p.residues; ++r)
          folded[r * BLOCK] = cx{0, 0};
        for (int s = 0; s < p.g; ++s) {
          const int64_t y = (int64_t(s) * m + t0 + t) * p.nx;
          const cx v = map[y] * image[y];
          for (int r = 0; r < p.residues; ++r)
            add_times(folded[r * BLOCK], p.fold[r * p.g + s], v);
        }
#pragma unroll
        for (int j = 0; j < ROWS; ++j)
          if (j < many)
            add_times(acc[j], staged[j * SPAN + t], folded[residue[j] * BLOCK]);
      }
    }
    if (live)
#pragma unroll
      for (int j = 0; j < ROWS; ++j)
        if (j < many)
          rows[((c * b.many + i) * p.rows + j0 + j) * p.nx + at.x] = acc[j];
  }
}

/// The adjoint, summed over the coils of the batch and added to `out`, whose
/// partitions lie as in the batch (`packed`) or as in the image.
__global__ void k_spread(Read p, Batch b, const cx *rows, cx *out, bool packed) {
  extern __shared__ cx staged[]; // turned[residues][BLOCK], then sum[g][BLOCK]
  const Place at(p.nx, WIDE, LANES);
  const int64_t m = p.ny / p.g, i = at.unit % b.many, t = at.unit / b.many;
  if (t >= m || at.x >= p.nx)
    return;
  const int64_t z = p.member[b.first + i];
  cx *turned = staged + threadIdx.x, *sum = turned + p.residues * BLOCK;
  for (int s = 0; s < p.g; ++s)
    sum[s * BLOCK] = cx{0, 0};
  for (int64_t c = 0; c < b.coils; ++c) {
    const cx *row = rows + (c * b.many + i) * p.rows * p.nx + at.x;
    for (int r = 0; r < p.residues; ++r)
      turned[r * BLOCK] = cx{0, 0};
    // Rows of one residue are neighbours.
    for (int64_t j = 0; j < p.rows;) {
      const int r = p.residue[j];
      cx v{0, 0};
      for (; j < p.rows && p.residue[j] == r; ++j)
        add_conj_times(v, p.small[j * m + t], row[j * p.nx]);
      turned[r * BLOCK] = turned[r * BLOCK] + v;
    }
    const cx *map = p.maps + ((b.coil + c) * p.nz + z) * p.ny * p.nx + at.x;
    for (int s = 0; s < p.g; ++s) {
      cx v{0, 0};
      for (int r = 0; r < p.residues; ++r)
        add_conj_times(v, p.fold[r * p.g + s], turned[r * BLOCK]);
      add_conj_times(sum[s * BLOCK], map[(s * m + t) * p.nx], v);
    }
  }
  cx *to = out + (packed ? i : z) * p.ny * p.nx + at.x;
  for (int s = 0; s < p.g; ++s) {
    cx &o = to[(s * m + t) * p.nx];
    o = o + sum[s * BLOCK];
  }
}

/// What the normal does along z, on whole groups of partitions in place.
__global__ void k_couple(Read p, Batch b, cx *rows, int wide, int lanes) {
  extern __shared__ cx staged[]; // (partitions of the batch, wide)
  const Place at(p.nx, wide, 1);
  const int64_t c = at.unit / p.rows, j = at.unit % p.rows;
  const bool live = c < b.coils && at.x < p.nx;
  cx *of = rows + (c * b.many * p.rows + j) * p.nx + at.x;
  const int64_t step = p.rows * p.nx;
  // One unit for the whole block: its lanes share the partitions.
  const int lane = threadIdx.x / wide;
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
      add_times(v, p.along.value[k],
                staged[(p.place[p.along.column[k]] - b.first) * wide + at.tx]);
    of[i * step] = v;
  }
}

/// The lines from the rows of all partitions.
__global__ void k_lines(Read p, Batch b, const cx *rows) {
  const Place at(p.nx, WIDE, LANES);
  const int64_t c = at.unit / p.count, l = at.unit % p.count;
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
  const Place at(p.nx, wide, 1);
  const int64_t c = at.unit / p.rows, j = at.unit % p.rows;
  if (c >= b.coils || at.x >= p.nx)
    return;
  const int lane = threadIdx.x / wide;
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
  const Place at(p.nx, WIDE, LANES);
  const int64_t i = at.unit / p.ny, y = at.unit % p.ny;
  if (i < b.many && at.x < p.nx)
    p.image[(int64_t(p.member[b.first + i]) * p.ny + y) * p.nx + at.x] =
        from[at.unit * p.nx + at.x];
}

// ------------------------------------------------------------------ the passes

struct Ramp {
  cx *a, *b;
  Pass pass, rate;
  double *sums; // of the pass: lo, hi, moved
  int64_t what;
  int size[3]; // x, y, z
};

__global__ void k_ramp(Ramp r) {
  __shared__ double part[3 * BLOCK];
  const Place at(r.size[0], WIDE, LANES);
  const int lines = r.size[1] * r.size[2], tid = threadIdx.x;
  double by = 0, lo = 0, hi = 0;
  if (at.x < r.size[0] && at.unit < lines) {
    const int where[3] = {at.x, int(at.unit) % r.size[1], int(at.unit) / r.size[1]};
    const int axis = int(r.pass.axis), n = r.size[axis], k = where[axis];
    const int o = axis == 0 ? 1 : 0, u = axis == 2 ? 1 : 2;
    lo = where[o] - r.size[o] / 2, hi = where[u] - r.size[u] / 2;
    const float f = float(k < (n + 1) / 2 ? k : k - n) / float(n);
    const float d = float(r.pass.moved + r.pass.lo * lo + r.pass.hi * hi);
    const int64_t e = at.unit * r.size[0] + at.x;
    const bool back = r.what == ADJOINT || r.what == GRADIENT;
    const float scale = 1.f / float(n);
    cx turn, x = r.a[e], y = r.b ? r.b[e] : cx{0, 0};
    unit((back ? 2.f : -2.f) * f * d, &turn.y, &turn.x);
    turn = scale * turn;
    if (r.what == TANGENT) {
      const float c = float(-2 * M_PI * (r.rate.moved + r.rate.lo * lo + r.rate.hi * hi)) * f;
      y = y + cx{-c * x.y, c * x.x};
    } else if (r.what == GRADIENT) {
      by = 2 * M_PI * double(f) * double(y.x * x.y - y.y * x.x) / n;
    }
    r.a[e] = turn * x;
    if (r.b)
      r.b[e] = turn * y;
  }
  if (r.what != GRADIENT)
    return;
  part[tid] = lo * by, part[BLOCK + tid] = hi * by, part[2 * BLOCK + tid] = by;
  __syncthreads();
  if (tid < 3) {
    double sum = 0;
    for (int i = 0; i < BLOCK; ++i)
      sum += part[tid * BLOCK + i];
    atomicAdd(r.sums + tid, sum);
  }
}

/// A volume from the images, and back into them.
__global__ void k_take(Move m, int v) {
  const Place at(m.nx, WIDE, LANES);
  const int64_t size = m.nz * m.ny * m.nx, e = at.unit * m.nx + at.x;
  if (at.x >= m.nx || at.unit >= m.nz * m.ny)
    return;
  cx sum = m.load[v][e];
  if (m.basis) {
    sum = m.basis[0] * sum;
    for (int64_t k = 1; k < m.K; ++k)
      add_times(sum, m.basis[k], m.load[v][k * size + e]);
  }
  m.work[v][e] = m.phase ? m.phase[e] * sum : sum;
}
__global__ void k_give(Move m, int v) {
  const Place at(m.nx, WIDE, LANES);
  const int64_t size = m.nz * m.ny * m.nx, e = at.unit * m.nx + at.x;
  if (at.x >= m.nx || at.unit >= m.nz * m.ny)
    return;
  cx x = m.work[v][e];
  if (m.phase)
    x = conj(m.phase[e]) * x;
  for (int64_t k = 0; k < m.K; ++k) {
    cx &o = m.add[v][k * size + e];
    o = o + (m.basis ? conj(m.basis[k]) * x : x);
  }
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

void move(const Move &m) {
  const int volumes = m.what >= TANGENT ? 2 : 1;
  const unsigned all = blocks(m.nx, m.nz * m.ny);
  const cudaStream_t stream = nullptr;
  double *sums = reinterpret_cast<double *>(m.room);
  if (m.what == GRADIENT)
    cudaMemsetAsync(sums, 0, sizeof(double) * size_t(3 * m.count), stream);
  for (int v = 0; v < volumes; ++v)
    if (m.load[v]) {
      k_take<<<all, BLOCK, 0, stream>>>(m, v);
    }
  for (int64_t n = 0; n < m.count; ++n) {
    const int64_t i = m.what == ADJOINT || m.what == GRADIENT ? m.count - 1 - n : n;
    Ramp r{};
    r.a = m.work[0], r.b = volumes == 2 ? m.work[1] : nullptr;
    r.pass = m.passes[i], r.what = m.what, r.sums = sums + 3 * i;
    if (m.rates)
      r.rate = m.rates[i];
    r.size[0] = int(m.nx), r.size[1] = int(m.ny), r.size[2] = int(m.nz);
    for (int v = 0; v < volumes; ++v)
      transform(m, m.work[v], r.pass.axis, false);
    k_ramp<<<all, BLOCK, 0, stream>>>(r);
    for (int v = 0; v < volumes; ++v)
      transform(m, m.work[v], r.pass.axis, true);
  }
  for (int v = 0; v < volumes; ++v)
    if (m.add[v]) {
      k_give<<<all, BLOCK, 0, stream>>>(m, v);
    }
  if (m.what == GRADIENT && m.count) {
    cudaMemcpyAsync(m.gradient, sums, sizeof(double) * size_t(3 * m.count),
                    cudaMemcpyDeviceToHost, stream);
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

int64_t normal(const Read &p) {
  const cudaStream_t stream = nullptr;
  const size_t read = sizeof(cx) * size_t(ROWS * SPAN + p.residues * BLOCK);
  const size_t spread = sizeof(cx) * size_t((p.residues + p.g) * BLOCK);
  int64_t most = 1;
  for (int64_t q = 0; q < p.groups; ++q)
    most = std::max<int64_t>(most, p.group[q + 1] - p.group[q]);
  const int64_t plane = p.ny * p.nx, line = p.rows * p.nx;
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
    Batch b{0, 0, p.group[q], 0};
    for (; q < p.groups && p.group[q + 1] - b.first <= many; ++q)
      b.many = p.group[q + 1] - b.first;
    cx *const sum = p.room, *const rows = sum + b.many * plane;
    cudaMemsetAsync(sum, 0, sizeof(cx) * size_t(b.many * plane), stream);
    for (b.coil = 0; b.coil < p.coils; b.coil += coils) {
      b.coils = std::min(coils, p.coils - b.coil);
      k_read<<<blocks(p.nx, b.coils * b.many), BLOCK, read, stream>>>(p, b, rows);
      const size_t column = sizeof(cx) * size_t(b.many * wide);
      k_couple<<<blocks(p.nx, b.coils * p.rows, wide, 1), BLOCK, column, stream>>>(p, b, rows, wide, lanes);
      k_spread<<<blocks(p.nx, b.many * (p.ny / p.g)), BLOCK, spread, stream>>>(p, b, rows, sum, true);
    }
    k_back<<<blocks(p.nx, b.many * p.ny), BLOCK, 0, stream>>>(p, b, sum);
  }
  return 0;
}

int64_t there_or_back(const Read &p) {
  const cudaStream_t stream = nullptr;
  const size_t read = sizeof(cx) * size_t(ROWS * SPAN + p.residues * BLOCK);
  const size_t spread = sizeof(cx) * size_t((p.residues + p.g) * BLOCK);
  const int64_t coils = p.space / (p.nz * p.rows * p.nx);
  const int wide = width(p.nz), lanes = wide ? BLOCK / wide : 0;
  if (coils < 1 || !wide)
    return 1;
  const size_t column = sizeof(cx) * size_t(p.nz * wide);
  if (p.way == SPREAD)
    cudaMemsetAsync(p.image, 0, sizeof(cx) * size_t(p.nz * p.ny * p.nx), stream);
  Batch b{0, 0, 0, p.nz};
  for (; b.coil < p.coils; b.coil += coils) {
    b.coils = std::min(coils, p.coils - b.coil);
    if (p.way == READ) {
      k_read<<<blocks(p.nx, b.coils * p.nz), BLOCK, read, stream>>>(p, b, p.room);
      k_lines<<<blocks(p.nx, b.coils * p.count), BLOCK, 0, stream>>>(p, b, p.room);
    } else {
      k_rows<<<blocks(p.nx, b.coils * p.rows, wide, 1), BLOCK, column, stream>>>(p, b, p.room, wide, lanes);
      k_spread<<<blocks(p.nx, p.nz * (p.ny / p.g)), BLOCK, spread, stream>>>(p, b, p.room, p.image, false);
    }
  }
  return 0;
}

} // namespace

/// The passes of a `Move`, or the lines of a `Read`: one of the two is given.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_rigid(const Move *m,
                                                                            const Read *p) {
  if (m)
    move(*m);
  else if (const int64_t error = p->way == NORMAL ? normal(*p) : there_or_back(*p))
    return error;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}
