// ../similar.h on NVIDIA cards.
//
// The places of all patches are found first, by a thread block for some neighbouring
// references together: its threads are the voxels that their patches cover.  Then one plane
// of references after the other, a thread block for each: the array of its patches is read a
// few voxels at a time, once for each matrix and once for the result, so that shared memory
// holds the matrices and those voxels only.

#include <cuda_runtime.h>

#include "../similar.h"
#include "matrices.h"

#include <algorithm>

using mrlang_similar::Similar;

namespace {

#ifdef MRLANG_CARD_ON_HOST // each thread is one of the processor's
constexpr int THREADS = 32, WIDEST = 32;
#else
constexpr int THREADS = 128, WIDEST = 1024;
#endif
constexpr int SHARED = 48 << 10, ENOUGH = 24 << 10; // bytes
constexpr int TILE = 8; // references along an axis whose places are found together

enum Kind { STEP, ALONG, BACK };

/// The working memory of a pass: planes z % planes of the image, and of what a derivative
/// is along, as [y][x][joint].
struct Room {
  cx *x, *g;
  float *counts; // of those planes, or of the image
  uint16_t *places;
  int64_t planes;
  bool whole; // `counts` is the image's
  MRLANG_HD int64_t counted(const Similar &p, int64_t z, int64_t y, int64_t x) const {
    return ((whole ? z : z % planes) * p.n[1] + y) * p.n[2] + x;
  }
  MRLANG_HD int64_t held(const Similar &p, int64_t z, int64_t y, int64_t x) const {
    return ((z % planes * p.n[1] + y) * p.n[2] + x) * p.joint;
  }
};

MRLANG_HD int64_t image_at(const Similar &p, int64_t z, int64_t y, int64_t x) {
  return z * p.stride[0] + y * p.stride[1] + x * p.stride[2];
}

} // namespace

// --- where the patches are ----------------------------------------------------------------

/// Some references of a plane, `tile` of them along y and x, whose patches cover `high` by
/// `wide` voxels.
struct Tiles {
  int tile[2], high, wide;
  int64_t many[2];
  size_t bytes;
};

__global__ void k_look(Similar p, Tiles t, uint16_t *places) {
  const Threads team;
  const int K = p.K, size = t.tile[0] * t.tile[1], channels = p.like ? p.channels : p.joint;
  const int64_t rows = p.references(1), columns = p.references(2);
  float *const nearest = reinterpret_cast<float *>(scratch), *const apart = nearest + size * K;
  float *const sums = apart + t.high * t.wide;
  uint16_t *const found = reinterpret_cast<uint16_t *>(sums + t.high * t.tile[1]);
  const int64_t all = p.references(0) * t.many[0] * t.many[1];
  for (int64_t b = blockIdx.x; b < all; b += gridDim.x) {
    const int64_t plane = b / (t.many[0] * t.many[1]), z = p.reference(0, plane);
    const int64_t first[2] = {b / t.many[1] % t.many[0] * t.tile[0], b % t.many[1] * t.tile[1]};
    const int64_t top = p.reference(1, first[0]), left = p.reference(2, first[1]);
    const int here[2] = {int(rows - first[0] < t.tile[0] ? rows - first[0] : t.tile[0]),
                         int(columns - first[1] < t.tile[1] ? columns - first[1] : t.tile[1])};
    const int high = int(p.reference(1, first[0] + here[0] - 1) - top) + p.side[1];
    const int wide = int(p.reference(2, first[1] + here[1] - 1) - left) + p.side[2];
    team.each(size * K, [&](int e) {
      nearest[e] = 1.f / 0.f;
      found[e] = uint16_t(p.displacements() / 2); // where nothing can be compared
    });
    team.sync();
    for (int o = 0; o < p.displacements(); ++o) {
      const int number = p.order[o];
      int by[3];
      p.displacement(number, by);
      if (z + by[0] < 0 || z + by[0] + p.side[0] > p.n[0])
        continue;
      team.each(high * wide, [&](int e) {
        const int64_t y = top + e / wide, x = left + e % wide;
        float sum = 0.f;
        if (y + by[1] >= 0 && y + by[1] < p.n[1] && x + by[2] >= 0 && x + by[2] < p.n[2])
          for (int s = 0; s < p.side[0]; ++s)
            for (int c = 0; c < channels; ++c) {
              if (p.like) {
                const float *const from = p.like + c * p.n[0] * p.n[1] * p.n[2];
                const float d =
                    from[((z + s) * p.n[1] + y) * p.n[2] + x] -
                    from[((z + s + by[0]) * p.n[1] + y + by[1]) * p.n[2] + x + by[2]];
                sum += d * d;
              } else {
                const cx *const from = p.data + p.joints[c];
                const cx d = from[image_at(p, z + s, y, x)] -
                             from[image_at(p, z + s + by[0], y + by[1], x + by[2])];
                sum += d.x * d.x + d.y * d.y;
              }
            }
        apart[e] = sum;
      });
      team.sync();
      team.each(high * here[1], [&](int e) {
        const float *const d =
            apart + e / here[1] * wide + (p.reference(2, first[1] + e % here[1]) - left);
        float sum = 0.f;
        for (int i = 0; i < p.side[2]; ++i)
          sum += d[i];
        sums[e] = sum;
      });
      team.sync();
      team.each(here[0], here[1], [&](int r, int q) {
        const int64_t y = p.reference(1, first[0] + r), x = p.reference(2, first[1] + q);
        if (y + by[1] < 0 || y + by[1] + p.side[1] > p.n[1] || x + by[2] < 0 ||
            x + by[2] + p.side[2] > p.n[2])
          return;
        float sum = 0.f;
        for (int i = 0; i < p.side[1]; ++i)
          sum += sums[(y - top + i) * here[1] + q];
        float *const mine = nearest + (r * t.tile[1] + q) * K;
        uint16_t *const its = found + (r * t.tile[1] + q) * K;
        if (!(sum < mine[K - 1]))
          return;
        int k = K - 1;
        for (; k > 0 && sum < mine[k - 1]; --k)
          mine[k] = mine[k - 1], its[k] = its[k - 1];
        mine[k] = sum, its[k] = uint16_t(number);
      });
    }
    team.sync();
    team.each(here[0] * here[1], K, [&](int e, int k) {
      const int r = e / here[1], q = e % here[1];
      places[((plane * rows + first[0] + r) * columns + first[1] + q) * K + k] =
          found[(r * t.tile[1] + q) * K + k];
    });
    team.sync();
  }
}

// --- the planes ---------------------------------------------------------------------------

/// Planes [from, to) are held from now on, and their places in the image take the sums.
__global__ void k_enter(Similar p, Room room, int64_t from, int64_t to) {
  const int64_t plane = p.n[1] * p.n[2], all = (to - from) * plane;
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < all;
       e += gridDim.x * int64_t(blockDim.x)) {
    const int64_t z = from + e / plane, y = e / p.n[2] % p.n[1], x = e % p.n[2];
    const int64_t at = image_at(p, z, y, x), held = room.held(p, z, y, x);
    float &many = room.counts[room.counted(p, z, y, x)];
    if (!p.back)
      many = 0.f;
    cx *const image = p.along ? p.along : p.data;
    for (int c = 0; c < p.joint; ++c) {
      room.x[held + c] = p.data[at + p.joints[c]];
      if (p.along) {
        const cx d = p.along[at + p.joints[c]];
        room.g[held + c] = p.back ? (1.f / many) * d : d;
      }
      image[at + p.joints[c]] = cx{0.f, 0.f};
    }
  }
}

/// No reference to come reaches planes [from, to).
__global__ void k_leave(Similar p, Room room, int64_t from, int64_t to) {
  const int64_t plane = p.n[1] * p.n[2], all = (to - from) * plane;
  cx *const image = p.along ? p.along : p.data;
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < all;
       e += gridDim.x * int64_t(blockDim.x)) {
    const int64_t z = from + e / plane, y = e / p.n[2] % p.n[1], x = e % p.n[2];
    const float part = 1.f / room.counts[room.counted(p, z, y, x)];
    for (int c = 0; c < p.joint; ++c) {
      cx &one = image[image_at(p, z, y, x) + p.joints[c]];
      one = part * one;
    }
  }
}

// --- the arrays ---------------------------------------------------------------------------

/// What a thread block holds in shared memory, in this order: the matrices being worked on,
/// those that are kept, partial sums, corners of patches, and voxels of the array.
struct Shared {
  int wide; // voxels of a patch at a time
  int each[2]; // entries of the first matrix that is kept, and of the others
  size_t kept, parts, corners, held, bytes;
  Shared(const Similar &p, int kind, int wide) : wide(wide) {
    const int n = (p.K + 1) & ~1, l = (p.joint + 1) & ~1, m = std::max(p.K, p.joint);
    kept = (scratch_bytes(m, kind == STEP ? 2 : 3) + 7) & ~size_t(7);
    each[0] = n * n, each[1] = kind == BACK ? l * l : n * n;
    parts = kept + (each[0] + (kind == STEP ? 0 : kind == ALONG ? 1 : 2) * each[1]) * sizeof(cx);
    corners = parts + THREADS * sizeof(cx);
    held = corners + ((3 * p.K + 1) & ~1) * sizeof(int);
    bytes = held + (kind == STEP ? 2 : 4) * size_t(p.K) * p.joint * wide * sizeof(cx);
  }
};

/// As many voxels at a time as leave room for other thread blocks; 0: not even one fits.
int voxels_held(const Similar &p, int kind) {
  int wide = 0;
  while (wide < p.voxels() &&
         Shared(p, kind, wide + 1).bytes <= size_t(wide ? ENOUGH : SHARED))
    ++wide;
  return wide;
}

/// Some voxels of the array as a matrix, a row for each patch or for each joint entry.
struct View {
  int K, L, wide;
  bool joint;
  __device__ __forceinline__ int rows() const { return joint ? L : K; }
  __device__ __forceinline__ int columns() const { return (joint ? K : L) * wide; }
  __device__ __forceinline__ int at(int row, int column) const {
    const int c = column / wide, v = column % wide;
    return (joint ? c * L + row : row * L + c) * wide + v;
  }
};

struct Group {
  const Similar &p;
  const Room &room;
  const Threads team;
  const View similar, joint;
  const int voxels, wide;
  char *const base;
  const Shared &s;
  int64_t z;
  __device__ __forceinline__ Group(const Similar &p, const Room &room, const Shared &s)
      : p(p), room(room), team(), similar{p.K, p.joint, s.wide, false},
        joint{p.K, p.joint, s.wide, true}, voxels(p.voxels()), wide(s.wide),
        base(reinterpret_cast<char *>(scratch)), s(s), z(0) {}

  __device__ __forceinline__ cx *held(int field) const {
    return reinterpret_cast<cx *>(base + s.held) + field * p.K * p.joint * wide;
  }
  __device__ __forceinline__ cx *kept(int which) const {
    return reinterpret_cast<cx *>(base + s.kept) +
           (which ? s.each[0] + (which - 1) * s.each[1] : 0);
  }
  __device__ __forceinline__ int *corner(int k) const {
    return reinterpret_cast<int *>(base + s.corners) + 3 * k;
  }

  __device__ __forceinline__ void take(int64_t plane, int64_t r) {
    const int64_t columns = p.references(2), rows = p.references(1);
    const uint16_t *const found = room.places + (plane * rows * columns + r) * p.K;
    team.each(p.K, [&](int k) {
      int by[3];
      p.displacement(found[k], by);
      int *const at = corner(k);
      at[0] = int(p.reference(0, plane)) + by[0];
      at[1] = int(p.reference(1, r / columns)) + by[1];
      at[2] = int(p.reference(2, r % columns)) + by[2];
    });
    team.sync();
  }

  /// Entry e of what is held, voxels from v on: calls f(e, k, joint entry, its z, y, x).
  template <class F> __device__ __forceinline__ void entries(int v, F f) const {
    team.each(p.K * p.joint * wide, [&](int e) {
      const int k = e / (p.joint * wide), l = e / wide % p.joint, u = v + e % wide;
      const int *const at = corner(k);
      const int i = u % p.side[2], j = u / p.side[2] % p.side[1], h = u / p.side[2] / p.side[1];
      f(e, u < voxels, l, at[0] + h, at[1] + j, at[2] + i);
    });
  }
  __device__ __forceinline__ void load(const cx *from, int v, cx *to) const {
    entries(v, [&](int e, bool there, int l, int z, int y, int x) {
      to[e] = there ? from[room.held(p, z, y, x) + l] : cx{0.f, 0.f};
    });
  }

  /// Row i, column c of S D, and with B of S D + B M.
  __device__ __forceinline__ cx entry(const View &u, int row, int column, const cx *S, const cx *D,
                                      const cx *B, const cx *M) const {
    const int k = u.rows(), n = (k + 1) & ~1;
    cx sum{0.f, 0.f};
    for (int j = 0; j < k; ++j) {
      sum = sum + S[row * n + j] * D[u.at(j, column)];
      if (B)
        sum = sum + B[row * n + j] * M[u.at(j, column)];
    }
    return sum;
  }
  __device__ __forceinline__ void times(const View &u, const cx *S, const cx *D, const cx *B,
                                        const cx *M, cx *to) const {
    team.each(u.rows(), u.columns(), [&](int i, int c) { to[u.at(i, c)] = entry(u, i, c, S, D, B, M); });
    team.sync();
  }
  /// The same, added to the image.
  __device__ __forceinline__ void give(const View &u, int v, const cx *S, const cx *D, const cx *B,
                                       const cx *M) const {
    cx *const image = p.along ? p.along : p.data;
    entries(v, [&](int e, bool there, int l, int z, int y, int x) {
      if (!there)
        return;
      const int k = e / (p.joint * wide), w = e % wide;
      const cx one = !S         ? D[e]
                     : u.joint ? entry(u, l, k * wide + w, S, D, B, M)
                               : entry(u, k, l * wide + w, S, D, B, M);
      cx *const to = image + image_at(p, z, y, x) + p.joints[l];
      atomicAdd(&to->x, one.x);
      atomicAdd(&to->y, one.y);
      if (l == 0 && !p.back)
        atomicAdd(&room.counts[room.counted(p, z, y, x)], 1.f);
    });
    team.sync();
  }

  /// G (+)= A C^H, and with `both` C A^H too.  Few rows leave threads over: then several
  /// share the columns of an entry.
  __device__ __forceinline__ void products(const View &u, const cx *A, const cx *C, cx *G,
                                           bool both, bool more) const {
    const int k = u.rows(), n = (k + 1) & ~1, pairs = k * (k + 1) / 2, columns = u.columns();
    int parts = THREADS / pairs;
    parts = parts < 1 ? 1 : parts > columns ? columns : parts;
    cx *const some = reinterpret_cast<cx *>(base + s.parts);
    const auto put = [&](int e, cx sum) {
      const int i = (int(sqrtf(8.f * e + 1.f)) - 1) / 2, j = e - i * (i + 1) / 2;
      if (more)
        sum = sum + G[i * n + j];
      G[i * n + j] = sum;
      G[j * n + i] = conj(sum);
    };
    team.each(pairs * parts, [&](int one) {
      const int e = one / parts, part = one % parts;
      const int i = (int(sqrtf(8.f * e + 1.f)) - 1) / 2, j = e - i * (i + 1) / 2;
      cx sum{0.f, 0.f};
      for (int c = part; c < columns; c += parts) {
        const int a = u.at(i, c), b = u.at(j, c);
        sum = sum + A[a] * conj(C[b]);
        if (both)
          sum = sum + C[a] * conj(A[b]);
      }
      if (parts > 1)
        some[one] = sum;
      else
        put(e, sum);
    });
    team.sync();
    if (parts == 1)
      return;
    team.each(pairs, [&](int e) {
      cx sum{0.f, 0.f};
      for (int q = 0; q < parts; ++q)
        sum = sum + some[e * parts + q];
      put(e, sum);
    });
    team.sync();
  }

  __device__ __forceinline__ void keep(const View &u, const cx *from, int which) const {
    const int n = (u.rows() + 1) & ~1;
    cx *const to = kept(which);
    team.each(n * n, [&](int e) { to[e] = from[e]; });
    team.sync();
  }
};

template <int KIND> __global__ void k_arrays(Similar p, Room room, Shared s, int64_t plane, double *slopes) {
  Group g(p, room, s);
  const Threads team;
  const int K = p.K, L = p.joint;
  const Work<float> wk = work((K + 1) & ~1), wl = work((L + 1) & ~1);
  const bool similar = K > 1 && p.t_similar > 0.f, joint = L > 1 && p.t_joint > 0.f;
  // Voxels of: the array, what the first step makes of it, and the same of the derivative.
  cx *const M = g.held(0), *const N = g.held(1), *const D = g.held(2), *const E = g.held(3);
  const cx *const none = nullptr;
  double slope[2] = {0., 0.};
  const auto pieces = [&](auto f) {
    for (int v = 0; v < g.voxels; v += g.wide)
      f(v);
  };
  const auto load = [&](int v) {
    g.load(room.x, v, M);
    if (KIND != STEP)
      g.load(room.g, v, D);
    team.sync();
  };
  // What the first step makes of the array, and where that lies.
  const auto first = [&]() -> const cx * {
    if (!similar)
      return M;
    g.times(g.similar, g.kept(0), M, none, none, N);
    return N;
  };
  const int64_t all = p.references(1) * p.references(2);
  for (int64_t r = blockIdx.x; r < all; r += gridDim.x) {
    g.take(plane, r);
    if (similar) {
      pieces([&](int v) {
        load(v);
        g.products(g.similar, M, M, wk.G, false, v > 0);
        if (KIND == ALONG)
          g.products(g.similar, D, M, third(wk), true, v > 0);
      });
      if (KIND == ALONG) {
        derivative(team, K, p.t_similar, wk, third(wk), [&](int, float part) { slope[0] += part; });
        g.keep(g.similar, third(wk), 1);
      } else
        shrinkage(team, K, p.t_similar, wk);
      g.keep(g.similar, wk.G, 0);
    }
    // The derivative after one of the steps: the first, or for the adjoint the second.
    const bool turned = KIND == ALONG ? similar : KIND == BACK && joint;
    const auto along = [&](const cx *x) -> const cx * {
      if (!turned)
        return D;
      if (KIND == ALONG)
        g.times(g.similar, g.kept(0), D, g.kept(1), M, E);
      else
        g.times(g.joint, g.kept(1), D, g.kept(2), x, E);
      return E;
    };
    if (joint) {
      pieces([&](int v) {
        load(v);
        const cx *const x = first();
        g.products(g.joint, x, x, wl.G, false, v > 0);
        if (KIND != STEP)
          g.products(g.joint, KIND == ALONG ? along(x) : D, x, third(wl), true, v > 0);
      });
      if (KIND == STEP)
        shrinkage(team, L, p.t_joint, wl);
      else
        derivative(team, L, p.t_joint, wl, third(wl), [&](int, float part) { slope[1] += part; });
      if (KIND == BACK) {
        g.keep(g.joint, wl.G, 1);
        g.keep(g.joint, third(wl), 2);
      }
    }
    if (KIND == BACK && similar) {
      pieces([&](int v) {
        load(v);
        const cx *const d = along(first());
        g.products(g.similar, M, M, wk.G, false, v > 0);
        g.products(g.similar, d, M, third(wk), true, v > 0);
      });
      derivative(team, K, p.t_similar, wk, third(wk), [&](int, float part) { slope[0] += part; });
    }
    pieces([&](int v) {
      load(v);
      const cx *const x = first();
      if (KIND == STEP)
        g.give(g.joint, v, joint ? wl.G : none, x, none, none);
      else if (KIND == ALONG)
        g.give(g.joint, v, joint ? wl.G : none, along(x), third(wl), x);
      else
        g.give(g.similar, v, similar ? wk.G : none, along(x), third(wk), M);
    });
  }
  if (KIND != STEP && slopes) {
    collect(slopes, slope[0]);
    collect(slopes + 1, slope[1]);
  }
}

namespace {

/// How the references of a plane are taken together: as many as cover no more voxels than a
/// thread block has threads.
Tiles tiles(const Similar &p) {
  Tiles t;
  int side = TILE;
  const auto cover = [&](int d) { return (side - 1) * p.step + p.side[d]; };
  while (side > 1 && cover(1) * cover(2) > 1024)
    --side;
  for (int d = 0; d < 2; ++d) {
    t.tile[d] = int(std::min<int64_t>(side, p.references(d + 1)));
    t.many[d] = (p.references(d + 1) + t.tile[d] - 1) / t.tile[d];
  }
  t.high = (t.tile[0] - 1) * p.step + p.side[1];
  t.wide = (t.tile[1] - 1) * p.step + p.side[2];
  t.bytes = size_t(t.tile[0] * t.tile[1]) * p.K * 6 + 4 * size_t(t.high) * (t.wide + t.tile[1]);
  return t;
}

int kind(const Similar &p) { return !p.along ? STEP : p.back ? BACK : ALONG; }

/// Bytes of the parts of a pass's working memory: planes of x, those of g, counts, places.
void parts(const Similar &p, int64_t *bytes) {
  const int64_t plane = p.n[1] * p.n[2], held = p.planes() * plane;
  bytes[0] = p.looks_only() ? 0 : held * p.joint * sizeof(cx);
  bytes[1] = p.along ? bytes[0] : 0;
  bytes[2] = p.counts || p.looks_only() ? 0 : held * sizeof(float);
  bytes[3] = p.places ? 0 : p.references(0) * p.references(1) * p.references(2) * p.K * 2;
}

void pass(const Similar &p, char *memory, double *slopes, cudaStream_t stream) {
  int64_t bytes[4];
  parts(p, bytes);
  Room room;
  room.x = reinterpret_cast<cx *>(memory);
  room.g = reinterpret_cast<cx *>(memory + bytes[0]);
  room.whole = p.counts;
  room.counts = p.counts ? p.counts : reinterpret_cast<float *>(memory + bytes[0] + bytes[1]);
  room.places =
      p.places ? p.places : reinterpret_cast<uint16_t *>(memory + bytes[0] + bytes[1] + bytes[2]);
  room.planes = p.planes();
  if (!p.known) {
    const Tiles t = tiles(p);
    const int threads = std::min(WIDEST, (t.high * t.wide + 31) / 32 * 32);
    k_look<<<blocks(p.references(0) * t.many[0] * t.many[1]), threads, t.bytes, stream>>>(
        p, t, room.places);
  }
  if (p.looks_only())
    return;
  const int64_t plane = p.n[1] * p.n[2];
  const auto over = [&](int64_t planes) { return blocks((planes * plane + THREADS - 1) / THREADS); };
  const auto leave = [&](int64_t from, int64_t to) {
    if (to > from && !p.back)
      k_leave<<<over(to - from), THREADS, 0, stream>>>(p, room, from, to);
  };
  const Shared s(p, kind(p), voxels_held(p, kind(p)));
  const unsigned many = blocks(p.references(1) * p.references(2));
  int64_t entered = 0, left = 0;
  for (int64_t i = 0; i < p.references(0); ++i) {
    const int64_t z = p.reference(0, i), low = std::max<int64_t>(left, z - p.reach[0]);
    const int64_t high = std::min(p.n[0], z + p.reach[0] + p.side[0]);
    leave(left, low);
    if (high > entered)
      k_enter<<<over(high - entered), THREADS, 0, stream>>>(p, room, entered, high);
    left = low, entered = high;
    if (kind(p) == STEP)
      k_arrays<STEP><<<many, THREADS, s.bytes, stream>>>(p, room, s, i, slopes);
    else if (kind(p) == ALONG)
      k_arrays<ALONG><<<many, THREADS, s.bytes, stream>>>(p, room, s, i, slopes);
    else
      k_arrays<BACK><<<many, THREADS, s.bytes, stream>>>(p, room, s, i, slopes);
  }
  leave(left, p.n[0]);
}

} // namespace

// Bytes of working memory on the card, or -1 where the matrices do not fit into what the
// threads of a block share.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_similar_room(const Similar *p) {
  int64_t bytes[4];
  parts(*p, bytes);
  const bool fits = voxels_held(*p, kind(*p)) && tiles(*p).bytes <= size_t(SHARED);
  return fits ? bytes[0] + bytes[1] + bytes[2] + bytes[3] : -1;
}

// The proximal step in the place of `data`, or its derivative in that of `along`.  To
// `slopes`, two numbers on the card, are added Re <along, the derivative for t_similar> and
// for t_joint, where `back`.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_similar(const Similar *p, double *slopes, void *room, void *queue) {
  if (refused(*p) || mrlang_cuda_similar_room(p) < 0)
    return 1;
  pass(*p, static_cast<char *>(room), slopes, static_cast<cudaStream_t>(queue));
  return cudaGetLastError() != cudaSuccess;
}
