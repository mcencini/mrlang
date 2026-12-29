// ../similar.h on NVIDIA cards.
//
// The places of all patches are found first, by a thread block for some neighbouring
// references together: its threads are the voxels that their patches cover.  Then one plane
// of references after the other, a thread block for each: the array of its patches is read a
// few voxels at a time, once for each matrix and once for the result, so that shared memory
// holds the matrices and those voxels only.

#include <cuda_runtime.h>

#include "../similar.h"
#include "patches.h"

using mrlang_similar::Similar;

namespace {

#ifdef MRLANG_CARD_ON_HOST // each thread is one of the processor's
constexpr int THREADS = 32, WIDEST = 32, COVERED = 800;
#else
// Voxels that a block of `k_look` covers, a thread each.  A processor has four times 16,384
// registers, and with 80 a thread six warps fit each quarter: a card refuses larger blocks.
constexpr int THREADS = 128, WIDEST = 768, COVERED = WIDEST;
#endif
constexpr int SHARED = 48 << 10, ENOUGH = 24 << 10; // bytes
constexpr int TILE = 8; // references along an axis whose places are found together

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

/// The groups of patches.h: a reference's K patches.
struct Found {
  const Similar &p;
  const Room &room;
  int *const corners;
  static constexpr Others others = NEVER;
  static constexpr bool TABLED = false;
  /// Groups are small, and registers decide how many a processor has at a time: with 4 it is 72
  /// for 56 a thread, 96 for 72 on the way back, and patches of 3 took 15 to 25 % longer (A40).
  static constexpr int reads(int kind) { return kind == ALONG ? 1 : 2; }
  static constexpr int own(int K) { return 3 * K * int(sizeof(int)); }
  __device__ __forceinline__ Found(const Similar &p, const Room &room)
      : p(p), room(room), corners(reinterpret_cast<int *>(scratch)) {}

  __device__ __forceinline__ void take(int64_t plane, int64_t r) const {
    const int64_t columns = p.references(2), rows = p.references(1);
    const uint16_t *const found = room.places + (plane * rows * columns + r) * p.K;
    const Threads team;
    team.each(p.K, [&](int k) {
      int by[3];
      p.displacement(found[k], by);
      int *const at = corners + 3 * k;
      at[0] = int(p.reference(0, plane)) + by[0];
      at[1] = int(p.reference(1, r / columns)) + by[1];
      at[2] = int(p.reference(2, r % columns)) + by[2];
    });
    team.sync();
  }

  struct Column {
    const Found &w;
    int z, y, x_;
    __device__ __forceinline__ bool given() const { return true; }
    __device__ __forceinline__ bool takes(int, bool) const { return true; }
    __device__ __forceinline__ cx x(int l) const {
      return w.room.x[w.room.held(w.p, z, y, x_) + l];
    }
    __device__ __forceinline__ cx d(int l) const {
      return w.room.g[w.room.held(w.p, z, y, x_) + l];
    }
    /// Added to the image.
    __device__ __forceinline__ void put(int l, cx one, bool) const {
      const Similar &p = w.p;
      cx *const to = (p.along ? p.along : p.data) + image_at(p, z, y, x_) + p.joints[l];
      atomicAdd(&to->x, one.x);
      atomicAdd(&to->y, one.y);
      if (l == 0 && !p.back)
        atomicAdd(&w.room.counts[w.room.counted(p, z, y, x_)], 1.f);
    }
  };
  __device__ __forceinline__ Column column(int k, int u) const {
    const int *const at = corners + 3 * k;
    return {*this, at[0] + u / p.side[2] / p.side[1], at[1] + u / p.side[2] % p.side[1],
            at[2] + u % p.side[2]};
  }
};

template <int KIND>
__global__ void k_arrays(Similar p, Room room, List a, Shared s, int64_t plane, double *slopes) {
  double slope[List::SLOPES] = {};
  const Found groups(p, room);
  const Steps<KIND, LOWER, Found> steps(a, s, groups, slope);
  const int64_t all = p.references(1) * p.references(2);
  SHARE_STEPS(a, s);
  for (int64_t r = blockIdx.x; r < all; r += gridDim.x) {
    groups.take(plane, r);
    steps.run();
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
  while (side > 1 && cover(1) * cover(2) > COVERED)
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

/// First along the patches, then along the joint entries.
List steps(const Similar &p) {
  List a(p.K, p.joint, p.voxels());
  if (p.K > 1 && p.t_similar > 0.f)
    a.lower(false, p.t_similar);
  if (p.joint > 1 && p.t_joint > 0.f)
    a.lower(true, p.t_joint, 1);
  return a;
}

/// As many voxels at a time as leave room for other thread blocks.
Shared shared(const Similar &p, List &a) {
  return Shared(a, kind(p), Found::own(p.K), THREADS, ENOUGH, SHARED);
}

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
  const auto over = [&](int64_t planes) {
    return blocks((planes * plane + THREADS - 1) / THREADS);
  };
  const auto leave = [&](int64_t from, int64_t to) {
    if (to > from && !p.back)
      k_leave<<<over(to - from), THREADS, 0, stream>>>(p, room, from, to);
  };
  List a = steps(p);
  const Shared s = shared(p, a);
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
      k_arrays<STEP><<<many, THREADS, s.bytes, stream>>>(p, room, a, s, i, slopes);
    else if (kind(p) == ALONG)
      k_arrays<ALONG><<<many, THREADS, s.bytes, stream>>>(p, room, a, s, i, slopes);
    else
      k_arrays<BACK><<<many, THREADS, s.bytes, stream>>>(p, room, a, s, i, slopes);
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
  List a = steps(*p);
  const bool fits = shared(*p, a).wide && tiles(*p).bytes <= size_t(SHARED);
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
