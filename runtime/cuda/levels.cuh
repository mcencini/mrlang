// A level of a wavelet transform along two or three axes in one pass on a card.
//
// Between the image and the array of the coefficients, which are not the same
// memory: one read and one write, where a pass along each axis has one each.  A
// thread block takes a tile in the last two axes and walks along the first, as
// stencils in three dimensions do.  It transforms a plane at a time along the two,
// and keeps in shared memory the TAPS planes that the filter along the first axis
// reaches.  The shift of the grid is part of the pass, and so is what `From` and
// `Into` do to a number as it is read and written: a threshold, a weight, a sum.
//
// The low band that the next level starts from goes to an array of its own.

#ifndef MRLANG_CUDA_LEVELS_CUH
#define MRLANG_CUDA_LEVELS_CUH

#include "../wavelet.h"

namespace mrlang_wavelet {

/// Shared memory of a block, whose size the launch says.
extern __shared__ __align__(32) unsigned char scratch[];

struct Level {
  int n[3], bands[3], shift[3];      // along the first axis, or n = 1, and the last two
  int64_t high[3], from[3], into[3]; // where high bands begin; strides, image and bands
  int64_t under[3];                  // strides of the low band's array
  int others;                        // the axes that are not transformed
  int64_t size[MAX_RANK], image[MAX_RANK], band[MAX_RANK], low[MAX_RANK]; // of those, and their strides
  int64_t tiles[3];                  // blocks along each axis
  int walk;                          // the pairs of planes a block goes
  bool deepest;                      // the low band is a result too, among the others
};

template <int TAPS> struct Tile {
  static constexpr int Y = TAPS <= 4 ? 8 : 4, X = 16; // pairs of entries
  static constexpr int H = 2 * Y + TAPS - 2, W = 2 * X + TAPS - 2;
  static constexpr int THREADS[2] = {128, 256}; // along two axes, along three
  /// `in`: even entries of a row, then odd ones (or low, then high).  A filter
  /// takes every other entry, and the threads of a warp that ask for places two
  /// numbers apart wait for each other at half of the banks.
  template <bool DEEP> struct Room {
    cx in[DEEP ? 2 : 1][H][2][W / 2];
    cx half[DEEP ? 2 : 1][H][2 * X];
    cx planes[DEEP ? TAPS : 1][2 * Y][2 * X];
    int row[H], column[W]; // the places that a tile reads, the same in every plane
  };
};

__device__ __forceinline__ cx shrunk(cx a, float t) {
  return (1 - t / fmaxf(sqrtf(a.x * a.x + a.y * a.y), t)) * a;
}

/// Where a block works: its tile and the arrays' first entries for it.
struct Place {
  int z, y, x;
  int64_t image, band, low;
  __device__ Place(const Level &l, int64_t b) : image(0), band(0), low(0) {
    x = int(b % l.tiles[2]);
    b /= l.tiles[2];
    y = int(b % l.tiles[1]);
    b /= l.tiles[1];
    z = int(b % l.tiles[0]);
    b /= l.tiles[0];
    for (int k = 0; k < l.others; ++k) {
      image += b % l.size[k] * l.image[k];
      band += b % l.size[k] * l.band[k];
      low += b % l.size[k] * l.low[k];
      b /= l.size[k];
    }
  }
};

/// The place in the image of entry i of the shifted line that analysis()
/// continues past its ends; negative: past what any band reads.
__device__ __forceinline__ int source(const Level &l, int axis, int i, int mode) {
  const int n = l.n[axis];
  if (!(mode & (PERIODIC | MIRROR))) // continued by zeros
    return i < 0 || i >= n ? -1 : i - l.shift[axis] + (i < l.shift[axis] ? n : 0);
  if (i < 0)
    i = mode & PERIODIC ? i + n : -1 - i;
  else if (i >= n)
    i = mode & PERIODIC ? i - n : 2 * n - 1 - i;
  if (i < 0 || i >= n)
    return -1;
  i -= l.shift[axis];
  return i < 0 ? i + n : i;
}

/// The filters: part of the launch, where the caller has them, or an array on the
/// card, which a block reads itself, as to ask for it would make the caller wait.
struct Given {
  Bank bank;
  template <int TAPS> __device__ __forceinline__ const Bank &here() const { return bank; }
};
/// Two rows of `taps`, the last entry first.
struct Kept {
  const float *rows;
  int64_t apart;
  template <int TAPS> __device__ __forceinline__ Bank here() const {
    Bank b;
    for (int r = 0; r < TAPS; ++r) {
      b.f[r] = rows[TAPS - 1 - r];
      b.f[TAPS + r] = rows[apart + TAPS - 1 - r];
    }
    return b;
  }
};

/// An array as it is, or shrunk by t.
struct Plain {
  cx *data;
  __device__ __forceinline__ cx load(int64_t at) const { return data[at]; }
  __device__ __forceinline__ void store(int64_t at, cx v) const { data[at] = v; }
};
/// An array of zeros, to whose ends what mirrored edges had read is added: there
/// several blocks may write the same entry.
struct Folded : Plain {
  __device__ __forceinline__ void add(int64_t at, cx v) const {
    atomicAdd(&data[at].x, v.x);
    atomicAdd(&data[at].y, v.y);
  }
};
struct Shrunk {
  cx *data;
  float t;
  __device__ __forceinline__ void store(int64_t at, cx v) const {
    data[at] = t > 0 ? shrunk(v, t) : v;
  }
};

/// put(i, load(i)) for i below N on a block of T threads.  A thread asks for all of its
/// numbers and then waits, once: one at a time it waited for each, some five a plane.
/// `load` is without branches where it can be, for it is called for the last i again.
template <int T, int N, class Load, class Put>
__device__ __forceinline__ void loaded(const Load &load, const Put &put) {
  constexpr int EACH = (N + T - 1) / T;
  cx got[EACH];
  const int first = int(threadIdx.x);
  MRLANG_EACH
  for (int r = 0; r < EACH; ++r)
    got[r] = load(first + r * T < N ? first + r * T : N - 1);
  MRLANG_EACH
  for (int r = 0; r < EACH; ++r)
    if (first + r * T < N)
      put(first + r * T, got[r]);
}
MRLANG_HD int within(int i) { return i < 0 ? 0 : i; }

/// Image to bands.
template <int TAPS, bool DEEP, class Filters, class From, class Into>
__global__ void k_split(From image, Into bands, cx *low_band, Level l, Filters filters, int mode,
                        int64_t count) {
  using Tiles = Tile<TAPS>;
  constexpr int X = Tiles::X, Y = Tiles::Y, H = Tiles::H, W = Tiles::W, P = DEEP ? 2 : 1;
  constexpr int Q = TAPS / 2, AHEAD = DEEP ? Q - 1 : 0;
  auto &room = *reinterpret_cast<typename Tiles::template Room<DEEP> *>(scratch);
  const Threads team;
  const Bank &bank = filters.template here<TAPS>();
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Place at(l, b);
    const int x0 = at.x * X, y0 = at.y * Y, z0 = at.z * l.walk;
    const int steps = l.bands[0] - z0 < l.walk ? l.bands[0] - z0 : l.walk;
    team.each(H, [&](int e) { room.row[e] = source(l, 1, 2 * y0 + 2 - TAPS + e, mode); });
    team.each(W, [&](int x) { room.column[x] = source(l, 2, 2 * x0 + 2 - TAPS + x, mode); });
    team.sync();
    for (int s = -AHEAD; s < steps; ++s) {
      const int z = z0 + s, slot = 2 * (s + AHEAD) % TAPS; // of plane 2 z
      const int plane[2] = {DEEP ? source(l, 0, 2 * z, mode) : 0,
                            DEEP ? source(l, 0, 2 * z + 1, mode) : 0};
      loaded<Tiles::THREADS[DEEP], P * H * W>(
          [&](int o) {
            const int e = o / W, i = e / H ? plane[1] : plane[0], j = room.row[e % H],
                      k = room.column[o % W];
            const cx v = image.load(at.image + within(i) * l.from[0] + within(j) * l.from[1] +
                                    within(k) * l.from[2]);
            const bool there = (i | j | k) >= 0;
            return cx{there ? v.x : 0.f, there ? v.y : 0.f};
          },
          [&](int o, cx v) {
            const int e = o / W, x = o % W;
            room.in[e / H][e % H][x % 2][x / 2] = v;
          });
      team.sync();
      team.each(P * H, X, [&](int e, int x) {
        const cx *even = room.in[e / H][e % H][0] + x + Q - 1, *odd = even + W / 2;
        cx low{}, high{};
        for (int q = 0; q < Q; ++q) {
          const cx one = odd[-q], other = even[-q];
          low = low + bank.f[2 * q] * one + bank.f[2 * q + 1] * other;
          high = high + bank.f[TAPS + 2 * q] * one + bank.f[TAPS + 2 * q + 1] * other;
        }
        room.half[e / H][e % H][x] = low;
        room.half[e / H][e % H][X + x] = high;
      });
      team.sync();
      team.each(P * Y, 2 * X, [&](int e, int x) {
        const int p = e / Y, y = e % Y;
        cx low{}, high{};
        for (int r = 0; r < TAPS; ++r) {
          const cx a = room.half[p][2 * y + TAPS - 1 - r][x];
          low = low + bank.f[r] * a;
          high = high + bank.f[TAPS + r] * a;
        }
        const int to = DEEP ? slot + p : 0; // slot is even, and so is TAPS
        room.planes[to][y][x] = low;
        room.planes[to][Y + y][x] = high;
      });
      team.sync();
      if (s < 0)
        continue;
      team.each(2 * Y, 2 * X, [&](int y, int x) {
        const int j = y0 + y % Y, k = x0 + x % X;
        if (j >= l.bands[1] || k >= l.bands[2])
          return;
        const int64_t to = at.band + (y < Y ? j : l.high[1] + j) * l.into[1] +
                           (x < X ? k : l.high[2] + k) * l.into[2];
        const auto put = [&](cx v) { // but the high band along the first axis
          if (y < Y && x < X && !l.deepest)
            low_band[at.low + z * l.under[0] + j * l.under[1] + k * l.under[2]] = v;
          else
            bands.store(to + z * l.into[0], v);
        };
        if constexpr (DEEP) {
          cx low{}, high{};
          for (int r = 0; r < TAPS; ++r) { // plane 2 z + 1 - r
            const cx a = room.planes[(slot + 1 - r + TAPS) % TAPS][y][x];
            low = low + bank.f[r] * a;
            high = high + bank.f[TAPS + r] * a;
          }
          put(low);
          bands.store(to + (l.high[0] + z) * l.into[0], high);
        } else {
          put(room.planes[0][y][x]);
        }
      });
      team.sync();
    }
  }
}

/// How many pairs of places a line of bands covers, `ahead` of them before its first:
/// with `folds` those that a mirrored edge had read too.
MRLANG_HD int covered(const Level &l, int axis, int ahead, bool folds) {
  return folds ? l.bands[axis] + ahead : (l.n[axis] + 1) / 2;
}

/// Bands to image: the transpose of k_split without its edges, which gives the
/// image back; into `Folded` with them, the transpose for MIRROR.
template <int TAPS, bool DEEP, class Filters, class From, class Into>
__global__ void k_join(From bands, const cx *low_band, Into image, Level l, Filters filters, int mode,
                       int64_t count) {
  using Tiles = Tile<TAPS>;
  constexpr int X = Tiles::X, Y = Tiles::Y, H = Tiles::H, W = Tiles::W, P = DEEP ? 2 : 1;
  constexpr int Q = TAPS / 2, AHEAD = DEEP ? Q - 1 : 0;
  constexpr bool FOLDS = std::is_same_v<Into, Folded>;
  constexpr int BEFORE = FOLDS ? Q - 1 : 0; // pairs of places in front of a line
  auto &room = *reinterpret_cast<typename Tiles::template Room<DEEP> *>(scratch);
  const Threads team;
  const Bank &bank = filters.template here<TAPS>();
  // The place of entry j in a band; negative: past its end.
  const auto entry = [&](int axis, int j) {
    const int m = l.bands[axis];
    if (FOLDS)
      return j >= BEFORE && j < m + BEFORE ? j - BEFORE : -1;
    return j < m ? j : mode & PERIODIC && j < 2 * m ? j - m : -1;
  };
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Place at(l, b);
    const int x0 = at.x * X, y0 = at.y * Y, z0 = at.z * l.walk;
    const int pairs = DEEP ? covered(l, 0, BEFORE, FOLDS) : 1;
    const int steps = pairs - z0 < l.walk ? pairs - z0 : l.walk;
    team.each(H / 2, [&](int e) { room.row[e] = entry(1, y0 + e); });
    team.each(W / 2, [&](int x) { room.column[x] = entry(2, x0 + x); });
    team.sync();
    for (int s = -AHEAD; s < steps; ++s) {
      const int z = z0 + s, slot = (s + AHEAD + AHEAD) % Q; // of the bands' plane z + AHEAD
      const int i = DEEP ? entry(0, z + AHEAD) : 0;
      const auto read = [&](int o) {
        const int e = o / W, x = o % W;
        const int p = e / H, y = e % H, u = y / (H / 2), w = x / (W / 2);
        const int j = room.row[y % (H / 2)], k = room.column[x % (W / 2)];
        cx v{};
        if ((i | j | k) >= 0) {
          if (p + u + w == 0 && !l.deepest)
            v = low_band[at.low + i * l.under[0] + j * l.under[1] + k * l.under[2]];
          else
            v = bands.load(at.band + (p ? l.high[0] + i : i) * l.into[0] +
                           (u ? l.high[1] + j : j) * l.into[1] +
                           (w ? l.high[2] + k : k) * l.into[2]);
        }
        return v;
      };
      loaded<Tiles::THREADS[DEEP], P * H * W>(read, [&](int o, cx v) {
        const int e = o / W, x = o % W;
        room.in[e / H][e % H][x / (W / 2)][x % (W / 2)] = v;
      });
      team.sync();
      team.each(P * H, 2 * X, [&](int e, int x) {
        const cx *low = room.in[e / H][e % H][0] + x / 2, *high = low + W / 2;
        const int odd = 1 - x % 2;
        cx sum{};
        for (int q = 0; q < Q; ++q)
          sum = sum + tap(bank, 2 * q, odd) * low[q] + tap(bank, TAPS + 2 * q, odd) * high[q];
        room.half[e / H][e % H][x] = sum;
      });
      team.sync();
      team.each(P * 2 * Y, 2 * X, [&](int e, int x) {
        const int p = e / (2 * Y), y = e % (2 * Y), odd = 1 - y % 2;
        cx sum{};
        for (int q = 0; q < Q; ++q)
          sum = sum + tap(bank, 2 * q, odd) * room.half[p][y / 2 + q][x] +
                tap(bank, TAPS + 2 * q, odd) * room.half[p][H / 2 + y / 2 + q][x];
        room.planes[DEEP ? 2 * slot + p : 0][y][x] = sum;
      });
      team.sync();
      if (s < 0)
        continue;
      team.each(P * 2 * Y, 2 * X, [&](int e, int x) {
        const int o = e / (2 * Y), y = e % (2 * Y);
        int i[3] = {DEEP ? 2 * z + o : 0, 2 * y0 + y, 2 * x0 + x};
        bool alone = true; // the only place that goes to this entry
        if constexpr (FOLDS) {
          for (int d = DEEP ? 0 : 1; d < 3; ++d) {
            if (i[d] >= 2 * covered(l, d, BEFORE, true))
              return; // no band reaches there, and the entry it mirrors is not at an end
            const int at = i[d] - 2 * BEFORE;
            alone = alone && at >= TAPS && at < l.n[d] - TAPS;
            i[d] = source(l, d, at, MIRROR);
          }
          if ((i[0] | i[1] | i[2]) < 0)
            return;
        } else if (i[0] >= l.n[0] || i[1] >= l.n[1] || i[2] >= l.n[2]) {
          return;
        }
        cx sum{};
        if constexpr (DEEP) {
          for (int q = 0; q < Q; ++q) { // the bands' plane z + q
            const int from = 2 * ((slot + 1 + q) % Q);
            sum = sum + tap(bank, 2 * q, 1 - o) * room.planes[from][y][x] +
                  tap(bank, TAPS + 2 * q, 1 - o) * room.planes[from + 1][y][x];
          }
        } else {
          sum = room.planes[0][y][x];
        }
        int64_t to = at.image;
        for (int d = 0; d < 3; ++d) {
          i[d] -= FOLDS ? 0 : l.shift[d]; // done by source()
          to += (i[d] < 0 ? i[d] + l.n[d] : i[d]) * l.from[d];
        }
        if constexpr (FOLDS) {
          if (!alone)
            return image.add(to, sum);
        }
        image.store(to, sum);
      });
      team.sync();
    }
  }
}

inline unsigned blocks(int64_t n) { return unsigned(n < 65535 ? n : 65535); }

/// The strides of an array of its own; its size.
inline int64_t dense(int rank, const int64_t *extent, int64_t *stride) {
  int64_t n = 1;
  for (int k = rank - 1; k >= 0; --k) {
    stride[k] = n;
    n *= extent[k];
  }
  return n;
}

/// A corner of one array into another, or in place, shrunk by t.  `Move` leaves zeros
/// behind: the bands that come there have gaps between them.
template <bool Move> __global__ void k_corner(cx *in, cx *out, Level l, float t, int64_t count) {
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Place at(l, b);
    for (int x = threadIdx.x; x < l.n[2]; x += blockDim.x) {
      cx &from = in[at.image + x * l.from[2]];
      const cx value = from;
      if (Move)
        from = cx{0.f, 0.f};
      out[at.band + x * l.into[2]] = t > 0 ? shrunk(value, t) : value;
    }
  }
}

/// The part `extent` of an array.
template <bool Move = false>
inline void corner(cx *in, cx *out, int rank, const int64_t *extent, const int64_t *from,
            const int64_t *into, float t, cudaStream_t stream) {
  Level l{};
  int64_t count = 1;
  l.tiles[0] = l.tiles[1] = l.tiles[2] = 1;
  l.n[2] = int(extent[rank - 1]);
  l.from[2] = from[rank - 1];
  l.into[2] = into[rank - 1];
  for (int k = rank - 2; k >= 0; --k) {
    l.size[l.others] = extent[k];
    l.image[l.others] = from[k];
    l.band[l.others++] = into[k];
    count *= extent[k];
  }
  k_corner<Move><<<blocks(count), 128, 0, stream>>>(in, out, l, t, count);
}

/// The levels of a transform that go along two or three axes each, one after the
/// other: which steps they are and where their low bands lie in between.
struct Levels {
  int rank = 0, taps = 0, mode = 0, levels = 0;
  int64_t shape[MAX_RANK] = {}, outer[MAX_RANK], inside[MAX_RANK]; // the image; both arrays' strides
  int64_t shift[MAX_RANK] = {};
  bool aligned = false; // every grid turned so that a filter starts where the line does
  const Step *steps = nullptr;
  int64_t count = 0, here = 0; // steps, and those of these levels
  int64_t first[65];
  cx *bands = nullptr;
  /// Where the low band of each level lies until the next one has read it.  One that is
  /// not `apart` is written among the bands first and carried over.
  cx *held[64];
  bool apart[64];
  /// Bands that nobody else looks at lie where there is room: those of a level that has
  /// a `home`, without gaps, there, and the finest low band stays among the coefficients.
  bool loose = false;
  cx *home[64] = {};

  /// Steps of one axis each; those of a level go from its last axis to its first.
  int axes(int64_t i) const {
    int k = 1;
    while (i + k < count && steps[i + k].axis < steps[i + k - 1].axis)
      ++k;
    return k;
  }

  /// False: the first level goes along one axis or more than three.
  bool take(int _rank, const int64_t *_shape, const int64_t *whole, const Step *_steps,
            int64_t _count, int _taps, int _mode) {
    rank = _rank;
    taps = _taps;
    mode = _mode;
    steps = _steps;
    count = _count;
    for (int k = 0; k < rank; ++k)
      shape[k] = _shape[k];
    dense(rank, shape, outer);
    dense(rank, whole, inside);
    while (here < count && levels < 64) {
      const int many = axes(here);
      if (many < 2 || many > 3)
        break;
      first[levels++] = here;
      here += many;
    }
    first[levels] = here;
    return levels > 0;
  }

  /// The part of the array that level k transforms.
  void extent(int k, int64_t *n) const {
    for (int d = 0; d < rank; ++d)
      n[d] = shape[d];
    for (int64_t i = 0; i < first[k]; ++i)
      n[steps[i].axis] = band(int(steps[i].n), taps, mode);
  }

  /// Entries of the low bands between levels.
  int64_t between() const {
    int64_t n[MAX_RANK], own[MAX_RANK], sum = 0;
    for (int k = 1; k < levels; ++k) {
      extent(k, n);
      sum += dense(rank, n, own);
    }
    return sum;
  }

  /// `room`: an array for between(), or null for the image's own, which is read by the
  /// first level and so holds what comes after it.
  void place(cx *_bands, cx *image, cx *room) {
    int64_t n[MAX_RANK], own[MAX_RANK];
    bands = _bands;
    cx *const work = room ? room : image, *const end = work + (room ? between() : dense(rank, shape, own));
    cx *next = room ? work : end;
    for (int k = 0; k + 1 < levels; ++k) {
      extent(k + 1, n);
      const int64_t size = dense(rank, n, own);
      apart[k] = next + size <= end;
      held[k] = apart[k] ? next : work;
      next = held[k] + size;
    }
  }

  /// The same for bands that only the way back reads.  False: no room in the image.
  bool place_loose(cx *_bands, cx *image) {
    int64_t n[MAX_RANK], own[MAX_RANK];
    if (here != count)
      return false;
    bands = _bands;
    held[0] = bands;
    apart[0] = true;
    cx *next = image, *const end = image + dense(rank, shape, own);
    for (int k = 1; k < levels; ++k) {
      extent(k + 1, n); // of the low band
      const int64_t size = dense(rank, n, own);
      home[k] = next;
      held[k] = next + (size << (first[k + 1] - first[k]));
      apart[k] = true;
      next = held[k] + (k < levels - 1 ? size : 0);
    }
    if (next > end) {
      for (cx *&at : home)
        at = nullptr;
      return false;
    }
    loose = true;
    return true;
  }

  /// Level k as its kernel takes it, `folds` with `Folded`; returns the number of blocks.
  int64_t level(Level &l, int k, bool back, bool folds = false) const {
    l = {};
    unsigned done = 0;
    int64_t extents[MAX_RANK], low[MAX_RANK], from[MAX_RANK], into[MAX_RANK], under[MAX_RANK];
    extent(k, extents);
    extent(k + 1, low);
    l.deepest = k == levels - 1 && here == count;
    dense(rank, extents, from);
    dense(rank, low, under);
    const bool among = k < levels - 1 ? !apart[k] || (loose && !k) : true;
    for (int d = 0; d < rank; ++d) {
      from[d] = loose && k == 1 ? inside[d] : from[d];
      under[d] = among ? inside[d] : under[d];
      into[d] = inside[d];
    }
    if (home[k]) {
      for (int i = int(first[k]); i < first[k + 1]; ++i)
        low[steps[i].axis] *= 2;
      dense(rank, low, into);
    }
    for (int d = 0; d < 3; ++d)
      l.n[d] = l.bands[d] = 1, l.tiles[d] = 1;
    const int many = int(first[k + 1] - first[k]);
    for (int i = 0; i < many; ++i) {
      const Step &s = steps[first[k] + i];
      const int d = 2 - i;
      done |= 1u << s.axis;
      l.n[d] = int(s.n);
      l.bands[d] = band(int(s.n), taps, mode);
      l.high[d] = home[k] ? l.bands[d] : s.high;
      l.from[d] = from[s.axis];
      l.into[d] = into[s.axis];
      l.under[d] = under[s.axis];
      const int64_t by = aligned ? 2 - taps : k ? 0 : shift[s.axis];
      l.shift[d] = int((by % s.n + s.n) % s.n);
    }
    int64_t others = 1;
    for (int d = rank - 1; d >= 0; --d)
      if (!(done >> d & 1)) {
        l.size[l.others] = extents[d];
        l.image[l.others] = from[d];
        l.low[l.others] = under[d];
        l.band[l.others++] = into[d];
        others *= extents[d];
      }
    const auto pairs = [&](int d) {
      return int64_t(back ? covered(l, d, taps / 2 - 1, folds) : l.bands[d]);
    };
    const auto split = [](int64_t n, int64_t by) { return (n + by - 1) / by; };
    l.tiles[2] = split(pairs(2), 16);
    l.tiles[1] = split(pairs(1), taps <= 4 ? 8 : 4);
    l.walk = 1;
    if (many == 3) {
      // Whole columns read nothing twice, but a small volume has few of them for
      // the card's many processors.
      const int64_t columns = l.tiles[2] * l.tiles[1] * others, parts = split(1024, columns);
      const int64_t all = split(pairs(0), parts);
      l.walk = int(all < 16 ? 16 : all);
      l.tiles[0] = split(pairs(0), l.walk);
    }
    return l.tiles[0] * l.tiles[1] * l.tiles[2] * others;
  }

  cx *low(int k) const { return k < levels - 1 && apart[k] ? held[k] : bands; }

  /// Low band k from among the bands to where the next level reads it, or home.
  void carry(int k, bool back, cudaStream_t stream) const {
    int64_t n[MAX_RANK], own[MAX_RANK];
    extent(k + 1, n);
    dense(rank, n, own);
    if (back)
      corner(held[k], bands, rank, n, own, inside, 0, stream);
    else
      corner<true>(bands, held[k], rank, n, inside, own, 0, stream);
  }

  /// `f`, which reads or writes the bands, for those of level k.
  template <class F> F at_home(F f, int k) const {
    if (home[k])
      f.data = home[k];
    return f;
  }

  /// Image to bands; `into` writes those that are results.
  template <int TAPS, class Filters, class From, class Into>
  void there(From image, Into into, Filters filters, cudaStream_t stream) const {
    for (int k = 0; k < levels; ++k) {
      Level l;
      const int64_t n = level(l, k, false);
      const auto run = [&](auto from) {
        using F = decltype(from);
        if (first[k + 1] - first[k] == 3)
          k_split<TAPS, true, Filters, F, Into>
              <<<blocks(n), Tile<TAPS>::THREADS[1], sizeof(typename Tile<TAPS>::template Room<true>), stream>>>(
                  from, at_home(into, k), low(k), l, filters, mode, n);
        else
          k_split<TAPS, false, Filters, F, Into>
              <<<blocks(n), Tile<TAPS>::THREADS[0], sizeof(typename Tile<TAPS>::template Room<false>), stream>>>(
                  from, at_home(into, k), low(k), l, filters, mode, n);
      };
      if (k)
        run(Plain{held[k - 1]});
      else
        run(image);
      if (k < levels - 1 && !apart[k])
        carry(k, false, stream);
    }
  }

  /// Bands to image.  Changes the bands only where a low band is not `apart`.
  template <int TAPS, class Filters, class From, class Into>
  void back(From from, Into image, Filters filters, int how, cudaStream_t stream) const {
    for (int k = levels - 1; k >= 0; --k) {
      Level l;
      const bool folds = how & MIRROR;
      const int64_t n = level(l, k, true, folds);
      if (k < levels - 1 && !apart[k])
        carry(k, true, stream);
      const auto run = [&](auto into) {
        using I = decltype(into);
        if (first[k + 1] - first[k] == 3)
          k_join<TAPS, true, Filters, From, I>
              <<<blocks(n), Tile<TAPS>::THREADS[1], sizeof(typename Tile<TAPS>::template Room<true>), stream>>>(
                  at_home(from, k), low(k), into, l, filters, how, n);
        else
          k_join<TAPS, false, Filters, From, I>
              <<<blocks(n), Tile<TAPS>::THREADS[0], sizeof(typename Tile<TAPS>::template Room<false>), stream>>>(
                  at_home(from, k), low(k), into, l, filters, how, n);
      };
      if (folds) {
        int64_t extents[MAX_RANK], own[MAX_RANK];
        extent(k, extents);
        cx *const to = k ? held[k - 1] : image.data;
        cudaMemsetAsync(to, 0, dense(rank, extents, own) * sizeof(cx), stream);
        run(Folded{{to}});
      } else if (k) {
        run(Plain{held[k - 1]});
      } else {
        run(image);
      }
    }
  }
};

} // namespace mrlang_wavelet

#endif
