// Wavelet transforms of any size on NVIDIA cards: see ../wavelet.h.
//
// One thread block per line, or per four lines next to each other in memory,
// which it copies to shared memory: nothing is allocated on the card.  Memory
// comes in pieces of 32 bytes, four numbers; along any axis but the last, a
// block with a single line would use one of them.  The launches go to the caller's stream, in the CUDA
// context of the calling thread (PyTorch's).

#include <cuda_runtime.h>

#include <type_traits>

#include "../wavelet.h"

#include <algorithm>
#include <vector>

using namespace mrlang_wavelet;

/// One number of each of W lines side by side.
template <int W> struct alignas(8 * W) Side {
  cx line[W];
};
template <int W> __device__ __forceinline__ Side<W> operator+(Side<W> a, const Side<W> &b) {
  for (int w = 0; w < W; ++w)
    a.line[w] = a.line[w] + b.line[w];
  return a;
}
template <int W> __device__ __forceinline__ Side<W> operator*(float f, Side<W> a) {
  for (int w = 0; w < W; ++w)
    a.line[w] = f * a.line[w];
  return a;
}

extern __shared__ Side<4> scratch[]; // aligned for either width

/// Step `s` on `count` groups of up to W lines; those of a group are
/// neighbours along the last axis.
template <int TAPS, int W>
__global__ void k_step(cx *data, int rank, Step s, Step stride, Bank bank, int mode,
                       int64_t count) {
  using T = Side<W>;
  const Threads team;
  const int n = int(s.n), m = band(n, TAPS, mode);
  const int64_t by = stride.extent[s.axis];
  const int64_t inner = W > 1 ? s.extent[rank - 1] : 1, groups = (inner + W - 1) / W;
  T *const room = reinterpret_cast<T *>(scratch);
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const int64_t from = b % groups * W;
    const int wide = int(inner - from < W ? inner - from : W);
    cx *const at = data + from + line(s, W > 1 ? rank - 1 : rank, stride.extent, b / groups);
    const auto load = [&](int64_t i) {
      T a{};
      for (int w = 0; w < wide; ++w)
        a.line[w] = at[i * by + w];
      return a;
    };
    const auto store = [&](int64_t i, const T &a) {
      for (int w = 0; w < wide; ++w)
        at[i * by + w] = a.line[w];
    };
    if (mode & SYNTHESIS) {
      T *const low = room, *const high = room + m;
      team.each(m, [&](int j) {
        low[j] = load(j);
        high[j] = load(s.high + j);
      });
      team.sync();
      synthesis<TAPS>(team, low, high, n, bank, mode, store);
    } else {
      T *const x = room + TAPS;
      team.each(n, [&](int i) { x[i] = load(i); });
      team.sync();
      analysis<TAPS>(team, x, n, bank, mode, [&](int j, const T &a, const T &c) {
        store(j, a);
        store(s.high + j, c);
      });
      // The gap between the bands.
      team.each(int(s.high) - m, [&](int j) { store(m + j, T{}); });
    }
    team.sync();
  }
}

// --- a level along two or three axes in one pass --------------------------------------
//
// Between the image and the array of the coefficients, which are not the same
// memory: one read and one write, where a pass along each axis has one each.  A
// thread block takes a tile in the last two axes and walks along the first, as
// stencils in three dimensions do.  It transforms a plane at a time along the two,
// and keeps in shared memory the TAPS planes that the filter along the first axis
// reaches.  The shift of the grid and the threshold are part of the pass.

struct Level {
  int n[3], bands[3], shift[3];    // along the first axis, or n = 1, and the last two
  int64_t high[3], from[3], into[3]; // where high bands begin; strides, image and bands
  int others;                      // the axes that are not transformed
  int64_t size[MAX_RANK], image[MAX_RANK], band[MAX_RANK]; // of those, and their strides
  int64_t tiles[3];                // blocks along each axis
  int walk;                        // the pairs of planes a block goes
  bool deepest;                    // the low band is a result too
};

template <int TAPS> struct Tile {
  static constexpr int Y = TAPS <= 4 ? 8 : 4, X = 16; // pairs of entries
  static constexpr int H = 2 * Y + TAPS - 2, W = 2 * X + TAPS - 2;
  template <bool DEEP> struct Room {
    cx in[DEEP ? 2 : 1][H][W];
    cx half[DEEP ? 2 : 1][H][2 * X];
    cx planes[DEEP ? TAPS : 1][2 * Y][2 * X];
  };
};

__device__ __forceinline__ cx shrunk(cx a, float t) {
  return (1 - t / fmaxf(sqrtf(a.x * a.x + a.y * a.y), t)) * a;
}

/// Where a block works: its tile and the arrays' first entries for it.
struct Place {
  int z, y, x;
  int64_t image, band;
  __device__ Place(const Level &l, int64_t b) : image(0), band(0) {
    x = int(b % l.tiles[2]);
    b /= l.tiles[2];
    y = int(b % l.tiles[1]);
    b /= l.tiles[1];
    z = int(b % l.tiles[0]);
    b /= l.tiles[0];
    for (int k = 0; k < l.others; ++k) {
      image += b % l.size[k] * l.image[k];
      band += b % l.size[k] * l.band[k];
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

/// Image to bands; those but the low one shrink by t.
template <int TAPS, bool DEEP>
__global__ void k_split(const cx *image, cx *bands, Level l, Bank bank, int mode, float t,
                        int64_t count) {
  using Tiles = Tile<TAPS>;
  constexpr int X = Tiles::X, Y = Tiles::Y, H = Tiles::H, W = Tiles::W, P = DEEP ? 2 : 1;
  constexpr int AHEAD = DEEP ? TAPS / 2 - 1 : 0;
  auto &room = *reinterpret_cast<typename Tiles::template Room<DEEP> *>(scratch);
  const Threads team;
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Place at(l, b);
    const int x0 = at.x * X, y0 = at.y * Y, z0 = at.z * l.walk;
    const int steps = l.bands[0] - z0 < l.walk ? l.bands[0] - z0 : l.walk;
    for (int s = -AHEAD; s < steps; ++s) {
      const int z = z0 + s, slot = 2 * (s + AHEAD) % TAPS; // of plane 2 z
      team.each(P * H, W, [&](int e, int x) {
        const int i = DEEP ? source(l, 0, 2 * z + e / H, mode) : 0;
        const int j = source(l, 1, 2 * y0 + 2 - TAPS + e % H, mode);
        const int k = source(l, 2, 2 * x0 + 2 - TAPS + x, mode);
        const bool inside = i >= 0 && j >= 0 && k >= 0;
        room.in[e / H][e % H][x] =
            inside ? image[at.image + i * l.from[0] + j * l.from[1] + k * l.from[2]] : cx{};
      });
      team.sync();
      team.each(P * H, X, [&](int e, int x) {
        const cx *line = room.in[e / H][e % H] + 2 * x + TAPS - 1;
        cx low{}, high{};
        for (int r = 0; r < TAPS; ++r) {
          low = low + bank.f[r] * line[-r];
          high = high + bank.f[TAPS + r] * line[-r];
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
        const bool side = y >= Y || x >= X || l.deepest;
        if constexpr (DEEP) {
          cx low{}, high{};
          for (int r = 0; r < TAPS; ++r) { // plane 2 z + 1 - r
            const cx a = room.planes[(slot + 1 - r + TAPS) % TAPS][y][x];
            low = low + bank.f[r] * a;
            high = high + bank.f[TAPS + r] * a;
          }
          bands[to + z * l.into[0]] = side && t > 0 ? shrunk(low, t) : low;
          bands[to + (l.high[0] + z) * l.into[0]] = t > 0 ? shrunk(high, t) : high;
        } else {
          const cx a = room.planes[0][y][x];
          bands[to] = side && t > 0 ? shrunk(a, t) : a;
        }
      });
      team.sync();
    }
  }
}

/// Bands to image: the transpose of k_split without its edges, which gives the
/// image back.
template <int TAPS, bool DEEP>
__global__ void k_join(const cx *bands, cx *image, Level l, Bank bank, int mode, int64_t count) {
  using Tiles = Tile<TAPS>;
  constexpr int X = Tiles::X, Y = Tiles::Y, H = Tiles::H, W = Tiles::W, P = DEEP ? 2 : 1;
  constexpr int Q = TAPS / 2, AHEAD = DEEP ? Q - 1 : 0;
  auto &room = *reinterpret_cast<typename Tiles::template Room<DEEP> *>(scratch);
  const Threads team;
  // The place of entry j of a band; negative: past its end.
  const auto entry = [&](int axis, int j, bool high) -> int64_t {
    const int m = l.bands[axis];
    if (j >= m) {
      if (!(mode & PERIODIC) || j >= 2 * m)
        return -1;
      j -= m;
    }
    return high ? l.high[axis] + j : j;
  };
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    const Place at(l, b);
    const int x0 = at.x * X, y0 = at.y * Y, z0 = at.z * l.walk;
    const int pairs = (l.n[0] + 1) / 2;
    const int steps = pairs - z0 < l.walk ? pairs - z0 : l.walk;
    for (int s = -AHEAD; s < steps; ++s) {
      const int z = z0 + s, slot = (s + AHEAD + AHEAD) % Q; // of the bands' plane z + AHEAD
      team.each(P * H, W, [&](int e, int x) {
        const int y = e % H;
        const int64_t i = DEEP ? entry(0, z + AHEAD, e / H) : 0;
        const int64_t j = entry(1, y0 + y % (H / 2), y >= H / 2);
        const int64_t k = entry(2, x0 + x % (W / 2), x >= W / 2);
        const bool inside = i >= 0 && j >= 0 && k >= 0;
        room.in[e / H][y][x] =
            inside ? bands[at.band + i * l.into[0] + j * l.into[1] + k * l.into[2]] : cx{};
      });
      team.sync();
      team.each(P * H, 2 * X, [&](int e, int x) {
        const cx *low = room.in[e / H][e % H] + x / 2, *high = low + W / 2;
        const int odd = 1 - x % 2;
        cx sum{};
        for (int q = 0; q < Q; ++q)
          sum = sum + bank.f[2 * q + odd] * low[q] + bank.f[TAPS + 2 * q + odd] * high[q];
        room.half[e / H][e % H][x] = sum;
      });
      team.sync();
      team.each(P * 2 * Y, 2 * X, [&](int e, int x) {
        const int p = e / (2 * Y), y = e % (2 * Y), odd = 1 - y % 2;
        cx sum{};
        for (int q = 0; q < Q; ++q)
          sum = sum + bank.f[2 * q + odd] * room.half[p][y / 2 + q][x] +
                bank.f[TAPS + 2 * q + odd] * room.half[p][H / 2 + y / 2 + q][x];
        room.planes[DEEP ? 2 * slot + p : 0][y][x] = sum;
      });
      team.sync();
      if (s < 0)
        continue;
      team.each(P * 2 * Y, 2 * X, [&](int e, int x) {
        const int o = e / (2 * Y), y = e % (2 * Y);
        int i[3] = {DEEP ? 2 * z + o : 0, 2 * y0 + y, 2 * x0 + x};
        if (i[0] >= l.n[0] || i[1] >= l.n[1] || i[2] >= l.n[2])
          return;
        cx sum{};
        if constexpr (DEEP) {
          for (int q = 0; q < Q; ++q) { // the bands' plane z + q
            const int from = 2 * ((slot + 1 + q) % Q);
            sum = sum + bank.f[2 * q + 1 - o] * room.planes[from][y][x] +
                  bank.f[TAPS + 2 * q + 1 - o] * room.planes[from + 1][y][x];
          }
        } else {
          sum = room.planes[0][y][x];
        }
        int64_t to = at.image;
        for (int d = 0; d < 3; ++d) {
          i[d] -= l.shift[d];
          to += (i[d] < 0 ? i[d] + l.n[d] : i[d]) * l.from[d];
        }
        image[to] = sum;
      });
      team.sync();
    }
  }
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

namespace {

unsigned blocks(int64_t n) { return unsigned(std::min<int64_t>(n, 65535)); }

/// The level that `steps`, one for each axis from the last, describe, between
/// arrays with strides `from` and `into`.  Returns the number of blocks.
int64_t level(Level &l, const Step *steps, int axes, int rank, const int64_t *extent,
              const int64_t *from, const int64_t *into, const int64_t *shift, int taps, int mode,
              bool back) {
  l = {};
  unsigned done = 0;
  for (int d = 0; d < 3; ++d) {
    l.n[d] = l.bands[d] = 1;
    l.tiles[d] = 1;
  }
  for (int k = 0; k < axes; ++k) {
    const Step &s = steps[k];
    const int d = 2 - k;
    done |= 1u << s.axis;
    l.n[d] = int(s.n);
    l.bands[d] = band(int(s.n), taps, mode);
    l.high[d] = s.high;
    l.from[d] = from[s.axis];
    l.into[d] = into[s.axis];
    l.shift[d] = shift ? int((shift[s.axis] % s.n + s.n) % s.n) : 0;
  }
  int64_t others = 1;
  for (int k = rank - 1; k >= 0; --k)
    if (!(done >> k & 1)) {
      l.size[l.others] = extent[k];
      l.image[l.others] = from[k];
      l.band[l.others++] = into[k];
      others *= extent[k];
    }
  const auto pairs = [&](int d) { return int64_t(back ? (l.n[d] + 1) / 2 : l.bands[d]); };
  const auto split = [](int64_t n, int64_t by) { return (n + by - 1) / by; };
  l.tiles[2] = split(pairs(2), 16);
  l.tiles[1] = split(pairs(1), taps <= 4 ? 8 : 4);
  l.walk = 1;
  if (axes == 3) {
    // Whole columns read nothing twice, but a small volume has few of them for
    // the card's many processors.
    const int64_t columns = l.tiles[2] * l.tiles[1] * others, parts = split(1024, columns);
    l.walk = int(std::max<int64_t>(split(pairs(0), parts), 16));
    l.tiles[0] = split(pairs(0), l.walk);
  }
  return l.tiles[0] * l.tiles[1] * l.tiles[2] * others;
}

/// The strides of an array of its own.
void dense(int rank, const int64_t *extent, int64_t *stride) {
  int64_t n = 1;
  for (int k = rank - 1; k >= 0; --k) {
    stride[k] = n;
    n *= extent[k];
  }
}

template <bool Move = false>
void corner(cx *in, cx *out, int rank, const int64_t *extent, const int64_t *from,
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

} // namespace

extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_wavelet(void *data, int rank, const int64_t *stride, const Step *steps, int64_t count,
                    const float *filters, int taps, int mode, void *stream) {
  if (rank > MAX_RANK || taps > MAX_TAPS)
    return "too many axes or filter taps";
  Bank bank;
  std::copy_n(filters, 2 * taps, bank.f);
  Step strides{};
  std::copy_n(stride, rank, strides.extent);
  for (int64_t i = 0; i < count; ++i)
    if (steps[i].n > MAX_LINE)
      return "a line is too long for the card's shared memory";
  const bool known = with_taps(taps, [&](auto TAPS) {
    for (int64_t i = 0; i < count; ++i) {
      const Step &s = steps[i];
      const int64_t all_lines = lines(s, rank);
      if (!all_lines)
        continue;
      const int threads = s.n <= 64 ? 64 : s.n <= 512 ? 128 : 256;
      const auto start = [&](auto W) {
        const int64_t inner = W > 1 ? s.extent[rank - 1] : 1;
        const int64_t groups = all_lines / inner * ((inner + W - 1) / W);
        const unsigned grid = unsigned(std::min<int64_t>(groups, 65535));
        k_step<decltype(TAPS)::value, decltype(W)::value>
            <<<grid, threads, (s.n + 2 * MAX_TAPS) * W * sizeof(cx),
               static_cast<cudaStream_t>(stream)>>>(static_cast<cx *>(data), rank, s, strides,
                                                    bank, mode, groups);
      };
      // Four long lines would not fit in shared memory.
      if (s.axis != rank - 1 && stride[rank - 1] == 1 && s.n <= MAX_LINE / 4)
        start(std::integral_constant<int, 4>{});
      else
        start(std::integral_constant<int, 1>{});
    }
  });
  if (!known)
    return "no code for this filter length";
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

namespace {

/// See the two functions below.  `aligned`: the bands of every level begin with the
/// sum over the line's first entries, not with that over the entries around them.
int levels_in_one_pass(void *image, void *coefficients, int rank, const int64_t *shape,
                       const int64_t *whole, const int64_t *shift, const Step *steps, int64_t count,
                       const float *filters, int taps, const int *modes, float t, int there,
                       int again, void *room, void *queue, bool aligned) {
  if (again && modes[1] & MIRROR) // no code for what folds back at the edges
    return 2;
  if (rank > MAX_RANK || taps > MAX_TAPS || count < 2)
    return 2;
  // On a card that is short of memory the image may be in the host's.
  cudaPointerAttributes where{};
  if (cudaPointerGetAttributes(&where, image) != cudaSuccess) {
    cudaGetLastError();
    return 2;
  }
  if (where.type != cudaMemoryTypeDevice)
    return 2;
  cx *const a = static_cast<cx *>(image), *const work = room ? static_cast<cx *>(room) : a;
  cx *const c = static_cast<cx *>(coefficients);
  const auto stream = static_cast<cudaStream_t>(queue);
  int64_t outer[MAX_RANK], inside[MAX_RANK], extent[MAX_RANK], own[MAX_RANK];
  dense(rank, shape, outer);
  dense(rank, whole, inside);
  // The steps of a level go from its last axis to its first.
  const auto axes_at = [&](int64_t i) {
    int k = 1;
    while (i + k < count && steps[i + k].axis < steps[i + k - 1].axis)
      ++k;
    return k;
  };
  int64_t first[64], here = 0;
  int levels = 0;
  while (here < count && levels < 64) {
    const int axes = axes_at(here);
    if (axes < 2 || axes > 3)
      break;
    first[levels++] = here;
    here += axes;
  }
  if (!levels || (aligned && here < count))
    return 2;
  int64_t back_by[MAX_RANK]; // turns the grid so that a filter starts where the line does
  std::fill_n(back_by, MAX_RANK, 2 - taps);
  for (int k = 0; shift && k < rank; ++k) { // only what is transformed is turned
    bool found = !shift[k];
    for (int i = 0; i < axes_at(0); ++i)
      found |= steps[i].axis == k;
    if (!found)
      return 2;
  }
  const int64_t rest = count - here;
  // The part of the array that level k transforms.
  const auto extent_at = [&](int k) {
    std::copy_n(shape, rank, extent);
    for (int64_t i = 0; i < here; ++i)
      if (i < first[k])
        extent[steps[i].axis] = band(int(steps[i].n), taps, modes[0]);
  };
  const char *wrong = nullptr;
  Bank bank;
  const bool known = with_taps(taps, [&](auto TAPS) {
    constexpr int L = decltype(TAPS)::value;
    const auto run = [&](int k, bool back) {
      extent_at(k);
      const int64_t *strides = outer;
      if (k) {
        dense(rank, extent, own);
        strides = own;
        if (!back)
          corner<true>(c, work, rank, extent, inside, own, 0, stream);
      }
      Level l;
      const int axes = axes_at(first[k]);
      const int64_t n = level(l, steps + first[k], axes, rank, extent, strides, inside,
                              aligned ? back_by : k ? nullptr : shift, taps, modes[0], back);
      l.deepest = k == levels - 1 && !rest;
      const unsigned grid = blocks(n);
      if (back) {
        const int mode = modes[1];
        if (axes == 3)
          k_join<L, true>
              <<<grid, 256, sizeof(typename Tile<L>::template Room<true>), stream>>>(c, k ? work : a, l, bank, mode, n);
        else
          k_join<L, false>
              <<<grid, 128, sizeof(typename Tile<L>::template Room<false>), stream>>>(c, k ? work : a, l, bank, mode, n);
        if (k)
          corner(work, c, rank, extent, own, inside, 0, stream);
      } else {
        const int mode = modes[0];
        if (axes == 3)
          k_split<L, true>
              <<<grid, 256, sizeof(typename Tile<L>::template Room<true>), stream>>>(k ? work : a, c, l, bank, mode, t, n);
        else
          k_split<L, false>
              <<<grid, 128, sizeof(typename Tile<L>::template Room<false>), stream>>>(k ? work : a, c, l, bank, mode, t, n);
      }
    };
    if (there) {
      std::copy_n(filters, 2 * taps, bank.f);
      for (int k = 0; k < levels; ++k)
        run(k, false);
      if (rest) {
        wrong = mrlang_cuda_wavelet(c, rank, inside, steps + here, rest, filters, taps, modes[0],
                                    queue);
        if (t > 0) { // where the last low band was
          std::copy_n(shape, rank, extent);
          for (int64_t i = 0; i < here; ++i)
            extent[steps[i].axis] = steps[i].high;
          corner(c, c, rank, extent, inside, inside, t, stream);
        }
      }
    }
    if (again) {
      std::copy_n(filters + 2 * taps, 2 * taps, bank.f);
      if (rest) {
        std::vector<Step> back(steps + here, steps + count);
        std::reverse(back.begin(), back.end());
        if (!wrong)
          wrong = mrlang_cuda_wavelet(c, rank, inside, back.data(), rest, filters + 2 * taps, taps,
                                      modes[1], queue);
      }
      for (int k = levels - 1; k >= 0; --k)
        run(k, true);
    }
  });
  if (!known)
    return 2;
  return cudaGetLastError() == cudaSuccess && !wrong ? 0 : 1;
}

} // namespace

/// The transforms of a proximal step: `there`, the image, on a grid turned by
/// `shift`, to its bands, shrunk by t; `again` back.  The levels along one axis go
/// in place, by the function above.  The others work in `room`, an array as large as
/// the finest low band, or in the image, which is not kept then.  Returns 1 for an error, 2 for a transform that is not done here.
extern "C" __attribute__((visibility("default"))) int
mrlang_cuda_wavelet_levels(void *image, void *coefficients, int rank, const int64_t *shape,
                           const int64_t *whole, const int64_t *shift, const Step *steps,
                           int64_t count, const float *filters, int taps, const int *modes,
                           float t, int there, int again, void *room, void *queue) {
  return levels_in_one_pass(image, coefficients, rank, shape, whole, shift, steps, count, filters,
                            taps, modes, t, there, again, room, queue, false);
}

/// The same for the transform that the compiler's steps make (`mri.dwt`): periodic, and
/// entry j of a band is the sum of f[L - 1 - k] x[2 j + k], k < L.
extern "C" __attribute__((visibility("default"))) int
mrlang_cuda_wavelet_aligned(void *image, void *coefficients, int rank, const int64_t *shape,
                            const int64_t *whole, const int64_t *, const Step *steps,
                            int64_t count, const float *filters, int taps, const int *modes,
                            float t, int there, int again, void *room, void *queue) {
  return levels_in_one_pass(image, coefficients, rank, shape, whole, nullptr, steps, count, filters,
                            taps, modes, t, there, again, room, queue, true);
}
