// Wavelet transforms of any size on NVIDIA cards: see ../wavelet.h.
//
// One thread block per line, or per four lines next to each other in memory,
// which it copies to shared memory: nothing is allocated on the card.  Memory
// comes in pieces of 32 bytes, four numbers; along any axis but the last, a
// block with a single line would use one of them.  The launches go to the caller's stream, in the CUDA
// context of the calling thread (PyTorch's).

#include <cuda_runtime.h>

#include <type_traits>

#include "levels.cuh"

#include <algorithm>
#include <vector>

using namespace mrlang_wavelet;

/// One number of each of W lines side by side.
template <int W> struct alignas(8 * W) Side {
  cx line[W];
};
template <int W> __device__ __forceinline__ Side<W> operator+(Side<W> a, const Side<W> &b) {
  MRLANG_EACH
  for (int w = 0; w < W; ++w)
    a.line[w] = a.line[w] + b.line[w];
  return a;
}
template <int W> __device__ __forceinline__ Side<W> operator*(float f, Side<W> a) {
  MRLANG_EACH
  for (int w = 0; w < W; ++w)
    a.line[w] = f * a.line[w];
  return a;
}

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
      T a;
      MRLANG_EACH // known numbers of places: an array found at run time is in the card's memory
      for (int w = 0; w < W; ++w)
        a.line[w] = w < wide ? at[i * by + w] : cx{};
      return a;
    };
    const auto store = [&](int64_t i, const T &a) {
      MRLANG_EACH
      for (int w = 0; w < W; ++w)
        if (w < wide)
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

/// The transforms of a proximal step: `there`, the image, on a grid turned by
/// `shift`, to its bands, shrunk by t; `again` back.  The levels along one axis go
/// in place, by the function above.  The low bands between the others lie in `room`, an
/// array for all of them, or in the image, which is not kept then.  With both ways the
/// coefficients are not left in `coefficients` as a transform would leave them.
/// Returns 1 for an error, 2 for a transform that is not done here.
extern "C" __attribute__((visibility("default"))) int
mrlang_cuda_wavelet_levels(void *image, void *coefficients, int rank, const int64_t *shape,
                           const int64_t *whole, const int64_t *shift, const Step *steps,
                           int64_t count, const float *filters, int taps, const int *modes,
                           float t, int there, int again, void *room, void *queue) {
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
  Levels all;
  if (!all.take(rank, shape, whole, steps, count, taps, modes[0]))
    return 2;
  const int64_t rest = count - all.here;
  for (int k = 0; shift && k < rank; ++k) { // only what is transformed is turned
    bool found = !shift[k];
    for (int64_t i = 0; i < all.first[1]; ++i)
      found |= steps[i].axis == k;
    if (!found)
      return 2;
    all.shift[k] = shift[k];
  }
  cx *const a = static_cast<cx *>(image), *const c = static_cast<cx *>(coefficients);
  const auto stream = static_cast<cudaStream_t>(queue);
  // The bands of a whole step are nobody's but its own.
  if (!(there && again && all.place_loose(c, a)))
    all.place(c, a, static_cast<cx *>(room));
  const char *wrong = nullptr;
  Bank bank;
  const bool known = with_taps(taps, [&](auto TAPS) {
    constexpr int L = decltype(TAPS)::value;
    if (there) {
      std::copy_n(filters, 2 * taps, bank.f);
      all.template there<L>(Plain{a}, Shrunk{c, t}, Given{bank}, stream);
      if (rest) {
        wrong = mrlang_cuda_wavelet(c, rank, all.inside, steps + all.here, rest, filters, taps,
                                    modes[0], queue);
        if (t > 0) { // where the last low band was
          int64_t extent[MAX_RANK];
          std::copy_n(shape, rank, extent);
          for (int64_t i = 0; i < all.here; ++i)
            extent[steps[i].axis] = steps[i].high;
          corner(c, c, rank, extent, all.inside, all.inside, t, stream);
        }
      }
    }
    if (again) {
      std::copy_n(filters + 2 * taps, 2 * taps, bank.f);
      if (rest) {
        std::vector<Step> back(steps + all.here, steps + count);
        std::reverse(back.begin(), back.end());
        if (!wrong)
          wrong = mrlang_cuda_wavelet(c, rank, all.inside, back.data(), rest, filters + 2 * taps,
                                      taps, modes[1], queue);
      }
      all.template back<L>(Plain{c}, Plain{a}, Given{bank}, modes[1], stream);
    }
  });
  if (!known)
    return 2;
  return cudaGetLastError() == cudaSuccess && !wrong ? 0 : 1;
}
