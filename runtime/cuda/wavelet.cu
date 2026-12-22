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
      const auto launch = [&](auto W) {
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
        launch(std::integral_constant<int, 4>{});
      else
        launch(std::integral_constant<int, 1>{});
    }
  });
  if (!known)
    return "no code for this filter length";
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
