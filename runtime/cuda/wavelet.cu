// Wavelet transforms of any size on NVIDIA cards: see ../wavelet.h.
//
// One thread block per line, which it copies to shared memory: nothing is
// allocated on the card.  The launches go to the caller's stream, in the CUDA
// context of the calling thread (PyTorch's).

#include <cuda_runtime.h>

#include <type_traits>

#include "../wavelet.h"

#include <algorithm>

using namespace mrlang_wavelet;

extern __shared__ cx scratch[];

template <int TAPS>
__global__ void k_step(cx *data, int rank, Step s, Step stride, Bank bank, int mode,
                       int64_t count) {
  const Threads team;
  const int n = int(s.n), m = band(n, TAPS, mode);
  const int64_t by = stride.extent[s.axis];
  for (int64_t b = blockIdx.x; b < count; b += gridDim.x) {
    cx *const at = data + line(s, rank, stride.extent, b);
    if (mode & SYNTHESIS) {
      cx *const low = scratch, *const high = scratch + m;
      team.each(m, [&](int j) {
        low[j] = at[j * by];
        high[j] = at[(s.high + j) * by];
      });
      team.sync();
      synthesis<TAPS>(team, low, high, n, bank, mode, [&](int i, cx a) { at[i * by] = a; });
    } else {
      cx *const x = scratch + TAPS;
      team.each(n, [&](int i) { x[i] = at[i * by]; });
      team.sync();
      analysis<TAPS>(team, x, n, bank, mode, [&](int j, cx a, cx c) {
        at[j * by] = a;
        at[(s.high + j) * by] = c;
      });
      // The gap between the bands.
      team.each(int(s.high) - m, [&](int j) { at[(m + j) * by] = cx{0.f, 0.f}; });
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
      const unsigned grid = unsigned(std::min<int64_t>(all_lines, 65535));
      k_step<decltype(TAPS)::value><<<grid, threads, (s.n + 2 * MAX_TAPS) * sizeof(cx),
                                     static_cast<cudaStream_t>(stream)>>>(
          static_cast<cx *>(data), rank, s, strides, bank, mode, all_lines);
    }
  });
  if (!known)
    return "no code for this filter length";
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
