// Trains whose pulses repeat, on a card: see ../repeats.h.
//
// A warp has one voxel, and each of its threads one position across the slice,
// up to 32 at a time.  The mean over them is taken by the warp, so that nothing
// is added atomically and the same input gives the same bits.
//
// On the caller's stream, in the CUDA context of the calling thread
// (PyTorch's).  Nothing is allocated.

#include <cuda_runtime.h>

#include "../repeats.h"

using namespace mrlang_repeats;

constexpr int WARP = 32, COLUMNS = 8;

__device__ __forceinline__ float over_the_warp(float a) {
  for (int apart = WARP / 2; apart > 0; apart /= 2)
    a += __shfl_xor_sync(0xffffffffu, a, apart);
  return a;
}

struct Lane {
  /// The knots beside a place, which becomes the way from one to the other, and
  /// whether it was in the table.
  __device__ static float gather(const float *table, int64_t knots, float &place, float *near,
                                 float *slope0, float *far, float *slope1) {
    const float last = float(knots - 1), at = fminf(fmaxf(place, 0.0f), last);
    const float inside = place <= last ? 1.0f : 0.0f;
    const int knot = min(int(at), int(knots) - 2);
    place = at - float(knot);
    const float *from = table + 8 * knot;
    MRLANG_UNROLL
    for (int c = 0; c < 4; ++c)
      near[c] = from[c], slope0[c] = from[4 + c], far[c] = from[8 + c], slope1[c] = from[12 + c];
    return inside;
  }
};

/// The sums for every column of a basis lie in shared memory, a thread's next to those of the
/// others: how many there are is known when it runs, and an array of its own would then lie
/// in the card's memory.
template <int D, int SAMPLES, bool MAPPED> __global__ void k_repeats(Problem p, int64_t from) {
  extern __shared__ float shared[];
  const auto mean = [&](int c, int d, int part) -> float & {
    return shared[((c * (1 + D) + d) * 2 + part) * blockDim.x + threadIdx.x];
  };
  const int lane = threadIdx.x % WARP;
  const int64_t position = from + lane;
  const bool here = position < p.positions;
  const float share = here ? 1.0f / float(p.positions) : 0.0f;
  for (int64_t v = int64_t(blockIdx.x) * (blockDim.x / WARP) + threadIdx.x / WARP; v < p.voxels;
       v += int64_t(gridDim.x) * (blockDim.x / WARP)) {
    Voxel<float, D, MAPPED, Lane> voxel(p);
    float tissue[TISSUES];
    MRLANG_UNROLL
    for (int k = 0; k < TISSUES; ++k)
      tissue[k] = p.tissue[k] ? p.tissue[k][v] : k == B0 ? 0.0f : 1.0f;
    voxel.set(tissue);
    const cx a = p.amplitude ? p.amplitude[v] : cx{1.0f, 0.0f};
    const auto write = [&](int64_t o, int d, float re, float im) {
      re = over_the_warp(re), im = over_the_warp(im);
      if (lane != 0)
        return;
      cx *to = p.signal + o * p.signal_row + v;
      if (d) {
        const float chain = p.chain[(d - 1) * p.voxels + v];
        to = p.jacobian + o * p.jacobian_row + (d - 1) * p.jacobian_column + v;
        const float x = chain * (re * a.re - im * a.im);
        im = chain * (im * a.re + re * a.im), re = x;
      }
      *to = from ? cx{to->re + re, to->im + im} : cx{re, im};
    };
    if (p.projected)
      for (int c = 0; c < p.columns; ++c)
        MRLANG_UNROLL
        for (int d = 0; d <= D; ++d)
          mean(c, d, 0) = mean(c, d, 1) = 0.0f;
    const auto weighted = [&](const float *f, const float(&s)[2], float &re, float &im) {
      re = share * (f[0] * s[0] - f[1] * s[1]), im = share * (f[0] * s[1] + f[1] * s[0]);
    };
    // Samples of one output come one after the other, and leave together.
    float held[1 + D][2] = {};
    int64_t output = 0;
    const auto leave = [&] {
      MRLANG_UNROLL
      for (int d = 0; d <= D; ++d)
        write(output, d, held[d][0], held[d][1]), held[d][0] = held[d][1] = 0.0f;
    };
    voxel.template run<SAMPLES>(
        of_position(p, here ? position : 0), [&](int64_t j, const float(&s)[1 + D][2]) {
          const float *f = p.factors + 2 * j * p.columns;
          float re, im;
          if (!p.projected && p.sample_ints[3 * j + 2] != output) {
            leave();
            output = p.sample_ints[3 * j + 2];
          }
          MRLANG_UNROLL
          for (int d = 0; d <= D; ++d)
            if (p.projected) {
              for (int c = 0; c < p.columns; ++c) {
                weighted(f + 2 * c, s[d], re, im);
                mean(c, d, 0) += re, mean(c, d, 1) += im;
              }
            } else {
              weighted(f, s[d], re, im);
              held[d][0] += re, held[d][1] += im;
            }
        });
    if (!p.projected)
      leave();
    else
      for (int c = 0; c < p.columns; ++c)
        for (int d = 0; d <= D; ++d)
          write(c, d, mean(c, d, 0), mean(c, d, 1));
  }
}

struct Card {
  const Problem &p;
  cudaStream_t stream;

  template <int D, int SAMPLES, bool MAPPED> void run() const {
    const int threads = 4 * WARP;
    const int64_t want = (p.voxels + 3) / 4;
    const unsigned blocks = unsigned(want < (1 << 20) ? want : (1 << 20));
    const int64_t sums = p.projected ? p.columns * (1 + D) * 2 : 0;
    for (int64_t from = 0; from < p.positions; from += WARP)
      k_repeats<D, SAMPLES, MAPPED><<<blocks, threads, sums * threads * sizeof(float), stream>>>(p, from);
  }
};

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_repeats(const Problem *p, void *queue) {
  if (p->columns > COLUMNS || !dispatch(*p, Card{*p, static_cast<cudaStream_t>(queue)}))
    return 1;
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}
