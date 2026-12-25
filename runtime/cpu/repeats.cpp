// Trains whose pulses repeat, on the host: a voxel in each lane of a register.
// See ../repeats.h.

#include "../repeats.h"

#include <algorithm>
#include <vector>

using namespace mrlang_repeats;
using mrlang::Lanes;
using mrlang::LANES;

namespace {

/// The mean over the positions stays in the cache until it is whole.
template <int D, int SAMPLES> void run(const Problem &p) {
  const int64_t batches = (p.voxels + LANES - 1) / LANES;
#pragma omp parallel
  {
    const size_t sums = p.outputs * (1 + D) * 2;
    std::vector<float> held((sums + 1) * LANES);
    const size_t start = (reinterpret_cast<size_t>(held.data()) + sizeof(Lanes) - 1) & ~(sizeof(Lanes) - 1);
    auto *mean = reinterpret_cast<Lanes(*)[1 + D][2]>(start);
#pragma omp for schedule(static)
    for (int64_t b = 0; b < batches; ++b) {
      const int64_t v = b * LANES;
      const int n = int(std::min<int64_t>(LANES, p.voxels - v));
      Lanes t1{}, t2{};
      for (int i = 0; i < LANES; ++i)
        t1[i] = p.T1[v + std::min(i, n - 1)], t2[i] = p.T2[v + std::min(i, n - 1)];
      const Voxel<Lanes, D> voxel(p, t1, t2);
      std::fill_n(&mean[0][0][0], sums, Lanes{});
      const float share = 1.0f / float(p.positions);
      for (int64_t position = 0; position < p.positions; ++position)
        voxel.template run<SAMPLES>(p.rotations + position * p.rows * 9, [&](int64_t j, const Lanes(&s)[1 + D][2]) {
          for (int64_t c = 0; c < p.columns; ++c) {
            const float *f = p.factors + 2 * (j * p.columns + c);
            const float re = share * f[0], im = share * f[1];
            auto &to = mean[p.projected ? c : p.sample_ints[3 * j + 2]];
            for (int d = 0; d <= D; ++d) {
              to[d][0] += re * s[d][0] - im * s[d][1];
              to[d][1] += re * s[d][1] + im * s[d][0];
            }
          }
        });
      Lanes scale[1 + D][2] = {};
      for (int d = 0; d < D; ++d)
        for (int i = 0; i < n; ++i) {
          const cx a = p.amplitude ? p.amplitude[v + i] : cx{1.0f, 0.0f};
          const float chain = p.chain[d * p.voxels + v + i];
          scale[1 + d][0][i] = chain * a.re, scale[1 + d][1][i] = chain * a.im;
        }
      for (int64_t o = 0; o < p.outputs; ++o)
        for (int d = 0; d <= D; ++d) {
          Lanes re = mean[o][d][0], im = mean[o][d][1];
          if (d) {
            const Lanes x = re * scale[d][0] - im * scale[d][1];
            im = im * scale[d][0] + re * scale[d][1], re = x;
          }
          cx *to = d ? p.jacobian + o * p.jacobian_row + (d - 1) * p.jacobian_column : p.signal + o * p.signal_row;
          for (int i = 0; i < n; ++i)
            to[v + i] = {re[i], im[i]};
        }
    }
  }
}

struct Host {
  const Problem &p;
  template <int D, int SAMPLES> void run() const { ::run<D, SAMPLES>(p); }
};

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_repeats(const Problem *p) {
  return dispatch(*p, Host{*p}) ? 0 : 1;
}
