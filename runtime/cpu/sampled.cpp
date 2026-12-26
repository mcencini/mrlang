// Samples on the grid, gathered and scattered on the host: see ../sampled.h.

#include "../sampled.h"

#include <cstring>

using namespace mrlang_sampled;

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_sampled(const Problem *given) {
  const Problem p = *given;
  const int64_t E = p.frames * p.shots;
  if (!p.adjoint) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int64_t c = 0; c < p.coils; c++)
      for (int64_t e = 0; e < E; e++)
        for (int64_t x = 0; x < p.readout; x++)
          p.out[(c * E + e) * p.readout + x] = gather(p, c, e, x);
    return 0;
  }
  // The caller hands zeros (pages of them nobody has touched: a table that
  // reaches few places then touches few pages), unless it says otherwise.
  if (p.adjoint != 2)
    std::memset(static_cast<void *>(p.out), 0,
                sizeof(cx) * size_t(p.coils * p.coefficients * p.places * p.readout));
  // A coil's coefficient is one thread's, so its entries are added in the
  // order of the table, which is the order they lie in memory; the walk by
  // places (`scatter`) is for a card, where every element has its thread.
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t c = 0; c < p.coils; c++)
    for (int64_t r = 0; r < p.coefficients; r++) {
      cx *const grid = p.out + (c * p.coefficients + r) * p.places * p.readout;
      for (int64_t e = 0; e < E; e++) {
        const int64_t at = p.place[e], t = e / p.shots;
        if (at < 0)
          continue;
        cx k = {1.f, 0.f};
        if (p.weights)
          k = mulc(k, p.weights[e]);
        if (p.basis)
          k = mulc(k, p.basis[t * p.coefficients + r]);
        const cx *const from = p.in + (c * E + e) * p.readout;
        cx *const to = grid + at * p.readout;
        for (int64_t x = 0; x < p.readout; x++) {
          const cx v = mul(from[x], k);
          to[x].re += v.re;
          to[x].im += v.im;
        }
      }
    }
  return 0;
}
