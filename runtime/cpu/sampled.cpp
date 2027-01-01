// Samples on the grid, gathered and scattered on the host: see ../sampled.h.

#include "../sampled.h"
#include "../common/cost.h"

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

/// A gather or scatter within a solver's program (runtime/solvers.h). The
/// program supplies the two buffers anew each iteration. A recycled output
/// must be cleared by the scatter itself, even when the table is sparse.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_sampled_step(const cx *in, const cx *, cx *out, cx *, const Problem *given) {
  Problem p = *given;
  p.in = in;
  p.out = out;
  p.adjoint = p.adjoint != 0;
  return mrlang_cpu_sampled(&p);
}


// 0: keep the original product; 1: a dense function; 2: a packed sparse
// function and its int32 table. The budget counts the function's construction,
// including conversion to bfloat16 if requested. Do not trade a smaller
// explicit coil grid for a rank-squared persistent function.
extern "C" __attribute__((visibility("default"))) int32_t mrlang_cpu_sampled_gram_plan(
    int64_t coils, int64_t coefficients, int64_t places, int64_t readout,
    int64_t U, int64_t element, int64_t converted, int64_t copied, int64_t budget) {
  const long double pairs = mrlang::cost::triangle(coefficients);
  const long double voxels = static_cast<long double>(places) * readout;
  const long double kept = static_cast<long double>(U) * readout;
  const long double dense = pairs * voxels * (element + converted);
  const long double sparse = pairs * kept * (element + converted) +
                             sizeof(int32_t) * voxels;
  const bool compress = coefficients > 1 && kept < (int64_t(1) << 31) &&
                        sparse < dense;
  const long double peak = (compress ? sparse : dense) + copied;
  const long double cut = mrlang::cost::COMPLEX * voxels * coefficients * coils;
  if (peak > budget || peak > cut)
    return 0;
  return compress ? 2 : 1;
}

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_sampled_gram(
    const GramProblem *given) {
  const GramProblem p = *given;
  const int64_t pairs = mrlang::cost::triangle(p.coefficients);
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t pair = 0; pair < pairs; ++pair)
    for (int64_t u = 0; u < p.U; ++u)
      for (int64_t x = 0; x < p.readout; ++x) {
        if (p.wide)
          gram<int64_t>(p, pair, u, x);
        else
          gram<int32_t>(p, pair, u, x);
      }
  return 0;
}
