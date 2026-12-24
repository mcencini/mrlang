// A model's derivative seen by unknown coils, on the host: see ../series.h.

#include "../series.h"

#include <algorithm>

using namespace mrlang_series;

namespace {

constexpr int N = 256; // voxels at a time

template <class W> void run(const Problem &p, const cx *in, cx *out) {
  // By voxels and not by images, as what is gathered is a sum over those.
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < (p.voxels + N - 1) / N; ++b) {
    const int n = int(std::min<int64_t>(N, p.voxels - b * N));
    for (int64_t t = 0; t < p.frames; ++t)
      p.gather ? gather<N, W>(p, in, out, t, b * N, n) : images<N, W>(p, in, out, t, b * N, n);
  }
}

} // namespace

// The arrays twice, as a compiled kernel takes them: a step of a solver.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_series(const cx *in, const cx *, cx *out, cx *, const Problem *p) {
  p->real ? run<Half>(*p, in, out) : run<cx>(*p, in, out);
  return 0;
}
