// ../moments.h on the CPU, its places shared among PyTorch's OpenMP threads.

#include "../moments.h"

#include <algorithm>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_moments;

namespace {

constexpr int64_t BLOCK = 1024; // voxels of an output that stay in the first cache

/// add_voxel for a block, an output or a pair after the other.
void add_block(const Sums &s, int32_t way, int64_t first, float *held,
               const int64_t *stride, int32_t lane) {
  const int64_t n = std::min(BLOCK, s.voxels - first);
  const float part = float(s.more / (s.before + s.more));
  for (int i = 0; i < s.outputs; ++i) {
    const float *const v = s.v[i] + first * s.step[i] + (stride ? lane * stride[i] : 0);
    float *const d = held + i * BLOCK;
    const int64_t step = s.step[i];
    for (int64_t x = 0; x < n; ++x)
      d[x] = v[x * step];
    if (way != PRODUCTS) {
      float *const mean = s.mean + i * s.voxels + first;
      for (int64_t x = 0; x < n; ++x) {
        d[x] -= mean[x];
        mean[x] += d[x] * part;
      }
    }
  }
  const float by = way == PRODUCTS ? 1.f : float(s.before * s.more / (s.before + s.more));
  for (int p = 0; p < s.count; ++p) {
    float *const sum = s.sum + p * s.voxels + first;
    const float *const a = held + s.pairs[2 * p] * BLOCK;
    const float *const b = held + s.pairs[2 * p + 1] * BLOCK;
    for (int64_t x = 0; x < n; ++x)
      sum[x] += by * a[x] * b[x];
    if (way == MERGE)
      for (int64_t x = 0; x < n; ++x)
        sum[x] += s.other[p * s.voxels + first + x];
  }
}

} // namespace

/// back: factor_back in place of unit_draws.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_draws(const Draw *given, int32_t back,
                                                  int32_t threads) {
  if (!given || threads < 1 || !valid(*given, back))
    return 1;
  const Draw d = *given;
  const uint64_t key = key_of(d);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t place = 0; place < d.places(); ++place)
    back ? back_place(d, place) : draw_place(d, key, place);
  return 0;
}

static int64_t update(const Sums &s, int32_t way, int32_t threads,
                      const int64_t *stride, int32_t lanes) {
  for (int i = 0; i < 2 * s.count; ++i)
    if (s.pairs[i] < 0 || s.pairs[i] >= s.outputs)
      return 1;
#pragma omp parallel num_threads(threads)
  {
    alignas(64) float held[OUTPUTS * BLOCK];
#pragma omp for schedule(static)
    for (int64_t x = 0; x < s.voxels; x += BLOCK)
      for (int32_t lane = 0; lane < lanes; ++lane)
        add_block(s, way, x, held, stride, lane);
  }
  return 0;
}

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_moments(const Sums *given, int32_t way,
                                                    int32_t threads) {
  if (!given || threads < 1 || !valid(*given, way))
    return 1;
  return update(*given, way, threads, nullptr, 1);
}

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_probe_group(const Group *given, int32_t lanes,
                                                        int32_t threads) {
  if (!given || threads < 1 || !valid(*given, lanes))
    return 1;
  return update(given->sums, PRODUCTS, threads, given->stride, lanes);
}
