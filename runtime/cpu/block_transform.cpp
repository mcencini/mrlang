// Soft thresholding of transformed image blocks on the CPU: see ../block_transform.h.

#include "on_blocks.h"

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_block_transform;

namespace {

/// Lines of a few voxels do not fill a register, so blocks lie side by side, up to this many
/// bytes, which stay in the cache of a core.
constexpr int64_t HELD = 2 << 20;

/// Returns the derivative for the threshold, times `along`.
double every_block(const Problem &p, const float *const *matrices, int threads) {
  const int64_t held = (p.along ? 2 : 1) * p.joint * p.voxels * LANES * int64_t(sizeof(cx));
  return on_blocks(p, threads, held <= HELD, [&](Steps &steps) {
    int stride = int(p.voxels), first = 0;
    for (int d = 0; d < p.image.count; ++d) {
      stride /= p.side[d];
      const int one = steps.turn(matrices[d], p.side[d], stride);
      first = d ? first : one;
    }
    steps.soften(p.t);
    for (int d = 0; d < p.image.count; ++d)
      steps.turn_back(first + d);
  });
}

double step(const Problem &p, const float *const *matrices, void *room, int threads) {
  double slope = 0.;
  if (!everywhere(p)) {
    in_order(p, [&](const Problem &q) { slope += every_block(q, matrices, threads); });
    return slope;
  }
  const int64_t size = entries(p);
  cx *const sum = static_cast<cx *>(room), *const x = p.along ? p.along : p.data;
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    sum[i] = cx{0.f, 0.f};
  every_grid(p, sum,
             [&](const Problem &q) { slope += q.part * every_block(q, matrices, threads); });
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    x[i] = sum[i];
  return slope;
}

} // namespace

// Numbers that `room` below must hold, also for the derivative; -1: not a case for it.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_block_transform_room(int rank, const int64_t *axes,
                                                                 int) {
  Problem p;
  const float *matrices[MAX_AXES];
  if (describe(p, nullptr, rank, axes, 0.f, matrices))
    return -1;
  return everywhere(p) ? entries(p) : 0;
}

// `room`: only for a mean over every grid.
extern "C" MRLANG_EXPORT const char *mrlang_cpu_block_transform(void *data, int rank,
                                                                const int64_t *axes, float t,
                                                                void *room, int threads) {
  Problem p;
  const float *matrices[MAX_AXES];
  if (const char *why = describe(p, data, rank, axes, t, matrices))
    return why;
  step(p, matrices, room, threads);
  return nullptr;
}

// The derivative of the above at `data`, which is kept: along `g`, a second array like
// it, which it replaces.  Where blocks go on at the image's beginning it is the transpose
// of the derivative.  `slope`: Re <g, the derivative for t>.
extern "C" MRLANG_EXPORT const char *
mrlang_cpu_block_transform_derivative(void *data, int rank, const int64_t *axes, float t, void *g,
                                      double *slope, void *room, int threads) {
  Problem p;
  const float *matrices[MAX_AXES];
  if (const char *why = describe(p, data, rank, axes, t, matrices))
    return why;
  p.along = static_cast<cx *>(g);
  const double found = step(p, matrices, room, threads);
  if (slope)
    *slope = found;
  return nullptr;
}
