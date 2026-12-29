// Lists of steps on image blocks on the CPU: see ../block_steps.h.

#include "on_blocks.h"

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using mrlang_block_steps::describe;
using mrlang_block_steps::List;
using mrlang_block_steps::Row;
using mrlang_block_steps::stride;

namespace {

/// Lines of a few voxels do not fill a register, so blocks lie side by side, up to this many
/// bytes, which stay in the cache of a core.
constexpr int64_t HELD = 2 << 20;

/// Returns the derivative for t, times `along`.
double every_block(const Problem &p, const List &list, int threads) {
  const int64_t held = (p.along ? 2 : 1) * p.joint * p.voxels * LANES * int64_t(sizeof(cx));
  const bool together = held <= HELD && !list.any(Row::LOWER);
  return on_blocks(p, threads, together, [&](Steps &steps) {
    for (int i = 0; i < list.count; ++i) {
      const Row &r = list.rows[i];
      if (r.what == Row::TURN)
        steps.turn(list.matrices + r.matrix, p.side[r.axis], stride(p, r.axis), r.back);
      else if (r.what == Row::SOFTEN)
        steps.soften(p.t, r.per, r.together, list.shape(r));
      else
        steps.lower(true, p.t, r.per, list.shape(r));
    }
  });
}

double step(const Problem &p, const List &list, void *room, int threads) {
  double slope = 0.;
  if (!everywhere(p)) {
    in_order(p, [&](const Problem &q) { slope += every_block(q, list, threads); });
    return slope;
  }
  const int64_t size = entries(p);
  cx *const sum = static_cast<cx *>(room), *const x = p.along ? p.along : p.data;
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    sum[i] = cx{0.f, 0.f};
  every_grid(p, sum,
             [&](const Problem &q) { slope += q.part * every_block(q, list, threads); });
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    x[i] = sum[i];
  return slope;
}

} // namespace

// Numbers that `room` below must hold, also for the derivative; -1: not a case for it.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_block_steps_room(int rank, const int64_t *axes,
                                                                 int) {
  Problem p;
  List list;
  if (describe(p, list, nullptr, rank, axes, 0.f))
    return -1;
  return everywhere(p) ? entries(p) : 0;
}

// `room`: only for a mean over every grid.
extern "C" MRLANG_EXPORT const char *mrlang_cpu_block_steps(void *data, int rank,
                                                                const int64_t *axes, float t,
                                                                void *room, int threads) {
  Problem p;
  List list;
  if (const char *why = describe(p, list, data, rank, axes, t))
    return why;
  step(p, list, room, threads);
  return nullptr;
}

// The derivative of the above at `data`, which is kept: along `g`, a second array like
// it, which it replaces.  Where blocks go on at the image's beginning it is the transpose
// of the derivative.  `slope`: Re <g, the derivative for t>.
extern "C" MRLANG_EXPORT const char *
mrlang_cpu_block_steps_derivative(void *data, int rank, const int64_t *axes, float t, void *g,
                                      double *slope, void *room, int threads) {
  Problem p;
  List list;
  if (const char *why = describe(p, list, data, rank, axes, t))
    return why;
  p.along = static_cast<cx *>(g);
  const double found = step(p, list, room, threads);
  if (slope)
    *slope = found;
  return nullptr;
}
