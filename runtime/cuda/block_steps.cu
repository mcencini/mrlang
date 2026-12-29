// Lists of steps on image blocks on NVIDIA cards: see ../block_steps.h.  The
// launch goes to the caller's stream, in the CUDA context of the calling thread
// (PyTorch's).

#include <cuda_runtime.h>

#include "on_blocks.h"

#include <algorithm>

using mrlang_block_steps::describe;
using mrlang_block_steps::Row;
using mrlang_block_steps::stride;
using Table = mrlang_block_steps::List;

namespace {

constexpr int THREADS = 128;
constexpr int NUMBERS =
    512; // of all matrices: they are an argument of the kernel
constexpr size_t SHARED = 47 * 1024;

/// The matrices and functions, one behind the other.
struct Bases {
  float f[NUMBERS];
};

List steps(const Problem &p, const Table &list) {
  List a(1, int(p.joint), int(p.voxels));
  for (int i = 0; i < list.count; ++i) {
    const Row &r = list.rows[i];
    if (r.what == Row::TURN)
      a.turn(p.side[r.axis], stride(p, r.axis), r.matrix, r.back);
    else if (r.what == Row::SOFTEN)
      a.soften(p.t, r.per, r.together, r.shape);
    else
      a.lower(true, p.t, 0, r.per, r.shape);
  }
  return a;
}

/// Whether it takes more than turns and sizes that are lowered.
bool general(const Table &list) {
  return list.any(Row::LOWER) || list.shaped();
}

/// A derivative takes the steps in the opposite order, unless that is the same.
int kind(const Problem &p, const Table &list) {
  return !p.along ? STEP : list.mirrored && !general(list) ? ALONG : BACK;
}

Shared shared(const Problem &p, const Table &list, List &a) {
  const int own = Blocks<true>::own(int(p.joint));
  return Shared(a, kind(p, list), own, THREADS, SHARED, SHARED, list.numbers);
}

} // namespace

/// `DOES`: what the steps do, for which there is code.
template <int KIND, int DOES>
__global__ void k_block_steps(Problem p, List a, Shared s, Bases bases,
                              int count, double *total) {
  const Threads team;
  double slope[List::SLOPES] = {};
  Blocks<true> blocks(p, false);
  const Steps<KIND, DOES, Blocks<true>> steps(a, s, blocks, slope);
  float *const matrices = Shared::there<float>(s.matrices);
  team.each(count, [&](int i) { matrices[i] = bases.f[i]; });
  SHARE_STEPS(a, s);
  for (int64_t b = blockIdx.x; b < p.blocks; b += gridDim.x) {
    blocks.take(b);
    steps.run();
  }
  if (KIND != STEP && total) // null where the weight is not learned
    collect(total, slope[0] * (p.sum ? p.part : 1.f));
}

namespace {

const char *step(const Problem &p, const Table &list, void *room, double *slope,
                 cudaStream_t stream) {
  List a = steps(p, list);
  const Shared s = shared(p, list, a);
  if (list.numbers > NUMBERS || !s.wide)
    return "the blocks are too large for a card's shared memory";
  if (!p.blocks)
    return nullptr;
  Bases bases{};
  std::copy_n(list.matrices, list.numbers, bases.f);
  constexpr int NONE_LOWERED = TURN | SOFTEN,
                ALL = TURN | SOFTEN | LOWER | SHAPED;
  const bool all = general(list);
  const int how = kind(p, list);
  const auto run = [&](const Problem &q) {
    const unsigned many = blocks(q.blocks);
    const int n = list.numbers;
    if (how == STEP && !all)
      k_block_steps<STEP, NONE_LOWERED>
          <<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, n, slope);
    else if (how == ALONG)
      k_block_steps<ALONG, NONE_LOWERED>
          <<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, n, slope);
    else if (!all)
      k_block_steps<BACK, NONE_LOWERED>
          <<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, n, slope);
    else if (how == STEP)
      k_block_steps<STEP, ALL>
          <<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, n, slope);
    else
      k_block_steps<BACK, ALL>
          <<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, n, slope);
  };
  if (everywhere(p)) {
    const size_t size = entries(p) * sizeof(cx);
    cudaMemsetAsync(room, 0, size, stream);
    every_grid(p, static_cast<cx *>(room), run);
    cudaMemcpyAsync(p.along ? p.along : p.data, room, size,
                    cudaMemcpyDeviceToDevice, stream);
  } else
    in_order(p, run);
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

} // namespace

// Numbers that `room` below must hold, also for the derivative; -1: not a case
// for it.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_block_steps_room(int rank, const int64_t *axes, int derivative) {
  Problem p;
  Table list;
  if (describe(p, list, nullptr, rank, axes, 0.f))
    return -1;
  cx some;
  p.along = derivative ? &some : nullptr;
  List a = steps(p, list);
  if (list.numbers > NUMBERS || !shared(p, list, a).wide)
    return -1;
  return everywhere(p) ? entries(p) : 0;
}

// `room`: only for a mean over every grid.
extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_block_steps(void *data, int rank, const int64_t *axes, float t,
                        void *room, void *queue) {
  Problem p;
  Table list;
  if (const char *why = describe(p, list, data, rank, axes, t))
    return why;
  return step(p, list, room, nullptr, static_cast<cudaStream_t>(queue));
}

// The derivative of the above at `data`, which is kept: along `g`, a second
// array like it, which it replaces.  Where blocks go on at the image's
// beginning it is the transpose of the derivative.  `slope`, a number on the
// card or null: plus Re <g, the derivative for t>.
extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_block_steps_derivative(void *data, int rank, const int64_t *axes,
                                   float t, void *g, double *slope, void *room,
                                   void *queue) {
  Problem p;
  Table list;
  if (const char *why = describe(p, list, data, rank, axes, t))
    return why;
  p.along = static_cast<cx *>(g);
  return step(p, list, room, slope, static_cast<cudaStream_t>(queue));
}
