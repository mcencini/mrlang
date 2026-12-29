// Soft thresholding of transformed image blocks on NVIDIA cards: see
// ../block_transform.h.  The launch goes to the caller's stream, in the CUDA context of the
// calling thread (PyTorch's).

#include <cuda_runtime.h>

#include "on_blocks.h"

#include <algorithm>

using namespace mrlang_block_transform;

namespace {

constexpr int THREADS = 128;
constexpr int NUMBERS = 512; // of all matrices: they are an argument of the kernel
constexpr size_t SHARED = 47 * 1024;

/// The matrices of the blocked axes, one behind the other.
struct Bases {
  float f[NUMBERS];
};

int numbers(const Problem &p) {
  int count = 0;
  for (int d = 0; d < p.image.count; ++d)
    count += p.side[d] * p.side[d];
  return count;
}

/// The turns along all axes, the threshold, and the turns back.
List steps(const Problem &p) {
  List a(1, int(p.joint), int(p.voxels));
  for (int back = 0; back < 2; ++back) {
    int stride = int(p.voxels), matrix = 0;
    for (int d = 0; d < p.image.count; ++d) {
      stride /= p.side[d];
      a.turn(p.side[d], stride, matrix, back);
      matrix += p.side[d] * p.side[d];
    }
    if (!back)
      a.soften(p.t);
  }
  return a;
}

Shared shared(const Problem &p, List &a) {
  const int own = Blocks<true>::own(int(p.joint));
  return Shared(a, p.along ? ALONG : STEP, own, THREADS, SHARED, SHARED, numbers(p));
}

} // namespace

template <int KIND>
__global__ void k_block_transform(Problem p, List a, Shared s, Bases bases, int count,
                                  double *total) {
  const Threads team;
  double slope[List::SLOPES] = {};
  Blocks<true> blocks(p, false);
  const Steps<KIND, TURN | SOFTEN, Blocks<true>> steps(a, s, blocks, slope);
  float *const matrices = reinterpret_cast<float *>(s.base() + s.matrices);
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

const char *step(const Problem &p, const float *matrices, void *room, double *slope,
                 cudaStream_t stream) {
  const int count = numbers(p);
  List a = steps(p);
  const Shared s = shared(p, a);
  if (count > NUMBERS || !s.wide)
    return "the blocks are too large for a card's shared memory";
  if (!p.blocks)
    return nullptr;
  Bases bases{};
  std::copy_n(matrices, count, bases.f);
  const auto run = [&](const Problem &q) {
    const unsigned many = blocks(q.blocks);
    if (q.along)
      k_block_transform<ALONG><<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, count, slope);
    else
      k_block_transform<STEP><<<many, THREADS, s.bytes, stream>>>(q, a, s, bases, count, slope);
  };
  if (everywhere(p)) {
    const size_t size = entries(p) * sizeof(cx);
    cudaMemsetAsync(room, 0, size, stream);
    every_grid(p, static_cast<cx *>(room), run);
    cudaMemcpyAsync(p.along ? p.along : p.data, room, size, cudaMemcpyDeviceToDevice, stream);
  } else
    in_order(p, run);
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

} // namespace

// Numbers that `room` below must hold, also for the derivative; -1: not a case for it.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_block_transform_room(int rank, const int64_t *axes, int derivative) {
  Problem p;
  const float *matrices[MAX_AXES];
  if (describe(p, nullptr, rank, axes, 0.f, matrices))
    return -1;
  cx some;
  p.along = derivative ? &some : nullptr;
  List a = steps(p);
  if (numbers(p) > NUMBERS || !shared(p, a).wide)
    return -1;
  return everywhere(p) ? entries(p) : 0;
}

// `room`: only for a mean over every grid.
extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_block_transform(void *data, int rank, const int64_t *axes, float t, void *room,
                            void *queue) {
  Problem p;
  const float *matrices[MAX_AXES];
  if (const char *why = describe(p, data, rank, axes, t, matrices))
    return why;
  return step(p, matrices[0], room, nullptr, static_cast<cudaStream_t>(queue));
}

// The derivative of the above at `data`, which is kept: along `g`, a second array like
// it, which it replaces.  Where blocks go on at the image's beginning it is the transpose
// of the derivative.  `slope`, a number on the card or null: plus Re <g, the derivative
// for t>.
extern "C" __attribute__((visibility("default"))) const char *
mrlang_cuda_block_transform_derivative(void *data, int rank, const int64_t *axes, float t, void *g,
                                       double *slope, void *room, void *queue) {
  Problem p;
  const float *matrices[MAX_AXES];
  if (const char *why = describe(p, data, rank, axes, t, matrices))
    return why;
  p.along = static_cast<cx *>(g);
  return step(p, matrices[0], room, slope, static_cast<cudaStream_t>(queue));
}
