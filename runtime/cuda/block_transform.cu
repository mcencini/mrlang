// Soft thresholding of transformed image blocks on NVIDIA cards: see
// ../block_transform.h.
//
// One thread block per image block, which is in shared memory: nothing is allocated on
// the card.  The launch goes to the caller's stream, in the CUDA context of the calling
// thread (PyTorch's).

#include <cuda_runtime.h>

#include "../block_transform.h"

#include <algorithm>

using namespace mrlang_block_transform;

extern __shared__ int64_t scratch[];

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

size_t bytes(const Problem &p, int64_t held) {
  const size_t n = p.voxels, fields = p.along ? 2 : 1;
  const size_t sums = p.joint > 1 ? fields * n : 0;
  return held * fields * n * sizeof(cx) + (sums + numbers(p)) * sizeof(float);
}

/// Joint entries that a thread block holds: all, one, or 0 where not one fits.
int held_at_once(const Problem &p) {
  return bytes(p, p.joint) <= SHARED ? int(p.joint) : bytes(p, 1) <= SHARED ? 1 : 0;
}

unsigned blocks(int64_t n) { return unsigned(std::min<int64_t>(n, 65535)); }

} // namespace

struct Block {
  using T = float;
  const Problem &p;
  cx *C;
  float *norm, *cross, *matrices;
  const int64_t *start;
  int64_t at;

  __device__ __forceinline__ void take(const Threads &team, int field, int j, cx *to) const {
    const cx *const from = (field ? p.along : p.data) + at + place(p.joints, j);
    team.each(int(p.voxels), [&](int v) {
      to[v] = field && !inside(p, start, v) ? cx{0.f, 0.f} : from[voxel(p, start, v)];
    });
    team.sync();
  }

  /// Every thread has one entry of a line in a register while the line is replaced.
  __device__ __forceinline__ void turn(const Threads &team, cx *A, int axis, bool back) const {
    const float *M = matrices;
    for (int d = 0; d < axis; ++d)
      M += p.side[d] * p.side[d];
    int stride = 1;
    for (int d = p.image.count - 1; d > axis; --d)
      stride *= p.side[d];
    const int side = p.side[axis], lines = int(p.voxels) / side, at_once = blockDim.x / side;
    const int mine = threadIdx.x / side, i = threadIdx.x % side;
    for (int first = 0; first < lines; first += at_once) {
      const int l = first + mine;
      const bool works = mine < at_once && l < lines;
      cx *const line = A + l / stride * stride * side + l % stride;
      cx sum{0.f, 0.f};
      if (works)
        for (int j = 0; j < side; ++j)
          sum = sum + M[back ? j * side + i : i * side + j] * line[j * stride];
      team.sync();
      if (works)
        line[i * stride] = sum;
      team.sync();
    }
  }

  __device__ __forceinline__ void give(const Threads &team, int j, const cx *from) const {
    const int64_t apart = at + place(p.joints, j);
    team.each(int(p.voxels), [&](int v) {
      if (inside(p, start, v))
        deliver(p, p.data + apart + voxel(p, start, v), from[v]);
    });
    team.sync();
    if (!p.along || !p.extended || !start)
      return;
    // What the derivative adds to entries that other blocks give, which ran before.
    team.each(int(p.voxels), [&](int v) {
      if (inside(p, start, v))
        return;
      cx &to = p.along[apart + voxel(p, start, v)];
      atomicAdd(&to.x, from[v].x);
      atomicAdd(&to.y, from[v].y);
    });
    team.sync();
  }
};

__global__ void k_block_transform(Problem p, Bases bases, int count, int held, double *total) {
  const Threads team;
  const int n = int(p.voxels), fields = p.along ? 2 : 1;
  cx *const C = reinterpret_cast<cx *>(scratch);
  float *const norm = reinterpret_cast<float *>(C + int64_t(held) * fields * n);
  float *const cross = norm + (p.along ? n : 0);
  float *const matrices = p.joint > 1 ? cross + n : norm;
  team.each(count, [&](int i) { matrices[i] = bases.f[i]; });
  team.sync();
  double slope = 0.;
  for (int64_t b = blockIdx.x; b < p.blocks; b += gridDim.x) {
    int64_t corner_[MAX_AXES], at;
    const int64_t *start = corner(p, b, at, corner_) ? corner_ : nullptr;
    Block block{p, C, norm, cross, matrices, start, at};
    shrink(team, p, block, held, [&](float part) { slope += part; });
  }
  if (total) { // null where the weight is not learned
    slope *= p.sum ? p.part : 1.f;
    for (int apart = 16; apart; apart /= 2)
      slope += __shfl_xor_sync(~0u, slope, apart);
    if (threadIdx.x % 32 == 0 && slope != 0.)
      atomicAdd(total, slope);
  }
}

namespace {

const char *step(const Problem &p, const float *matrices, void *room, double *slope,
                 cudaStream_t stream) {
  const int count = numbers(p), held = held_at_once(p);
  if (count > NUMBERS || !held)
    return "the blocks are too large for a card's shared memory";
  if (!p.blocks)
    return nullptr;
  Bases bases{};
  std::copy_n(matrices, count, bases.f);
  const auto run = [&](const Problem &q) {
    k_block_transform<<<blocks(q.blocks), THREADS, bytes(q, held), stream>>>(q, bases, count, held,
                                                                             slope);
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
  if (numbers(p) > NUMBERS || !held_at_once(p))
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
