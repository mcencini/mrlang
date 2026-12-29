// Several passes of common/differences.h in one sweep through memory, see `Swept` there.
//
// A block of threads has WIDE x HIGH entries of a plane and goes from plane to plane, LONG of
// them.  What the updates make for the lift lies in shared memory for two planes, so the lift
// follows a plane behind, and every array is read once and written once.
//
// All of it happens where the arrays lie.  An update reads its neighbours before it, and those
// may be of a block that has written them already: so the first entries of each block along an
// axis are updated by a short launch before the sweep.  They are also all that the lift reads of
// the blocks behind it, from the array that has the extrapolated image anyway.

#ifndef MRLANG_CUDA_SWEPT_CUH
#define MRLANG_CUDA_SWEPT_CUH

#include <cuda_runtime.h>

#include "../common/differences.h"

namespace {
namespace mrlang_swept {

using namespace mrlang_solvers;

constexpr int WIDE = 64, HIGH = 8, LONG = 32; // a block of threads, and its way
constexpr int EDGE = 256;                     // threads of a block at the edges

MRLANG_HD int64_t parts(int64_t n, int64_t size) { return (n + size - 1) / size; }

/// Volumes without gaps, one behind the other, of fewer than 2^32 entries.
inline bool fits(const Grid &grid, int64_t n) {
  const int64_t Y = grid.size[1], X = grid.size[2];
  return grid.rank == 3 && grid.stride[2] == 1 && grid.stride[1] == X &&
         grid.stride[0] == Y * X && n % (grid.size[0] * Y * X) == 0 && n < int64_t(1) << 32;
}

/// The first planes, rows and columns of all blocks in a volume, each entry once.
struct Edges {
  int64_t planes, rows, plane, rest; // entries that begin a block; of a plane; of another one
  int Z, Y, X, across;
  MRLANG_HD Edges(const Grid &grid)
      : Z(int(grid.size[0])), Y(int(grid.size[1])), X(int(grid.size[2])) {
    across = int(parts(X, WIDE));
    plane = int64_t(Y) * X;
    planes = parts(Z, LONG) * plane;
    rows = parts(Y, HIGH) * X;
    rest = rows + (Y - parts(Y, HIGH)) * across;
  }
  MRLANG_HD int64_t count() const { return planes + (Z - parts(Z, LONG)) * rest; }
  /// The k-th number that is no multiple of `size`
  static MRLANG_HD int other(int k, int size) { return k + k / (size - 1) + 1; }
  MRLANG_HD void operator()(int64_t i, int *at) const {
    if (i < planes) {
      const int in = int(i % plane);
      at[0] = int(i / plane) * LONG, at[1] = in / X, at[2] = in % X;
      return;
    }
    i -= planes;
    const int in = int(i % rest);
    at[0] = other(int(i / rest), LONG);
    if (in < rows) {
      at[1] = in / X * HIGH, at[2] = in % X;
      return;
    }
    const int k = in - int(rows);
    at[1] = other(k / across, HIGH), at[2] = k % across * WIDE;
  }
};

template <class P> __global__ void k_edges(P pass, Grid grid, int64_t n) {
  const Edges edges(grid);
  const int64_t volume = edges.Z * edges.plane, each = edges.count(), all = n / volume * each;
  for (int64_t e = threadIdx.x + int64_t(EDGE) * blockIdx.x; e < all;
       e += int64_t(EDGE) * gridDim.x) {
    int at[3];
    edges(e % each, at);
    Near<3> near;
    MRLANG_UNROLL
    for (int k = 0; k < 3; ++k)
      near.set(k, at[k], grid);
    pass.edge(e / each * volume + at[0] * edges.plane + int64_t(at[1]) * edges.X + at[2], near);
  }
}

template <class P>
__global__ __launch_bounds__(WIDE * HIGH) void k_swept(P pass, Grid grid) {
  constexpr int PITCH = WIDE + 1, SPAN = PITCH * (HIGH + 1); // with a row and a column more
  __shared__ cx window[2][P::MADE * SPAN];
  const int Z = int(grid.size[0]), Y = int(grid.size[1]), X = int(grid.size[2]);
  const int across = int(parts(X, WIDE)), down = int(parts(Y, HIGH)), deep = int(parts(Z, LONG));
  const int tx = threadIdx.x % WIDE, ty = threadIdx.x / WIDE, block = blockIdx.x;
  const int x = block % across * WIDE + tx, y = block / across % down * HIGH + ty;
  const int first = block / (across * down) % deep * LONG, count = min(LONG, Z - first);
  const int64_t plane = grid.stride[0], own = int64_t(y) * X + x;
  const int64_t volume = block / (across * down * deep) * (Z * plane);
  const bool mine = y < Y && x < X;
  const int at = ty * PITCH + tx;

  Within<3> near;
  Between<3> beside;
  MRLANG_UNROLL
  for (int k = 0; k < 3; ++k) {
    near.scale[k] = beside.scale[k] = real(grid.scale[k]);
    near.stride[k] = grid.stride[k];
  }
  beside.ahead[0] = 0; // that one is in the other plane
  beside.ahead[1] = (y + 1 < Y ? 1 : HIGH - ty) * PITCH;
  beside.ahead[2] = x + 1 < X ? 1 : WIDE - tx;
  // The first row and the first column of the blocks behind this one
  const int64_t below = int64_t(y + HIGH < Y ? y + HIGH : 0) * X + x;
  const int64_t right = int64_t(y) * X + (x + WIDE < X ? x + WIDE : 0);

  typename P::Duals here;
  for (int step = 0; step <= count; ++step) {
    cx *const now = window[step & 1];
    const int64_t from = volume + (first + step < Z ? first + step : 0) * plane;
    typename P::Duals next;
    if (mine) {
      cx made[P::MADE];
      auto put = [&](int to) {
        MRLANG_UNROLL
        for (int m = 0; m < P::MADE; ++m)
          now[m * SPAN + to] = made[m];
      };
      if (step < count)
        pass.read(from + own, next);
      if (step == 0 || step == count || tx == 0 || ty == 0)
        pass.again(from + own, made);
      else
        pass.update(from + own, near, next, here, made);
      put(at);
      if (step < count && tx == 0) {
        pass.again(from + right, made);
        put(at + WIDE);
      }
      if (step < count && ty == 0) {
        pass.again(from + below, made);
        put(at + HIGH * PITCH);
      }
    }
    __syncthreads();
    if (step) {
      if (mine)
        pass.lift(volume + (first + step - 1) * plane + own, beside,
                  Planes{window[1 - (step & 1)], now}, at, SPAN, here);
      __syncthreads(); // the next plane goes where the last one was
    }
    here = next;
  }
}

template <class P> void run(const P &pass, const Grid &grid, int64_t n, cudaStream_t stream) {
  const Edges edges(grid);
  const int64_t volumes = n / (edges.Z * edges.plane);
  const int64_t few = std::min<int64_t>(parts(volumes * edges.count(), EDGE), 4096);
  k_edges<P><<<dim3(unsigned(few)), EDGE, 0, stream>>>(pass, grid, n);
  const int64_t blocks = volumes * parts(edges.Z, LONG) * parts(edges.Y, HIGH) * edges.across;
  k_swept<P><<<dim3(unsigned(blocks)), WIDE * HIGH, 0, stream>>>(pass, grid);
}

} // namespace mrlang_swept
} // namespace

#endif
