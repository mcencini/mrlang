// Soft thresholding of transformed image blocks on the CPU: see ../block_transform.h.
//
// As many blocks as a vector register has lanes are done side by side, and groups of
// them are shared among PyTorch's OpenMP threads, as in low_rank.cpp.

#include "../block_transform.h"

#include <algorithm>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_block_transform;

namespace {

using Z = Complex<Wide>;

/// A thread holds all joint entries of its blocks up to this many bytes, which stay in the
/// cache of a core.
constexpr int64_t HELD = 512 << 10;

int held_at_once(const Problem &p) {
  const int64_t one = (p.along ? 2 : 1) * p.voxels * sizeof(Z);
  return p.joint * one <= HELD ? static_cast<int>(p.joint) : 1;
}

struct Group {
  using T = Wide;
  const Problem &p;
  const float *const *matrices;
  const int n;
  std::vector<Z> room;
  std::vector<Wide> sums;
  Z *C;
  Wide *norm, *cross;
  std::vector<int64_t> within, edge; // offsets in a block; of those over an edge
  std::vector<char> mine_;
  const int64_t *offsets[LANES];
  const char *mine[LANES]; // null: the block gives every voxel
  cx *base[LANES];
  int lanes = 0;

  Group(const Problem &p, const float *const *matrices, int held)
      : p(p), matrices(matrices), n(static_cast<int>(p.voxels)),
        room((p.along ? 2 : 1) * held * p.voxels), sums(p.joint > 1 ? 2 * p.voxels : 0),
        C(room.data()), norm(sums.data()), cross(norm + n), within(n), edge(LANES * p.voxels),
        mine_(p.extended ? LANES * p.voxels : 0) {
    for (int v = 0; v < n; ++v)
      within[v] = voxel(p, nullptr, v);
  }

  void blocks(int64_t from, int64_t to) {
    lanes = static_cast<int>(to - from);
    for (int w = 0; w < lanes; ++w) {
      int64_t start[MAX_AXES], at;
      const bool around = corner(p, from + w, at, start);
      base[w] = p.data + at;
      offsets[w] = within.data();
      mine[w] = nullptr;
      if (!around)
        continue;
      int64_t *const own = edge.data() + int64_t(w) * n;
      for (int v = 0; v < n; ++v)
        own[v] = voxel(p, start, v);
      offsets[w] = own;
      if (p.extended) {
        char *const which = mine_.data() + int64_t(w) * n;
        for (int v = 0; v < n; ++v)
          which[v] = inside(p, start, v);
        mine[w] = which;
      }
    }
  }

  void take(Alone, int field, int j, Z *to) const {
    if (lanes < LANES)
      std::fill_n(to, n, Z{});
    const int64_t apart = place(p.joints, j) + (field ? p.along - p.data : 0);
    for (int w = 0; w < lanes; ++w) {
      const cx *const from = base[w] + apart;
      const int64_t *const at = offsets[w];
      float *const into = reinterpret_cast<float *>(to) + w;
      for (int v = 0; v < n; ++v) {
        const cx a = from[at[v]];
        into[2 * LANES * v] = a.x;
        into[2 * LANES * v + LANES] = a.y;
      }
      if (field && mine[w])
        for (int v = 0; v < n; ++v)
          if (!mine[w][v])
            into[2 * LANES * v] = into[2 * LANES * v + LANES] = 0.f;
    }
  }

  template <int SIDE> static void lines(Z *A, int count, int stride, int some, const float *M) {
    const int side = SIDE ? SIDE : some;
    for (int outer = 0; outer < count; outer += side * stride)
      for (int inner = 0; inner < stride; ++inner) {
        Z *const line = A + outer + inner;
        Z in[SIDE ? SIDE : MAX_SIDE];
        for (int i = 0; i < side; ++i)
          in[i] = line[i * stride];
        for (int i = 0; i < side; ++i) {
          Wide x{}, y{};
          for (int j = 0; j < side; ++j) {
            x += M[i * side + j] * in[j].x;
            y += M[i * side + j] * in[j].y;
          }
          line[i * stride] = {x, y};
        }
      }
  }

  void turn(Alone, Z *A, int axis, bool back) const {
    int stride = 1;
    for (int d = p.image.count - 1; d > axis; --d)
      stride *= p.side[d];
    const int side = p.side[axis];
    const float *M = matrices[axis];
    float across[MAX_SIDE * MAX_SIDE];
    if (back) {
      for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j)
          across[i * side + j] = M[j * side + i];
      M = across;
    }
    if (side == 8)
      lines<8>(A, n, stride, side, M);
    else if (side == 4)
      lines<4>(A, n, stride, side, M);
    else
      lines<0>(A, n, stride, side, M);
  }

  void give(Alone, int j, const Z *from) const {
    const int64_t apart = place(p.joints, j);
    for (int w = 0; w < lanes; ++w) {
      cx *const to = base[w] + apart;
      const int64_t *const at = offsets[w];
      const float *const out = reinterpret_cast<const float *>(from) + w;
      const auto value = [&](int v) { return cx{out[2 * LANES * v], out[2 * LANES * v + LANES]}; };
      if (!mine[w]) {
        for (int v = 0; v < n; ++v)
          deliver(p, to + at[v], value(v));
        continue;
      }
      for (int v = 0; v < n; ++v)
        if (mine[w][v])
          deliver(p, to + at[v], value(v));
      // What the derivative adds to entries that other blocks give, which ran before.
      for (int v = 0; v < n && p.along; ++v)
        if (!mine[w][v]) {
          cx &other = p.along[to + at[v] - p.data];
          other = other + value(v);
        }
    }
  }
};

/// Returns the derivative for the threshold, times `along`.
double every_block(const Problem &p, const float *const *matrices, int threads) {
  double slope = 0.;
#pragma omp parallel num_threads(threads) reduction(+ : slope)
  {
    const int held = held_at_once(p);
    Group g(p, matrices, held);
#pragma omp for schedule(static)
    for (int64_t b = 0; b < p.blocks; b += LANES) {
      g.blocks(b, std::min<int64_t>(b + LANES, p.blocks));
      Wide sum{};
      shrink(Alone{}, p, g, held, [&](Wide part) { sum += part; });
      for (int w = 0; w < g.lanes; ++w)
        slope += sum[w];
    }
  }
  return slope;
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
