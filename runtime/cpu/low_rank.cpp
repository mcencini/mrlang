// Singular-value shrinkage of image blocks on the CPU: see ../low_rank.h.
//
// As many blocks as a vector register has lanes are done side by side.
// Groups of them are shared among PyTorch's OpenMP threads (the library is
// linked without an OpenMP runtime, as the NUFFT module is).

#include "../low_rank.h"

#include <algorithm>
#include <new>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_low_rank;

namespace {

using Z = Complex<Wide>;

/// Columns of the matrices held at once: all of a group's blocks together
/// would not stay in the cache.
constexpr int64_t COLUMNS = 32;
/// Sums taken at once, so that additions need not wait for one another.
constexpr int SUMS = 4;

struct Group {
  const Problem &p;
  const int k, n;
  const int64_t l;
  std::vector<int64_t> near_, far_, edge; // offsets in a block; of those over an edge
  cx *base[LANES];
  const int64_t *rows[LANES], *columns[LANES];
  int lanes = 0;
  Z *A; // k x COLUMNS

  Group(const Problem &p, Z *A)
      : p(p), k(p.k), n((k + 1) & ~1), l(p.by_joint ? p.voxels : p.joint), near_(k), far_(l),
        edge(LANES * (k + l)), A(A) {
    offsets(nullptr, near_.data(), far_.data());
  }

  void offsets(const int64_t *start, int64_t *rows, int64_t *columns) const {
    for (int i = 0; i < k; ++i)
      rows[i] = near(p, start, i);
    for (int64_t v = 0; v < l; ++v)
      columns[v] = far(p, start, v);
  }

  void take(int64_t from, int64_t to) {
    lanes = static_cast<int>(to - from);
    for (int w = 0; w < lanes; ++w) {
      int64_t start[MAX_AXES], at;
      const bool around = corner(p, from + w, at, start);
      base[w] = p.data + at;
      rows[w] = near_.data();
      columns[w] = far_.data();
      if (around) {
        int64_t *own = edge.data() + w * (k + l);
        offsets(start, own, own + k);
        rows[w] = own;
        columns[w] = own + k;
      }
    }
    if (lanes < LANES)
      std::fill_n(A, k * COLUMNS, Z{});
  }

  void load(int64_t v, int64_t count) {
    for (int w = 0; w < lanes; ++w)
      for (int i = 0; i < k; ++i) {
        const cx *from = base[w] + rows[w][i];
        const int64_t *at = columns[w] + v;
        float *to = reinterpret_cast<float *>(A + i * COLUMNS) + w;
        for (int64_t c = 0; c < count; ++c) {
          const cx a = from[at[c]];
          to[2 * LANES * c] = a.x;
          to[2 * LANES * c + LANES] = a.y;
        }
      }
  }

  /// G[i, j .. j + J) += rows i and j .. of the columns held.
  template <int J> void gram(Z *G, int i, int j, int64_t count) const {
    Wide re[J] = {}, im[J] = {};
    const Z *a = A + i * COLUMNS, *b = A + j * COLUMNS;
    for (int64_t c = 0; c < count; ++c)
      for (int r = 0; r < J; ++r) {
        const Z y = b[r * COLUMNS + c];
        re[r] += a[c].x * y.x;
        re[r] += a[c].y * y.y;
        im[r] += a[c].y * y.x;
        im[r] -= a[c].x * y.y;
      }
    for (int r = 0; r < J; ++r)
      G[i * n + j + r] = G[i * n + j + r] + Z{re[r], im[r]};
  }

  void gram(Z *G) {
    std::fill_n(G, n * n, Z{});
    for (int64_t v = 0; v < l; v += COLUMNS) {
      const int64_t count = std::min(COLUMNS, l - v);
      load(v, count);
      for (int i = 0; i < k; ++i) {
        int j = 0;
        for (; j + SUMS <= i + 1; j += SUMS)
          gram<SUMS>(G, i, j, count);
        for (; j <= i; ++j)
          gram<1>(G, i, j, count);
      }
    }
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < i; ++j)
        G[j * n + i] = conj(G[i * n + j]);
  }

  /// Rows i .. i + J of G times column c, back into the image.
  template <int J> void multiply(const Z *G, int i, int64_t v, int64_t c) const {
    Wide re[J] = {}, im[J] = {};
    for (int j = 0; j < k; ++j) {
      const Z x = A[j * COLUMNS + c];
      for (int r = 0; r < J; ++r) {
        const Z g = G[(i + r) * n + j];
        re[r] += g.x * x.x;
        re[r] -= g.y * x.y;
        im[r] += g.x * x.y;
        im[r] += g.y * x.x;
      }
    }
    for (int r = 0; r < J; ++r)
      for (int w = 0; w < lanes; ++w)
        deliver(p, base[w] + rows[w][i + r] + columns[w][v + c], {re[r][w], im[r][w]});
  }

  void multiply(const Z *G) {
    for (int64_t v = 0; v < l; v += COLUMNS) {
      const int64_t count = std::min(COLUMNS, l - v);
      if (l > COLUMNS) // else they are still held
        load(v, count);
      for (int64_t c = 0; c < count; ++c) {
        int i = 0;
        for (; i + SUMS <= k; i += SUMS)
          multiply<SUMS>(G, i, v, c);
        for (; i < k; ++i)
          multiply<1>(G, i, v, c);
      }
    }
  }
};

void shrink(const Problem &p, int threads) {
  const int n = (p.k + 1) & ~1;
#pragma omp parallel num_threads(threads)
  {
    std::vector<Z> matrices(2 * n * n + p.k * COLUMNS);
    Rotation<Wide> R[MAX_K / 2];
    Wide sums[MAX_K], bound[2];
    int more;
    const Work<Wide> w{matrices.data(), matrices.data() + n * n, R, sums, bound, &more};
    Group g(p, matrices.data() + 2 * n * n);
#pragma omp for schedule(static)
    for (int64_t b = 0; b < p.blocks; b += LANES) {
      g.take(b, std::min<int64_t>(b + LANES, p.blocks));
      g.gram(w.G);
      shrinkage(Alone{}, p.k, p.t, w);
      g.multiply(w.G);
    }
  }
}

} // namespace

// With `room`, an array like the data (both without gaps): overlapping blocks.
extern "C" MRLANG_EXPORT const char *
mrlang_cpu_low_rank(void *data, int rank, const int64_t *axes, int block, float t, void *room,
                    int threads) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, block, t))
    return why;
  if (!room) {
    shrink(p, threads);
    return nullptr;
  }
  const int64_t size = p.blocks * p.voxels * p.joint;
  cx *const sum = static_cast<cx *>(room), *const x = p.data;
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    sum[i] = cx{0.f, 0.f};
  every_grid(p, sum, [&](const Problem &q) { shrink(q, threads); });
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    x[i] = sum[i];
  return nullptr;
}
