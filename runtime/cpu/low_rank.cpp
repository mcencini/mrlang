// Singular-value shrinkage of image blocks on the CPU: see ../low_rank.h,
// and low_rank_everywhere.h for overlapping blocks.
//
// As many blocks as a vector register has lanes are done side by side.
// Groups of them are shared among PyTorch's OpenMP threads (the library is
// linked without an OpenMP runtime, as the NUFFT module is).

#include "../low_rank_everywhere.h"

#include <algorithm>
#include <cstring>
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
  std::vector<char> middle, mine_; // whether a voxel's result is taken; of those over an edge
  const char *mine[LANES];
  bool all = true, over = false; // every voxel of the group; or a block reads those of others
  int lanes = 0;
  Z *A; // k x COLUMNS, and for a derivative those of `along` behind them

  Group(const Problem &p, Z *A)
      : p(p), k(p.k), n((k + 1) & ~1), l(p.by_joint ? p.voxels : p.joint), near_(k), far_(l),
        edge(LANES * (k + l)), middle(p.voxels), mine_(p.extended ? LANES * p.voxels : 0), A(A) {
    offsets(Corner{}, near_.data(), far_.data());
    for (int v = 0; v < p.voxels; ++v)
      middle[v] = inside(p, Corner{}, v);
  }

  void offsets(const Corner &c, int64_t *rows, int64_t *columns) const {
    for (int i = 0; i < k; ++i)
      rows[i] = near(p, c, i);
    for (int64_t v = 0; v < l; ++v)
      columns[v] = far(p, c, v);
  }

  Z *along() const { return A + k * COLUMNS; }

  void take(int64_t from, int64_t to) {
    lanes = static_cast<int>(to - from);
    all = p.whole;
    over = false;
    for (int w = 0; w < lanes; ++w) {
      const Corner c = corner(p, from + w);
      base[w] = p.data + c.at;
      rows[w] = near_.data();
      columns[w] = far_.data();
      mine[w] = middle.data();
      if (c.around) {
        int64_t *own = edge.data() + w * (k + l);
        offsets(c, own, own + k);
        rows[w] = own;
        columns[w] = own + k;
        if (p.extended) {
          char *to = mine_.data() + w * p.voxels;
          for (int v = 0; v < p.voxels; ++v)
            to[v] = inside(p, c, v);
          mine[w] = to;
          over = true;
          all = false;
        }
      }
    }
    if (lanes < LANES)
      std::fill_n(A, (p.along ? 2 : 1) * k * COLUMNS, Z{});
  }

  void load(int64_t v, int64_t count) {
    load(0, A, v, count);
    if (!p.along)
      return;
    load(p.along - p.data, along(), v, count);
    // A gradient at a voxel is one at the block that gives it.
    for (int w = 0; w < lanes && over; ++w)
      for (int i = 0; i < k; ++i)
        for (int64_t c = 0; c < count; ++c)
          if (!takes(w, i, v + c)) {
            float *to = reinterpret_cast<float *>(along() + i * COLUMNS + c) + w;
            to[0] = to[LANES] = 0.f;
          }
  }

  bool takes(int w, int i, int64_t column) const { return mine[w][p.by_joint ? column : i] != 0; }

  void load(int64_t apart, Z *into, int64_t v, int64_t count) {
    for (int w = 0; w < lanes; ++w)
      for (int i = 0; i < k; ++i) {
        const cx *from = base[w] + rows[w][i] + apart;
        const int64_t *at = columns[w] + v;
        float *to = reinterpret_cast<float *>(into + i * COLUMNS) + w;
        for (int64_t c = 0; c < count; ++c) {
          const cx a = from[at[c]];
          to[2 * LANES * c] = a.x;
          to[2 * LANES * c + LANES] = a.y;
        }
      }
  }

  /// G[i, j .. j + J) += row i of A and rows j .. of B, of the columns held.
  template <int J> void gram(const Z *A, const Z *B, Z *G, int i, int j, int64_t count) const {
    Wide re[J] = {}, im[J] = {};
    const Z *a = A + i * COLUMNS, *b = B + j * COLUMNS;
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

  /// G += A B^H, on and below the diagonal.
  void gram(const Z *A, const Z *B, Z *G, int64_t count) const {
    for (int i = 0; i < k; ++i) {
      int j = 0;
      for (; j + SUMS <= i + 1; j += SUMS)
        gram<SUMS>(A, B, G, i, j, count);
      for (; j <= i; ++j)
        gram<1>(A, B, G, i, j, count);
    }
  }

  void mirror(Z *G) const {
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < i; ++j)
        G[j * n + i] = conj(G[i * n + j]);
  }

  /// G = M M^H, and for a derivative Q = D M^H + M D^H.
  void gram(Z *G, Z *Q) {
    std::fill_n(G, n * n, Z{});
    if (p.along)
      std::fill_n(Q, n * n, Z{});
    for (int64_t v = 0; v < l; v += COLUMNS) {
      const int64_t count = std::min(COLUMNS, l - v);
      load(v, count);
      gram(A, A, G, count);
      if (p.along) {
        gram(along(), A, Q, count);
        gram(A, along(), Q, count);
      }
    }
    mirror(G);
    if (p.along)
      mirror(Q);
  }

  /// re, im += rows i .. i + J of G times column c of A.
  template <int J>
  void multiply(const Z *G, const Z *A, int i, int64_t c, Wide *re, Wide *im) const {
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
  }

  /// Rows i .. i + J of the result in column c, back into the image.  `others`: only
  /// what the derivative adds to entries that other blocks give.
  template <int J>
  void multiply(const Z *G, const Z *B, int i, int64_t v, int64_t c, bool others) const {
    Wide re[J] = {}, im[J] = {};
    multiply<J>(G, p.along ? along() : A, i, c, re, im);
    if (p.along)
      multiply<J>(B, A, i, c, re, im);
    for (int r = 0; r < J; ++r)
      for (int w = 0; w < lanes; ++w) {
        cx *const at = base[w] + rows[w][i + r] + columns[w][v + c];
        const cx value{re[r][w], im[r][w]};
        if (others) {
          cx &to = p.along[at - p.data];
          if (!takes(w, i + r, v + c))
            to = to + value;
        } else if (all || takes(w, i + r, v + c))
          deliver(p, at, value);
      }
  }

  void multiply(const Z *G, const Z *B) {
    const bool adds = over && p.along;
    const auto columns = [&](int64_t v, int64_t count, bool others) {
      for (int64_t c = 0; c < count; ++c) {
        int i = 0;
        for (; i + SUMS <= k; i += SUMS)
          multiply<SUMS>(G, B, i, v, c, others);
        for (; i < k; ++i)
          multiply<1>(G, B, i, v, c, others);
      }
    };
    const auto pass = [&](bool others) {
      for (int64_t v = 0; v < l; v += COLUMNS) {
        const int64_t count = std::min(COLUMNS, l - v);
        if (l > COLUMNS) // else they are still held
          load(v, count);
        columns(v, count, others);
        if (adds && !p.by_joint) // to entries of the same columns
          columns(v, count, true);
      }
    };
    pass(false);
    if (adds && p.by_joint) // to columns that all have their result by now
      pass(true);
  }
};

/// What a thread diagonalises with.
struct Matrices {
  std::vector<Z> held;
  Wide sums[MAX_K], bound[2], line[5 * MAX_K];
  int more;
  double slope = 0.;
  Matrices(int k, int64_t besides = 0) : held(3 * even(k) * even(k) + besides) {}
  static int64_t even(int k) { return (k + 1) & ~1; }
  Z *Q(int k) { return held.data() + 2 * even(k) * even(k); }
  Work<Wide> work(int k) {
    return {held.data(), held.data() + even(k) * even(k), sums, bound, &more, line};
  }
  /// Work's G becomes S, and with `along` Q becomes B.
  /// Out of line: inlined, it uses up what GCC allows a function to grow by, and the sums
  /// over a block around it are no longer inlined (up to 40 % slower).
  __attribute__((noinline)) void solve(int k, float t, bool along) {
    if (!along)
      return shrinkage(Alone{}, k, t, work(k));
    derivative(Alone{}, k, t, work(k), Q(k), [&](int, Wide part) {
      for (int w = 0; w < LANES; ++w)
        slope += part[w];
    });
  }
};

/// Returns the derivative for the threshold, times `along`.
double shrink(const Problem &p, int threads) {
  double slope = 0.;
#pragma omp parallel num_threads(threads) reduction(+ : slope)
  {
    Matrices m(p.k, 2 * p.k * COLUMNS);
    Z *const G = m.held.data(), *const Q = m.Q(p.k);
    Group g(p, Q + m.even(p.k) * m.even(p.k));
#pragma omp for schedule(static)
    for (int64_t b = 0; b < p.blocks; b += LANES) {
      g.take(b, std::min<int64_t>(b + LANES, p.blocks));
      g.gram(G, Q);
      m.solve(p.k, p.t, p.along);
      g.multiply(G, Q);
    }
    slope += m.slope;
  }
  return slope;
}

// The steps of low_rank_everywhere.h.  All loops along x are vectors.
struct Cpu {
  int threads;
  Everywhere s;
  double slope;

  static bool takes(const Everywhere &) { return true; }
  int64_t row() const { return s.n[1] * s.n[2]; }

  /// Row (z, y) of joint entry i, of the image or what the derivative is along.
  const cx *line(int field, int i, int64_t z, int64_t y) const {
    return (field ? s.along : s.data) + z * s.stride[0] + y * s.stride[1] + place(s.joints, i);
  }

  void save(cx *at) const {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t z = 0; z < s.side[0] - 1; ++z)
      for (int i = 0; i < s.fields() * s.k; ++i)
        for (int64_t y = 0; y < s.n[1]; ++y) {
          const cx *from = line(i / s.k, i % s.k, z, y);
          cx *to = at + ((z * s.fields() * s.k + i) * s.n[1] + y) * s.n[2];
          for (int64_t x = 0; x < s.n[2]; ++x)
            to[x] = from[x * s.stride[2]];
        }
  }

  void grams(int64_t first, int64_t planes, float *F, const cx *saved) const {
    const int64_t nx = s.n[2], more = s.side[2] - 1, wide = nx + more;
    const int k = s.k, all = s.fields() * k;
#pragma omp parallel num_threads(threads)
    {
      std::vector<float> held(2 * all * wide);
      float *const re = held.data(), *const im = re + all * wide;
#pragma omp for collapse(2) schedule(static)
      for (int64_t j = 0; j < planes; ++j)
        for (int64_t y = 0; y < s.n[1]; ++y) {
          const int64_t z = first + j;
          for (int i = 0; i < all; ++i) {
            const bool past = z >= s.n[0];
            const cx *from = past ? saved + (((z - s.n[0]) * all + i) * s.n[1] + y) * nx
                                  : line(i / k, i % k, z, y);
            const int64_t step = past ? 1 : s.stride[2];
            float *a = re + i * wide, *b = im + i * wide;
            for (int64_t x = 0; x < nx; ++x)
              a[x] = from[x * step].x, b[x] = from[x * step].y;
            std::copy_n(a, more, a + nx);
            std::copy_n(b, more, b + nx);
          }
          float *const to = F + (j * s.fields() * k * k * s.n[1] + y) * nx;
          for (int i = 0; i < k; ++i)
            for (int l = i; l < k; ++l) {
              products(re, im, i, l, to, false);
              if (s.along) {
                products(re, im, k + i, l, to + k * k * row(), false);
                products(re, im, i, k + l, to + k * k * row(), true);
              }
            }
        }
    }
  }

  /// The sums along x of entry i times the conjugate of l, where a matrix has them.
  void products(const float *re, const float *im, int i, int l, float *F, bool again) const {
    const int64_t nx = s.n[2], more = s.side[2] - 1, wide = nx + more;
    const float *a = re + i * wide, *b = im + i * wide, *c = re + l * wide, *d = im + l * wide;
    i %= s.k, l %= s.k;
    float *to = F + (i * s.k + l) * row();
    if (!again)
      std::fill_n(to, nx, 0.f);
    for (int64_t e = 0; e <= more; ++e)
#pragma omp simd
      for (int64_t x = 0; x < nx; ++x)
        to[x] += a[x + e] * c[x + e] + b[x + e] * d[x + e];
    if (i == l)
      return;
    to = F + (l * s.k + i) * row();
    if (!again)
      std::fill_n(to, nx, 0.f);
    for (int64_t e = 0; e <= more; ++e)
#pragma omp simd
      for (int64_t x = 0; x < nx; ++x)
        to[x] += b[x + e] * c[x + e] - a[x + e] * d[x + e];
  }

  void sums(float *F, int64_t outer, int64_t n, int64_t inner, int side, bool around) const {
    constexpr int64_t STRIP = 1024;
    const int64_t strips = (inner + STRIP - 1) / STRIP, more = side - 1;
#pragma omp parallel num_threads(threads)
    {
      std::vector<float> held((2 * side) * STRIP);
      float *const ring = held.data(), *const head = ring + side * STRIP;
      float *const before = head + more * STRIP;
#pragma omp for collapse(2) schedule(static)
      for (int64_t o = 0; o < outer; ++o)
        for (int64_t c = 0; c < strips; ++c) {
          float *const f = F + o * (around ? n : n + more) * inner + c * STRIP;
          const int64_t w = std::min(STRIP, inner - c * STRIP);
          for (int64_t j = 0; j < side; ++j)
            std::copy_n(f + j * inner, w, ring + j * STRIP);
          if (around)
            std::copy_n(ring, more * STRIP, head);
          for (int64_t i = 0; i < n; ++i) {
            const int64_t j = i % side;
            if (j == 0) {
              for (int64_t r = more - 1; r >= 0; --r)
                add(ring + r * STRIP, ring + (r + 1) * STRIP, w);
              std::fill_n(before, w, 0.f);
            }
            float *const to = f + i * inner, *const r = ring + j * STRIP;
#pragma omp simd
            for (int64_t x = 0; x < w; ++x)
              to[x] = r[x] + before[x];
            if (i + side < n + more) {
              const bool past = around && i + side >= n;
              std::copy_n(past ? head + (i + side - n) * STRIP : f + (i + side) * inner, w, r);
              add(before, r, w);
            }
          }
        }
    }
  }

  static void add(float *to, const float *from, int64_t n) {
#pragma omp simd
    for (int64_t x = 0; x < n; ++x)
      to[x] += from[x];
  }

  void shrink(float *F, int64_t planes, bool again) {
    const int k = s.k, n = (k + 1) & ~1, fields = s.fields();
    const int64_t size = row();
    const int at_once = std::max(1, 4096 / (k * k * k));
    double sum = 0.;
#pragma omp parallel num_threads(threads) reduction(+ : sum)
    {
      Matrices m(k);
      Z *const into[2] = {m.held.data(), m.Q(k)};
#pragma omp for collapse(2) schedule(dynamic, at_once)
      for (int64_t z = 0; z < planes; ++z)
        for (int64_t v = 0; v < size; v += LANES) {
          const size_t bytes = 4 * std::min<int64_t>(LANES, size - v);
          const auto matrix = [&](int field) {
            return F + (z * fields + field) * k * k * size + v;
          };
          for (int q = 0; q < fields; ++q) {
            const float *const f = matrix(q);
            const auto at = [&](int c) {
              Wide x{};
              std::memcpy(&x, f + c * size, bytes);
              return x;
            };
            for (int i = 0; i < k; ++i)
              for (int j = 0; j < k; ++j)
                into[q][i * n + j] = hermitian<Wide>(at, k, i, j);
          }
          m.solve(k, s.t, s.along);
          for (int q = 0; q < fields; ++q) {
            float *const f = matrix(q);
            for (int i = 0; i < k; ++i)
              for (int j = i; j < k; ++j) {
                const Z &g = into[q][i * n + j];
                std::memcpy(f + (i * k + j) * size, &g.x, bytes);
                if (j > i)
                  std::memcpy(f + (j * k + i) * size, &g.y, bytes);
              }
          }
        }
      sum += m.slope;
    }
    if (!again)
      slope += s.part * sum;
  }

  // A processor's cache holds what the sums go over.
  bool grams_summed(int64_t, int64_t, float *, const cx *) const { return false; }
  bool write_summed(int64_t, int64_t, const float *) const { return false; }
  bool shrink_summed(float *, float *, int64_t, bool) const { return false; }

  void write(int64_t first, int64_t planes, const float *F) const {
    const int64_t nx = s.n[2], more = s.side[2] - 1;
    const int k = s.k, fields = s.fields();
#pragma omp parallel num_threads(threads)
    {
      std::vector<float> held(4 * k * nx + 2 * nx + more);
      float *const re = held.data(), *const im = re + k * nx, *const to = im + k * nx;
      float *const sum = to + 2 * k * nx, *const wide = sum + nx;
#pragma omp for collapse(2) schedule(static)
      for (int64_t j = 0; j < planes; ++j)
        for (int64_t y = 0; y < s.n[1]; ++y) {
          std::fill_n(to, 2 * k * nx, 0.f);
          int64_t above = y - (s.side[1] - 1);
          if (above < 0)
            above += s.n[1];
          for (int q = 0; q < fields; ++q) { // S g and B x, or S x
            for (int i = 0; i < k; ++i) {
              const cx *from = line(fields - 1 - q, i, first + j, y);
              for (int64_t x = 0; x < nx; ++x) {
                re[i * nx + x] = s.part * from[x * s.stride[2]].x;
                im[i * nx + x] = s.part * from[x * s.stride[2]].y;
              }
            }
            for (int i = 0; i < k; ++i)
              for (int l = 0; l < k; ++l) {
                const float *f = F + (((j * fields + q) * k * k + i * k + l) * s.n[1] + above) * nx;
                std::copy_n(f + nx - more, more, wide);
                std::copy_n(f, nx, wide + more);
                std::fill_n(sum, nx, 0.f);
                for (int64_t e = 0; e <= more; ++e)
                  add(sum, wide + e, nx);
                // Its part in row p of the matrix times x: entries (i, l) and (l, i).
                const auto times = [&](int p, int c, float turn) {
                  float *a = to + p * nx, *b = to + (k + p) * nx;
                  const float *u = re + c * nx, *v = im + c * nx;
                  if (turn != 0.f) {
#pragma omp simd
                    for (int64_t x = 0; x < nx; ++x)
                      a[x] -= turn * sum[x] * v[x], b[x] += turn * sum[x] * u[x];
                  } else {
#pragma omp simd
                    for (int64_t x = 0; x < nx; ++x)
                      a[x] += sum[x] * u[x], b[x] += sum[x] * v[x];
                  }
                };
                if (l >= i)
                  times(i, l, 0.f);
                if (l > i)
                  times(l, i, 0.f);
                if (l < i) { // the imaginary part of (l, i)
                  times(l, i, 1.f);
                  times(i, l, -1.f);
                }
              }
          }
          for (int i = 0; i < k; ++i) {
            cx *out = const_cast<cx *>(line(fields - 1, i, first + j, y));
            for (int64_t x = 0; x < nx; ++x)
              out[x * s.stride[2]] = {to[i * nx + x], to[(k + i) * nx + x]};
          }
        }
    }
  }

  void move(float *F, int64_t to, int64_t from, int64_t count) const {
    const int64_t plane = row() * s.fields() * s.k * s.k;
    std::memmove(F + to * plane, F + from * plane, 4 * plane * count);
  }
};

void step(Problem &p, void *room, int threads, double &slope) {
  if (p.whole && !everywhere(p)) {
    in_order(p, [&](const Problem &q) { slope += shrink(q, threads); });
    return;
  }
  Cpu cpu{threads, {}, 0.};
  if (everywhere(p) && all_blocks(p, cpu, room, room_asked<Cpu>(p))) {
    slope = cpu.slope;
    return;
  }
  const int64_t size = entries(p);
  cx *const sum = static_cast<cx *>(room), *const x = p.along ? p.along : p.data;
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    sum[i] = cx{0.f, 0.f};
  if (everywhere(p))
    every_grid(p, sum, [&](const Problem &q) { slope += q.part * shrink(q, threads); });
  else {
    p.sum = sum;
    p.part = 1.f;
    slope = shrink(p, threads);
  }
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < size; ++i)
    x[i] = sum[i];
}

} // namespace

// Numbers that `room` below must hold, also for the derivative.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_low_rank_room(int rank, const int64_t *axes,
                                                          int derivative) {
  Problem p;
  if (describe(p, nullptr, rank, axes, 0.f))
    return -1;
  cx some;
  p.along = derivative ? &some : nullptr;
  return room_asked<Cpu>(p);
}

// `room`: only where the windows are not the blocks.
extern "C" MRLANG_EXPORT const char *mrlang_cpu_low_rank(void *data, int rank, const int64_t *axes,
                                                         float t, void *room, int threads) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, t))
    return why;
  double slope = 0.;
  step(p, room, threads, slope);
  return nullptr;
}

// The derivative of the above at `data`, which is kept: along `g`, a second array like
// it, which it replaces.  It is its own adjoint, windows apart.  `slope`: Re <g, the
// derivative for t>.
extern "C" MRLANG_EXPORT const char *mrlang_cpu_low_rank_derivative(void *data, int rank,
                                                                    const int64_t *axes, float t,
                                                                    void *g, double *slope,
                                                                    void *room, int threads) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, t))
    return why;
  p.along = static_cast<cx *>(g);
  *slope = 0.;
  step(p, room, threads, *slope);
  return nullptr;
}
