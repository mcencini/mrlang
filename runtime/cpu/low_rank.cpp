// Singular-value shrinkage of image blocks on the CPU: see ../low_rank.h,
// and low_rank_everywhere.h for overlapping blocks.
//
// As many blocks as a vector register has lanes are done side by side.
// Groups of them are shared among PyTorch's OpenMP threads (the library is
// linked without an OpenMP runtime, as the NUFFT module is).

#include "../low_rank_everywhere.h"
#include "patches.h"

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

/// The arrays of up to LANES blocks: where their numbers lie, read and given back.
struct Group {
  const Problem &p;
  const Sizes s; // a row for each entry along the shorter side
  int lanes = 0;
  bool all = true; // every number of the blocks is given back
  bool over = false; // a block reads numbers that others give

  explicit Group(const Problem &p)
      : p(p), s(p.k, 1, int(p.by_joint ? p.voxels : p.joint)), run(run_of(p)),
        rows(LANES * s.L), columns(LANES * s.V), middle(p.voxels), mine(LANES * p.voxels) {
    for (int g = 0; g < LANES; ++g)
      offsets(Corner{}, g);
    for (int v = 0; v < p.voxels; ++v)
      middle[v] = inside(p, Corner{}, v);
  }

  void take(int64_t from, int64_t to) {
    lanes = int(to - from), all = p.whole, over = false;
    for (int g = 0; g < lanes; ++g) {
      const Corner c = corner(p, from + g);
      if (c.around || around[g])
        offsets(c, g);
      around[g] = c.around, base[g] = p.data + c.at, gives[g] = middle.data();
      if (c.around && p.extended) {
        char *const own = &mine[g * p.voxels];
        for (int v = 0; v < p.voxels; ++v)
          own[v] = inside(p, c, v);
        gives[g] = own, over = true, all = false;
      }
    }
  }

  void load(int g, float *to) const {
    // The next block mostly lies beside this one.  Its rows are too short, and too far from
    // each other, for the processor to see them coming.
    const int64_t next = g + 1 < lanes ? base[g + 1] - base[g] : 0;
    each_run(g, [&](int i, int v, const cx *from, int64_t by, auto n) {
      __builtin_prefetch(from + next);
      float *const re = to + int64_t(i) * s.wide + v, *const im = re + s.half();
      if (by == 1)
        for (int j = 0; j < n; ++j)
          re[j] = from[j].x, im[j] = from[j].y;
      else
        for (int j = 0; j < n; ++j)
          re[j] = from[j * by].x, im[j] = from[j * by].y;
    });
  }

  /// The derivative's argument.  A gradient at a voxel is one at the block that gives it.
  void load_along(int g, float *to) const {
    each_run(g, [&](int i, int v, const cx *at, int64_t by, auto n) {
      float *const re = to + int64_t(i) * s.wide + v, *const im = re + s.half();
      const cx *const from = p.along + (at - p.data);
      for (int j = 0; j < n; ++j) {
        const bool some = !over || takes(g, i, v + j);
        re[j] = some ? from[j * by].x : 0.f, im[j] = some ? from[j * by].y : 0.f;
      }
    });
  }

  /// Back into the image.  `others`: only what the derivative adds to numbers that other
  /// blocks give, which all have their result by now.
  void give(int g, const float *from, bool others) const {
    each_run(g, [&](int i, int v, cx *at, int64_t by, auto n) {
      const float *const re = from + int64_t(i) * s.wide + v,
                         *const im = re + s.half();
      cx *const to = p.sum ? p.sum + (at - p.data) : p.along ? p.along + (at - p.data) : at;
      const char *const some = gives[g] + (p.by_joint ? v : i);
      const auto each = [&](auto by, int lo, auto hi) {
        if (p.sum)
          for (int j = lo; j < hi; ++j)
            to[j * by] = to[j * by] + p.part * cx{re[j], im[j]};
        else
          for (int j = lo; j < hi; ++j)
            to[j * by] = {re[j], im[j]};
      };
      if (all)
        return by == 1 ? each(std::integral_constant<int, 1>(), 0, n) : each(by, 0, n);
      if (others) {
        for (int j = 0; j < n; ++j)
          if (!some[p.by_joint ? j : 0])
            to[j * by] = to[j * by] + cx{re[j], im[j]};
        return;
      }
      if (!p.by_joint)
        return *some ? each(by, 0, n) : void();
      // Those that a window gives are in the middle; what runs over an edge comes one by one.
      int lo = 0, hi = n;
      while (lo < hi && !some[lo])
        ++lo;
      while (lo < hi && !some[hi - 1])
        --hi;
      by == 1 ? each(std::integral_constant<int, 1>(), lo, hi) : each(by, lo, hi);
    });
  }

private:
  const int run; // numbers along V that lie as far from each other
  std::vector<int64_t> rows, columns;
  std::vector<char> middle, mine; // whether a voxel's result is taken; of those over an edge
  cx *base[LANES];
  const char *gives[LANES];
  bool around[LANES] = {};

  static int run_of(const Problem &p) {
    const Axes &a = p.by_joint ? p.image : p.joints;
    return !a.count ? 1 : p.by_joint ? p.side[a.count - 1] : int(a.size[a.count - 1]);
  }

  bool takes(int g, int i, int v) const { return gives[g][p.by_joint ? v : i] != 0; }

  void offsets(const Corner &c, int g) {
    for (int i = 0; i < s.L; ++i)
      rows[g * s.L + i] = near(p, c, i);
    for (int v = 0; v < s.V; ++v)
      columns[g * s.V + v] = far(p, c, v);
  }

  /// f(row, number, where the first one is, how far they are apart, how many)
  template <class F> void each_run(int g, const F &f) const {
    // Short ones have loops of their own: finding out how long one is takes longer.
    const int n = p.by_joint ? run : 0;
    n == 4   ? each_run<4>(g, f)
    : n == 5 ? each_run<5>(g, f)
    : n == 6 ? each_run<6>(g, f)
    : n == 8 ? each_run<8>(g, f)
             : each_run<0>(g, f);
  }
  template <int N, class F> void each_run(int g, const F &f) const {
    const int64_t *const at = &columns[g * s.V];
    const int n = around[g] && p.by_joint ? 1 : N ? N : run;
    const int64_t by = n > 1 ? at[1] - at[0] : 1;
    for (int i = 0; i < s.L; ++i) {
      cx *const row = base[g] + rows[g * s.L + i];
      for (int v = 0; v < s.V; v += n)
        if (N && n == N)
          f(i, v, row + at[v], by, std::integral_constant<int, N>());
        else
          f(i, v, row + at[v], by, n);
    }
  }
};

/// Returns the derivative for the threshold, times `along`.
double shrink(const Problem &p, int threads) {
  double slope = 0.;
#pragma omp parallel num_threads(threads) reduction(+ : slope)
  {
    Group group(p);
    Steps steps(group.s);
    steps.lower(true, p.t);
    const auto load = [&](int g, float *to) { group.load(g, to); };
    const auto give = [&](int g, const float *from) { group.give(g, from, false); };
#pragma omp for schedule(static)
    for (int64_t b = 0; b < p.blocks; b += LANES) {
      group.take(b, std::min<int64_t>(b + LANES, p.blocks));
      if (!p.along) {
        steps.run(group.lanes, load, give);
        continue;
      }
      steps.derivative(
          group.lanes, true, load, [&](int g, float *to) { group.load_along(g, to); }, give);
      for (int g = 0; g < group.lanes && group.over; ++g)
        group.give(g, steps.made(g), true);
    }
    slope += steps.all[0].m.slope;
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
