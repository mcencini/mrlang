// Images of few samples, and the systems within a voxel, on the host: see ../series.h.

#include "../series.h"

#include "../common/lanes.h"
#include "../common/lines.h"

#include <algorithm>
#include <omp.h>
#include <utility>
#include <vector>

using namespace mrlang_series;

namespace {

// Few samples an image: rows side by side in the lanes of a register.
using mrlang::LANES;
using mrlang::Wide;
using Lane = Complex<Wide>;

Lane operator*(Wide a, Lane b) { return {a * b.x, a * b.y}; }
Lane operator*(float a, Lane b) { return {a * b.x, a * b.y}; }

/// Of two registers in a row the numbers that `Which` names.
template <class Which, int... I> Wide pick(Wide a, Wide b, std::integer_sequence<int, I...>) {
  return __builtin_shufflevector(a, b, Which::at(I)...);
}
template <class Which> Wide pick(Wide a, Wide b) {
  return pick<Which>(a, b, std::make_integer_sequence<int, LANES>{});
}
template <int ODD> struct Every { // second one: the real or the imaginary parts
  static constexpr int at(int i) { return 2 * i + ODD; }
};
template <int FROM> struct Zip { // one of each in turn, from there on
  static constexpr int at(int i) { return FROM + i / 2 + (i % 2) * LANES; }
};

/// Rows become columns.
void turned(Wide (&a)[LANES]) {
  for (int n = 1; n < LANES; n *= 2) {
    Wide b[LANES];
    for (int i = 0; i < LANES / 2; ++i) {
      b[2 * i] = pick<Zip<0>>(a[i], a[i + LANES / 2]);
      b[2 * i + 1] = pick<Zip<LANES / 2>>(a[i], a[i + LANES / 2]);
    }
    std::copy(b, b + LANES, a);
  }
}

/// LANES rows, `apart` from one to the next, of `count` columns: to(x, column).
template <class To> void read(const cx *from, int64_t apart, int64_t count, To to) {
  for (int64_t x = 0; x < count; x += LANES) {
    x = std::min(x, count - LANES); // the last ones overlap others
    Wide re[LANES], im[LANES];
    for (int i = 0; i < LANES; ++i) {
      Wide two[2];
      std::memcpy(two, from + i * apart + x, sizeof two);
      re[i] = pick<Every<0>>(two[0], two[1]), im[i] = pick<Every<1>>(two[0], two[1]);
    }
    turned(re), turned(im);
    for (int i = 0; i < LANES; ++i)
      to(x + i, Lane{re[i], im[i]});
  }
}

/// The way back, but for the first rows, which are another batch's.
template <class Of> void write(cx *to, int64_t apart, int64_t count, int skip, Of of) {
  for (int64_t x = 0; x < count; x += LANES) {
    x = std::min(x, count - LANES);
    Wide re[LANES], im[LANES];
    for (int i = 0; i < LANES; ++i) {
      const Lane a = of(x + i);
      re[i] = a.x, im[i] = a.y;
    }
    turned(re), turned(im);
    for (int i = skip; i < LANES; ++i) {
      const Wide two[2] = {pick<Zip<0>>(re[i], im[i]), pick<Zip<LANES / 2>>(re[i], im[i])};
      std::memcpy(to + i * apart + x, two, sizeof two);
    }
  }
}

/// The sum over the lanes, by halves.
template <int N> float total(mrlang::Lanes<N> a) {
  if constexpr (N == 2) {
    return a[0] + a[1];
  } else {
    mrlang::Lanes<N / 2> half[2];
    std::memcpy(half, &a, sizeof a);
    return total<N / 2>(half[0] + half[1]);
  }
}
cx total(Lane a) { return {total<LANES>(a.x), total<LANES>(a.y)}; }

/// exp(2 pi i r), from the sine and cosine of half the angle (Cephes' series).
Lane turn(Wide r) {
  for (int i = 0; i < LANES; ++i)
    r[i] -= std::rint(r[i]);
  r *= 3.14159265358979f;
  const Wide q = r * r;
  const Wide s = r * (1.f + q * (-1.6666666e-1f + q * (8.3333310e-3f + q * (-1.9840874e-4f + q * (2.7525562e-6f - q * 2.3889859e-8f)))));
  const Wide c = 1.f + q * (-0.5f + q * (4.1666638e-2f + q * (-1.3888378e-3f + q * (2.4760495e-5f - q * 2.6051615e-7f))));
  return {1.f - 2.f * s * s, 2.f * s * c};
}

/// One factor R of a transform (Stockham): n values are left, s are done.
template <int R> void stage(const Lane *in, Lane *out, int64_t n, int64_t s, const cx *turns, int64_t L) {
  const int64_t m = n / R;
  for (int64_t p = 0; p < m; ++p) {
    Lane w[R];
    for (int r = 1; r < R; ++r) {
      const cx a = turns[p * r * s % L];
      w[r] = {Wide{} + a.x, Wide{} + a.y};
    }
    for (int64_t q = 0; q < s; ++q) {
      Lane a[R], b[R];
      for (int r = 0; r < R; ++r)
        a[r] = in[q + s * (p + m * r)];
      if constexpr (R == 2) {
        b[0] = a[0] + a[1], b[1] = a[0] - a[1];
      } else if constexpr (R == 3) {
        const Lane t = a[1] + a[2], d = 0.8660254037844386f * (a[1] - a[2]);
        const Lane e = a[0] - 0.5f * t, j = {d.y, -d.x};
        b[0] = a[0] + t, b[1] = e + j, b[2] = e - j;
      } else if constexpr (R == 4) {
        const Lane e = a[0] + a[2], f = a[0] - a[2], g = a[1] + a[3], h = a[1] - a[3];
        const Lane j = {h.y, -h.x};
        b[0] = e + g, b[1] = f + j, b[2] = e - g, b[3] = f - j;
      } else {
        const float c1 = 0.30901699437f, c2 = -0.80901699437f;
        const float s1 = 0.95105651629f, s2 = 0.58778525229f;
        const Lane e = a[1] + a[4], f = a[2] + a[3], g = a[1] - a[4], h = a[2] - a[3];
        const Lane u = a[0] + c1 * e + c2 * f, v = a[0] + c2 * e + c1 * f;
        const Lane i = s1 * g + s2 * h, k = s2 * g - s1 * h;
        const Lane j = {i.y, -i.x}, l = {k.y, -k.x};
        b[0] = a[0] + e + f;
        b[1] = u + j, b[4] = u - j, b[2] = v + l, b[3] = v - l;
      }
      out[q + s * R * p] = b[0];
      for (int r = 1; r < R; ++r)
        out[q + s * (R * p + r)] = b[r] * w[r];
    }
  }
}

/// exp(-2 pi i j k / L), for L of factors 2, 3 and 5: in `a` or in `b`.
Lane *transform(Lane *a, Lane *b, int64_t L, const cx *turns) {
  for (int64_t n = L, s = 1; n > 1; std::swap(a, b)) {
    const int r = n % 4 == 0 ? 4 : n % 2 == 0 ? 2 : n % 3 == 0 ? 3 : 5;
    r == 4   ? stage<4>(a, b, n, s, turns, L)
    : r == 2 ? stage<2>(a, b, n, s, turns, L)
    : r == 3 ? stage<3>(a, b, n, s, turns, L)
             : stage<5>(a, b, n, s, turns, L);
    n /= r, s *= r;
  }
  return a;
}

constexpr int64_t TOGETHER = 16; // images whose samples are held at a time

/// The kernels take 45 to 74 arguments, and no notice of more: these conventions let the
/// caller clear them away.
constexpr int MOST_WORDS = 96;

/// A kernel, told these.
void call(const Kernel &k, const int64_t (&told)[PARTS]) {
  int64_t words[MOST_WORDS] = {};
  std::copy(k.words, k.words + k.count, words);
  for (int i = 0; i < k.changed; ++i)
    words[k.changes[i].word] += k.changes[i].step * told[k.changes[i].told];
  mrlang_lines_call::callN<MOST_WORDS>(k.fn, words, false);
}

/// LANES rows of some images: the last ones overlap others where the rows are no multiple.
template <int WIDTH> struct Rows {
  const Samples &q;
  std::vector<char> held;
  Lane *phase, *image, *a, *b, *grid, *maps; // maps: known coils', of these rows
  cx *here;                                  // (coils, together, rows, columns), where made here
  int64_t row = -1, y = 0;
  int skip = 0; // the lanes that another batch has
  Wide on;

  Rows(const Samples &q) : q(q) {
    const size_t line = q.columns, slab = q.made ? size_t(q.coils * q.together) * line : 0;
    const size_t known = q.S ? size_t(q.coils) * line : 0;
    const size_t lanes = q.samples + line + 3 * q.grid + q.width + known + slab;
    held.resize((lanes + 1) * sizeof(Lane));
    phase = reinterpret_cast<Lane *>((reinterpret_cast<size_t>(held.data()) + alignof(Lane) - 1) &
                                     ~(alignof(Lane) - 1));
    image = phase + q.samples, a = image + line, b = a + q.grid, grid = b + q.grid;
    maps = grid + q.grid + q.width, here = reinterpret_cast<cx *>(maps + known);
  }

  void at(int64_t batch) {
    if (row == batch)
      return;
    row = batch, y = std::min(batch * LANES, q.rows - LANES);
    skip = int(batch * LANES - y);
    for (int i = 0; i < LANES; ++i)
      on[i] = i >= skip;
    for (int64_t c = 0; q.S && c < q.coils; ++c)
      read(q.S + (c * q.rows + y) * q.columns, q.columns, q.columns,
           [&](int64_t x, Lane v) { maps[c * q.columns + x] = v; });
  }
  void phases(int64_t t) {
    Wide lane;
    for (int i = 0; i < LANES; ++i)
      lane[i] = float(y - q.rows / 2 + i);
    const float *across = q.across + t * q.samples;
    for (int64_t j = 0; j < q.samples; ++j)
      phase[j] = turn(-across[j] * lane);
  }
  int64_t place(int64_t x) const { return x -= q.columns / 2, x < 0 ? x + q.grid : x; }

  /// These rows of coil c in image t, the i-th of `n` that go together.
  template <class T> T *rows(T *images, int64_t c, int64_t t, int64_t i) const {
    return q.made ? here + (c * q.together + i) * LANES * q.columns : images + q.image(c, t) + y * q.columns;
  }
  void pass(const Kernel *kernels, const cx *z, int64_t t, int64_t n) const {
    const int64_t start = skip * q.columns;
    const int64_t told[PARTS] = {y * q.columns + start, LANES * q.columns - start, t, n,
                                 int64_t(here + start), int64_t(z), LANES * q.columns};
    for (int k = 0; k < q.kernels; ++k)
      call(kernels[k], told);
  }

  /// To the samples d, `each` for an image, from n images at t.
  void there(const cx *in, cx *d, int64_t t, int64_t n, int64_t each) {
    if (q.made)
      pass(q.made, in, t, n);
    for (int64_t i = 0; i < n; ++i)
      one(in, d + i * each, t + i, i);
  }
  void one(const cx *in, cx *d, int64_t t, int64_t i) {
    const int64_t L = q.grid;
    phases(t);
    for (int64_t c = 0; c < q.coils; ++c, d += q.samples) {
      std::fill(a + q.columns / 2, a + L - q.columns / 2, Lane{});
      read(rows(in, c, t, i), q.columns, q.columns, [&](int64_t x, Lane u) {
        const Lane v = (q.roll[x] * on) * u;
        a[place(x)] = q.S ? maps[c * q.columns + x] * v : v;
      });
      const Lane *done = transform(a, b, L, q.turns);
      std::copy(done, done + L, grid);
      std::copy(done, done + q.width, grid + L);
      const float *taps = q.taps + t * q.samples * q.width;
      const int32_t *first = q.first + t * q.samples;
      for (int64_t j = 0; j < q.samples; ++j, taps += q.width) {
        Lane sum{};
        for (int k = 0; k < WIDTH; ++k)
          sum = sum + taps[k] * grid[first[j] + k];
        add(d[j], total(sum * phase[j]));
      }
    }
  }

  void back(const cx *d, cx *out, int64_t t, int64_t n, int64_t each) {
    for (int64_t i = 0; i < n; ++i)
      other(d + i * each, out, t + i, i);
    if (q.gathered)
      pass(q.gathered, out, t, n);
  }
  void other(const cx *d, cx *out, int64_t t, int64_t i) {
    const int64_t L = q.grid, nx = q.columns;
    const float *energy = q.energy ? q.energy + t * q.samples : nullptr;
    phases(t);
    std::fill(image, image + nx, Lane{});
    for (int64_t c = 0; c < q.coils; ++c, d += q.samples) {
      std::fill(grid, grid + L + q.width, Lane{});
      const float *taps = q.taps + t * q.samples * q.width;
      const int32_t *first = q.first + t * q.samples;
      for (int64_t j = 0; j < q.samples; ++j, taps += q.width) {
        const cx e = energy ? energy[j] * d[j] : d[j];
        const Lane v = Lane{Wide{} + e.x, Wide{} + e.y} * conj(phase[j]);
        for (int k = 0; k < WIDTH; ++k)
          grid[first[j] + k] = grid[first[j] + k] + taps[k] * v;
      }
      for (int64_t k = 0; k < q.width; ++k)
        grid[k] = grid[k] + grid[L + k];
      for (int64_t k = 0; k < L; ++k) // the other sign: the parts swapped
        a[k] = {grid[k].y, grid[k].x};
      const Lane *done = transform(a, b, L, q.turns);
      const auto column = [&](int64_t x) {
        const Lane v = done[place(x)];
        return q.roll[x] * Lane{v.y, v.x};
      };
      if (!q.S)
        write(rows(out, c, t, i), nx, nx, skip, column);
      for (int64_t x = 0; q.S && x < nx; ++x)
        image[x] = image[x] + conj(maps[c * nx + x]) * column(x);
    }
    if (q.S)
      write(rows(out, 0, t, i), nx, nx, skip, [&](int64_t x) { return image[x]; });
  }
};

/// By rows and not by images: no two threads write the same voxel.  What goes there each
/// thread sums by itself, over few images at a time.  Without kernels in it, `out` may be
/// `in`.
template <int WIDTH> void encode(const Samples &q, const cx *in, cx *out) {
  const int64_t batches = (q.rows + LANES - 1) / LANES, each = q.coils * q.samples;
  const int64_t step = q.made ? q.together : 1;
  const int threads = omp_get_max_threads();
  std::vector<cx> sums(q.there ? threads * TOGETHER * each : 0);
#pragma omp parallel num_threads(threads)
  {
    Rows<WIDTH> rows(q);
    for (int64_t t = 0; t < q.frames; t += TOGETHER) {
      const int64_t n = std::min(TOGETHER, q.frames - t);
      const cx *d = q.there ? sums.data() : in + t * each;
      if (q.there) {
        cx *mine = sums.data() + omp_get_thread_num() * TOGETHER * each;
        std::fill(mine, mine + n * each, cx{});
#pragma omp for schedule(static) collapse(2)
        for (int64_t b = 0; b < batches; ++b)
          for (int64_t i = 0; i < n; i += step) {
            rows.at(b);
            rows.there(in, mine + i * each, t + i, std::min(step, n - i), each);
          }
        cx *to = q.back ? sums.data() : out + t * each;
#pragma omp for schedule(static)
        for (int64_t j = 0; j < n * each; ++j) {
          cx sum{};
          for (int k = 0; k < threads; ++k)
            add(sum, sums[k * TOGETHER * each + j]);
          to[j] = sum;
        }
      }
      if (q.back) {
#pragma omp for schedule(static)
        for (int64_t b = 0; b < batches; ++b)
          for (int64_t i = 0; i < n; i += step) {
            rows.at(b);
            rows.back(d + i * each, out, t + i, std::min(step, n - i), each);
          }
      }
    }
  }
}

/// The width of the kernel is known to the compiler.
template <int WIDTH = 5> int run(const Samples &q, const cx *in, cx *out) {
  if constexpr (WIDTH > 9) {
    return 1;
  } else {
    if (q.width != WIDTH)
      return run<WIDTH + 1>(q, in, out);
    encode<WIDTH>(q, in, out);
    return 0;
  }
}

} // namespace

// Few samples an image, there, back or both, which then hold no samples outside.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_samples(const cx *in, const cx *, cx *out, cx *, const Samples *q) {
  return run(*q, in, out);
}

namespace {

template <class Act> void each_voxel(int64_t voxels, Act act) {
#pragma omp parallel for schedule(static)
  for (int64_t v = 0; v < voxels; ++v)
    act(v);
}

} // namespace

// What a system couples within a voxel (Within): the factor of its matrix, and the
// inverse, a step of a solver.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_factor(const float *in, const cx *, Half *out, cx *, const Within *q) {
  return !known(q->count,
                [&](auto P) { each_voxel(q->voxels, [&](int64_t v) { factor<P>(*q, in, out, v); }); });
}

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_within(const cx *in, const cx *, cx *out, cx *, const Within *q) {
  const int64_t maps = q->maps * q->voxels, rest = q->pages * q->voxels - maps;
  if (q->part != BACK)
    each_voxel(rest, [&](int64_t i) { behind(*q, in + maps, out + maps, i); });
  return !known(q->count, [&](auto P) {
    each_voxel(q->voxels, [&](int64_t v) { q->part ? halfway<P>(*q, in, out, v) : within<P>(*q, in, out, v); });
  });
}
