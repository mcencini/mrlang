// A model's derivative seen by unknown coils, on the host: see ../series.h.

#include "../series.h"

#include "../common/lanes.h"

#include <algorithm>
#include <omp.h>
#include <type_traits>
#include <utility>
#include <vector>

using namespace mrlang_series;

namespace {

constexpr int N = 256; // voxels at a time

const Product &product(const Problem &p) { return *static_cast<const Product *>(p.w); }

template <class W> void run(const Problem &p, const cx *in, cx *out) {
  // By voxels and not by images, as what is gathered is a sum over those.
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < (p.voxels + N - 1) / N; ++b) {
    const int n = int(std::min<int64_t>(N, p.voxels - b * N));
    for (int64_t t = 0; t < p.frames; ++t)
      p.gather & GATHER ? gather<N, W>(p, in, out, t, b * N, n) : images<N, W>(p, in, out, t, b * N, n);
  }
}

// Few samples an image: columns side by side in the lanes of a register.
using mrlang::LANES;
using mrlang::Wide;
using Lane = Complex<Wide>;

Lane operator*(Wide a, Lane b) { return {a * b.x, a * b.y}; }
Lane operator*(float a, Lane b) { return {a * b.x, a * b.y}; }
Wide conj(Wide a) { return a; }

Wide load(const float *from) {
  Wide a;
  std::memcpy(&a, from, sizeof a);
  return a;
}

Lane load(const cx *from) {
  float x[LANES], y[LANES];
  for (int i = 0; i < LANES; ++i)
    x[i] = from[i].x, y[i] = from[i].y;
  return {load(x), load(y)};
}

Wide load(const Half *from) {
  float x[LANES];
  for (int i = 0; i < LANES; ++i)
    x[i] = value(from[i]);
  return load(x);
}

/// exp(-a) (Cephes' expf), for what is not far below zero.
Wide falling(Wide a) {
  Wide n, two;
  for (int i = 0; i < LANES; ++i) {
    a[i] = std::min(std::max(-a[i], -87.f), 88.f);
    n[i] = std::rint(a[i] * 1.44269504088896341f);
  }
  const Wide r = a - n * 0.693359375f + n * 2.12194440e-4f;
  const Wide q = ((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r + 4.1665795894e-2f) * r + 1.6666665459e-1f) * r + 5.0000001201e-1f;
  for (int i = 0; i < LANES; ++i) {
    const int32_t bits = (int32_t(n[i]) + 127) << 23;
    std::memcpy(reinterpret_cast<char *>(&two) + 4 * i, &bits, 4);
  }
  return (q * r * r + r + 1.f) * two;
}

struct Side { // LANES voxels side by side
  using Many = Lane;
  Lane operator()(const cx *from) const { return load(from); }
  Wide operator()(const float *from) const { return load(from); }
  Lane all(cx a) const { return {Wide{} + a.x, Wide{} + a.y}; }
  Wide decay(Wide a) const { return falling(a); }
};

void onto(cx *to, Lane a, int skip) {
  if (skip) { // columns of another thread's
    for (int i = skip; i < LANES; ++i)
      to[i].x += a.x[i], to[i].y += a.y[i];
    return;
  }
  for (int i = 0; i < LANES; ++i)
    to[i].x += a.x[i], to[i].y += a.y[i];
}

/// The pass of a Product, by voxels as `run`.
void run_product(const Problem &p, const cx *in, cx *out) {
  const Product &f = product(p);
  const auto store = [](cx *to, Lane a) {
    for (int i = 0; i < LANES; ++i)
      to[i] = {a.x[i], a.y[i]};
  };
  const auto more = [](cx *to, Lane a) { onto(to, a, 0); };
  const auto one = [](cx *to, cx a) { *to = a; };
  const auto one_more = [](cx *to, cx a) { add(*to, a); };
#pragma omp parallel for schedule(static)
  for (int64_t b = 0; b < (p.voxels + N - 1) / N; ++b) {
    const int64_t end = std::min<int64_t>((b + 1) * N, p.voxels);
    for (int64_t t = 0; t < p.frames; ++t) {
      int64_t v = b * N;
      for (; v + LANES <= end; v += LANES)
        p.gather & GATHER ? gather(f, p, in, out, t, v, Side{}, more) : images(f, p, in, out, t, v, Side{}, store);
      for (; v < end; ++v)
        p.gather & GATHER ? gather(f, p, in, out, t, v, One{}, one_more) : images(f, p, in, out, t, v, One{}, one);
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

/// LANES columns of an image, those from `done` on: the last ones of an image
/// overlap others where the columns are no multiple.
template <class W, int WIDTH> struct Columns {
  static constexpr bool PRODUCTS = std::is_same_v<W, Product>;
  const Samples &q;
  const Problem &p = q.p;
  Lane *mem, *phase = mem, *image = phase + q.samples, *a = image + q.rows, *b = a + q.grid;
  Lane *grid = b + q.grid, *signal = grid + q.grid + q.width;
  int64_t t, x;
  int skip; // the lanes that another batch has
  Wide on;

  static size_t size(const Samples &q) { return q.samples + (1 + PRODUCTS) * q.rows + 3 * q.grid + q.width; }

  void at(int64_t frame, int64_t b) {
    t = frame, x = std::min(b * LANES, q.columns - LANES);
    skip = int(b * LANES - x);
    Wide lane;
    for (int i = 0; i < LANES; ++i)
      lane[i] = float(x - q.columns / 2 + i), on[i] = i >= skip;
    const float *across = q.across + t * q.samples;
    for (int64_t j = 0; j < q.samples; ++j)
      phase[j] = turn(-across[j] * lane);
  }
  int64_t place(int64_t y) const { return y -= q.rows / 2, y < 0 ? y + q.grid : y; }
  const W *w(int64_t m) const { return static_cast<const W *>(p.w) + (t * p.maps + m) * p.voxels + x; }

  /// The signal in row y; that of a Product is made once for all coils.
  bool known() const { return !PRODUCTS && !p.s; }
  Lane seen(int64_t y) const { return PRODUCTS ? signal[y] : load(p.s + t * p.voxels + y * q.columns + x); }
  void signals() {
    if constexpr (PRODUCTS)
      for (int64_t y = 0; y < q.rows; ++y)
        signal[y] = Factors(product(p), p, t).signal(y * q.columns + x, Side{});
  }

  void there(const cx *z, cx *d) {
    const int64_t nx = q.columns, L = q.grid;
    for (int64_t y = 0; y < q.rows; ++y) {
      Lane sum{};
      if constexpr (PRODUCTS)
        Factors(product(p), p, t).both(z, y * nx + x, Side{}, signal[y], sum);
      else
        for (int64_t m = 0; m < p.maps; ++m)
          sum = sum + load(w(m) + y * nx) * load(z + m * p.voxels + y * nx + x);
      if (known())
        sum = load(z + t * p.voxels + y * nx + x);
      image[y] = (q.roll[y] * on) * sum;
    }
    for (int64_t c = 0; c < p.coils; ++c, d += q.samples) {
      const cx *S = p.S + c * p.voxels + x, *k = z + (p.maps + c) * p.voxels + x;
      std::fill(a + q.rows / 2, a + L - q.rows / 2, Lane{});
      for (int64_t y = 0; y < q.rows; ++y)
        a[place(y)] = load(S + y * nx) * image[y];
      for (int64_t y = 0; !known() && y < q.rows; ++y)
        a[place(y)] = a[place(y)] + (q.roll[y] * on) * (seen(y) * load(k + y * nx));
      const Lane *done = transform(a, b, L, q.turns);
      std::copy(done, done + L, grid);
      std::copy(done, done + q.width, grid + L);
      const float *taps = q.taps + t * q.samples * q.width;
      const int32_t *first = q.first + t * q.samples;
      for (int64_t j = 0; j < q.samples; ++j, taps += q.width) {
        Lane sum{};
        for (int i = 0; i < WIDTH; ++i)
          sum = sum + taps[i] * grid[first[j] + i];
        add(d[j], total(sum * phase[j]));
      }
    }
  }

  void back(const cx *d, cx *z) {
    const int64_t nx = q.columns, L = q.grid;
    signals();
    const float *energy = q.energy ? q.energy + t * q.samples : nullptr;
    std::fill(image, image + q.rows, Lane{});
    for (int64_t c = 0; c < p.coils; ++c, d += q.samples) {
      std::fill(grid, grid + L + q.width, Lane{});
      const float *taps = q.taps + t * q.samples * q.width;
      const int32_t *first = q.first + t * q.samples;
      for (int64_t j = 0; j < q.samples; ++j, taps += q.width) {
        const cx e = energy ? energy[j] * d[j] : d[j];
        const Lane v = Lane{Wide{} + e.x, Wide{} + e.y} * conj(phase[j]);
        for (int i = 0; i < WIDTH; ++i)
          grid[first[j] + i] = grid[first[j] + i] + taps[i] * v;
      }
      for (int64_t i = 0; i < q.width; ++i)
        grid[i] = grid[i] + grid[L + i];
      for (int64_t i = 0; i < L; ++i) // the other sign: the parts swapped
        a[i] = {grid[i].y, grid[i].x};
      const Lane *done = transform(a, b, L, q.turns);
      const cx *S = p.S + c * p.voxels + x;
      cx *k = z + (p.maps + c) * p.voxels + x;
      for (int64_t y = 0; y < q.rows; ++y) {
        const Lane v = done[place(y)], u = (q.roll[y] * on) * Lane{v.y, v.x};
        image[y] = image[y] + conj(load(S + y * nx)) * u;
        if (!known())
          onto(k + y * nx, conj(seen(y)) * u, skip);
      }
    }
    for (int64_t y = 0; known() && y < q.rows; ++y)
      onto(z + t * p.voxels + y * nx + x, image[y], skip);
    if constexpr (PRODUCTS) {
      const Factors w(product(p), p, t);
      for (int64_t y = 0; y < q.rows; ++y)
        w.gather(image[y], signal[y], y * nx + x, Side{},
                 [&](int64_t m, Lane a) { onto(z + m * p.voxels + y * nx + x, a, skip); });
    } else {
      for (int64_t m = 0; m < p.maps; ++m)
        for (int64_t y = 0; y < q.rows; ++y)
          onto(z + m * p.voxels + y * nx + x, conj(load(w(m) + y * nx)) * image[y], skip);
    }
  }
};

/// By columns and not by images: what comes back is a sum over the images, and
/// no two threads write the same voxel.  What goes there each thread sums by
/// itself, over few images at a time.
template <class W, int WIDTH> void encode(const Samples &q, const cx *in, cx *out) {
  const Problem &p = q.p;
  const int64_t batches = (q.columns + LANES - 1) / LANES, each = p.coils * q.samples;
  const int threads = omp_get_max_threads();
  std::vector<cx> sums(q.there ? threads * TOGETHER * each : 0);
#pragma omp parallel num_threads(threads)
  {
    std::vector<char> held(Columns<W, WIDTH>::size(q) * sizeof(Lane) + alignof(Lane));
    const size_t start = (reinterpret_cast<size_t>(held.data()) + alignof(Lane) - 1) & ~(alignof(Lane) - 1);
    Columns<W, WIDTH> columns{q, q.p, reinterpret_cast<Lane *>(start)};
    for (int64_t t = 0; t < p.frames; t += TOGETHER) {
      const int64_t n = std::min(TOGETHER, p.frames - t);
      const cx *d = q.there ? sums.data() : in + t * each;
      if (q.there) {
        cx *mine = sums.data() + omp_get_thread_num() * TOGETHER * each;
        std::fill(mine, mine + n * each, cx{});
#pragma omp for schedule(static) collapse(2)
        for (int64_t b = 0; b < batches; ++b)
          for (int64_t i = 0; i < n; ++i) {
            columns.at(t + i, b);
            columns.there(in, mine + i * each);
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
          for (int64_t i = 0; i < n; ++i) {
            columns.at(t + i, b);
            columns.back(d + i * each, out);
          }
      }
    }
  }
}

/// The width of the kernel is known to the compiler.
template <class W, int WIDTH = 5> int run(const Samples &q, const cx *in, cx *out) {
  if constexpr (WIDTH > 9) {
    return 1;
  } else {
    if (q.width != WIDTH)
      return run<W, WIDTH + 1>(q, in, out);
    encode<W, WIDTH>(q, in, out);
    return 0;
  }
}

} // namespace

// Few samples an image, there, back or both, which then hold no samples outside.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_few_samples(const cx *in, const cx *, cx *out, cx *, const Samples *q) {
  if (q->p.real == PRODUCT)
    return run<Product>(*q, in, out);
  return q->p.real ? run<Half>(*q, in, out) : run<cx>(*q, in, out);
}

// The arrays twice, as a compiled kernel takes them: a step of a solver.
extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cpu_series(const cx *in, const cx *, cx *out, cx *, const Problem *p) {
  if (p->real == PRODUCT)
    return run_product(*p, in, out), 0;
  p->real ? run<Half>(*p, in, out) : run<cx>(*p, in, out);
  return 0;
}

/// Tells Python that `Product` is served, with decays that are not held.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_series_decays() { return 1; }

/// And that `APART` is.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_series_apart() { return 1; }

/// And that `AMPLITUDE` is, for several images of one coil.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_series_together() { return 1; }
