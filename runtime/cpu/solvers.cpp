// The solvers of ../solvers.h on the CPU, on PyTorch's OpenMP threads
// (the library is linked without an OpenMP runtime, as the NUFFT module is).
//
// Sums are taken in double over the parts of a fixed split, so that a result
// does not depend on the number of threads.

#include "../layers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_solvers;

namespace {

constexpr int64_t PART = 1 << 13; // entries
constexpr int64_t RUN = 512;      // groups shrunk at a time

struct Cpu : Passes<Cpu> {
  int threads;
  double slots[SLOTS] = {};

  explicit Cpu(int count) : threads(count) {}

  /// Sums are in the precision of the arrays within a part, in double over the parts.
  template <class P>
  void run(P pass, int64_t n, std::array<int, P::In> in, std::array<int, P::Out> out, bool add) {
    if constexpr (P::In > 0) {
      double values[P::In];
      for (int k = 0; k < P::In; ++k)
        values[k] = slots[in[k]];
      pass.prepare(values);
    }
    const int64_t parts = (n + PART - 1) / PART;
    double total[P::Out + 1] = {};
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : total) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k) {
      const P mine = pass; // what the compiler can keep in registers
      const int64_t end = std::min(n, (k + 1) * PART);
      real s[P::Out + 1] = {};
#pragma omp simd reduction(+ : s)
      for (int64_t i = k * PART; i < end; ++i)
        mine(i, s);
      for (int o = 0; o < P::Out; ++o)
        total[o] += s[o];
    }
    for (int o = 0; o < P::Out; ++o)
      slots[out[o]] = total[o] + (add ? slots[out[o]] : 0.0);
  }

  void read(int slot, int count, double *out) { std::copy_n(slots + slot, count, out); }
  void clear(int slot, int count) { std::fill_n(slots + slot, count, 0.0); }
  void same(int from, int to) { slots[to] = slots[from]; }
  double *parts(int slot, int64_t, int32_t &count) {
    count = 1;
    return slots + slot;
  }
  void zero(void *out, int64_t n) {
    const int64_t parts = (n + PART - 1) / PART;
#pragma omp parallel for num_threads(threads) schedule(static) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k)
      std::memset(static_cast<cx *>(out) + k * PART, 0,
                  std::min(PART, n - k * PART) * sizeof(cx));
  }

  // --- soft thresholding --------------------------------------------------------------

  /// f(first entry, count, stride) on runs of kept indices, in parallel.
  template <class F> void runs(const Layout &l, F f) {
    const int64_t pieces = (l.kept[1] + RUN - 1) / RUN, all = l.kept[0] * pieces;
#pragma omp parallel for num_threads(threads) schedule(static) if (all > 1)
    for (int64_t k = 0; k < all; ++k) {
      const int64_t from = k % pieces * RUN;
      f(k / pieces * l.kept_stride[0] + from * l.kept_stride[1], std::min(RUN, l.kept[1] - from),
        l.kept_stride[1]);
    }
  }

  /// g(offset) for the entries that share a magnitude.
  template <class G> static void joint(const Layout &l, G g) {
    for (int64_t a = 0; a < l.joint[0]; ++a)
      for (int64_t b = 0; b < l.joint[1]; ++b)
        g(a * l.joint_stride[0] + b * l.joint_stride[1]);
  }

  /// f(first entry, count, stride) with a stride of one known to the
  /// compiled code where it is one, as it mostly is.
  template <class F> void strided(const Layout &l, F f) {
    if (l.kept_stride[1] == 1)
      runs(l, [&](int64_t at, int64_t count, int64_t) {
        f(at, count, std::integral_constant<int64_t, 1>{});
      });
    else
      runs(l, f);
  }

  /// z = the shrunk z, in place.
  void shrink(void *z_, double t, const Layout &l) {
    auto *z = static_cast<cx *>(z_);
    const real tf = static_cast<real>(t);
    strided(l, [=, &l](int64_t at, int64_t count, auto stride) {
      real m[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          m[i] += square<real>(z[at + o + i * stride]);
      });
      kept(m, tf, count);
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          z[at + o + i * stride] = (1 - m[i]) * z[at + o + i * stride];
      });
    });
  }

  /// c = t / max(|w|, t) from |w|^2: shrinking w by t leaves (1 - c) w.
  static void kept(real *m, real t, int64_t count) {
#pragma omp simd
    for (int64_t i = 0; i < count; ++i)
      m[i] = t / std::max(std::sqrt(m[i]), t);
  }

  /// z = the shrunk w and u = w - z;  with `ahead`, z = z - u already.
  void shrink(Relaxed w, bool ahead, double t, const Layout &l) {
    split(w, w.z, w.u, ahead ? real(2) : real(1), t, l);
  }

  /// z = the shrunk w and, unless it is null, u = w - z.
  template <class W> void shrink(W w, void *z, void *u, double t, const Layout &l) {
    if (u)
      return split(w, static_cast<cx *>(z), static_cast<cx *>(u), 1, t, l);
    gather(w, static_cast<cx *>(z), t, l, [](cx *z, int64_t j, real c) { z[j] = (1 - c) * z[j]; });
  }

  template <class W> void split(W w, cx *z, cx *u, real k, double t, const Layout &l) {
    gather(w, u, t, l, [=](cx *u, int64_t j, real c) {
      const cx a = u[j];
      z[j] = (1 - k * c) * a;
      u[j] = c * a;
    });
  }

  /// to = w, and then f(to, entry, c) for c = t / max(|w|, t).
  template <class W, class F> void gather(W w, cx *to, double t, const Layout &l, F f) {
    const real tf = static_cast<real>(t);
    strided(l, [=, &l](int64_t at, int64_t count, auto stride) {
      real m[RUN] = {};
      joint(l, [&](int64_t o) {
        const W mine = w;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const int64_t j = at + o + i * stride;
          const cx a = mine(j);
          to[j] = a;
          m[i] += square<real>(a);
        }
      });
      kept(m, tf, count);
      joint(l, [&](int64_t o) {
        const F mine = f;
        cx *const out = to;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          mine(out, at + o + i * stride, m[i]);
      });
    });
  }

  /// z = the derivative of the shrinkage by t, applied to z:
  /// (1 - c) z + c p <p, z> / |p|^2 with c = t / |w| where |w| > t, and zero
  /// elsewhere.  p is the shrinkage's argument w, or, with `lift` = t, what it
  /// returned, which is as long as w less t.  To `slot`, unless negative, the
  /// derivative by t of Re <z, the shrunk w>, for z as given.
  void tangent(void *z_, void *point_, double t, double lift, const Layout &l, int slot) {
    auto *z = static_cast<real *>(z_);
    auto *p = static_cast<const real *>(point_);
    const real tf = static_cast<real>(t), more = static_cast<real>(lift);
    const int64_t pieces = (l.kept[1] + RUN - 1) / RUN, all = l.kept[0] * pieces;
    double total = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(- : total) if (all > 1)
    for (int64_t k = 0; k < all; ++k) {
      const int64_t from = k % pieces * RUN, s = l.kept_stride[1];
      const int64_t at = k / pieces * l.kept_stride[0] + from * s;
      const int64_t count = std::min(RUN, l.kept[1] - from);
      real m[RUN], d[RUN], sum = 0;
      std::fill_n(m, count, real(0));
      std::fill_n(d, count, real(0));
      joint(l, [&](int64_t o) {
        for (int64_t i = 0; i < count; ++i) {
          const int64_t j = 2 * (at + o + i * s);
          m[i] += p[j] * p[j] + p[j + 1] * p[j + 1];
          d[i] += p[j] * z[j] + p[j + 1] * z[j + 1];
        }
      });
      for (int64_t i = 0; i < count; ++i) {
        const real length = std::sqrt(m[i]), size = length + more;
        const bool on = length > 0 && size > tf;
        sum += on ? d[i] / length : real(0);
        d[i] = on ? tf / size * d[i] / m[i] : real(0);
        m[i] = on ? 1 - tf / size : real(0);
      }
      total -= sum;
      joint(l, [&](int64_t o) {
        for (int64_t i = 0; i < count; ++i) {
          const int64_t j = 2 * (at + o + i * s);
          z[j] = m[i] * z[j] + d[i] * p[j];
          z[j + 1] = m[i] * z[j + 1] + d[i] * p[j + 1];
        }
      });
    }
    if (slot >= 0)
      slots[slot] = total;
  }

  /// f(entry, c) for the shrinkage (1 - c) w of w by t.
  template <class F> void shrunk(const cx *w, double t, const Layout &l, F f) {
    const real tf = static_cast<real>(t);
    strided(l, [=, &l](int64_t at, int64_t count, auto stride) {
      real m[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          m[i] += square<real>(w[at + o + i * stride]);
      });
      kept(m, tf, count);
      joint(l, [&](int64_t o) {
        const F mine = f;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          mine(at + o + i * stride, m[i]);
      });
    });
  }

  /// f(entry, {m, e}) for the derivative m w + e p of the shrinkage by t at p,
  /// applied to w: that of `tangent` with nothing written.
  template <class F>
  void leaning(const cx *w, const cx *p, double t, const Layout &l, F f) {
    const real tf = static_cast<real>(t);
    strided(l, [=, &l](int64_t at, int64_t count, auto stride) {
      real m[RUN] = {}, d[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const cx a = p[at + o + i * stride];
          m[i] += square<real>(a);
          d[i] += dot<real>(a, w[at + o + i * stride]);
        }
      });
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        const real size = std::sqrt(m[i]);
        const bool on = size > tf;
        d[i] = on ? tf / size * d[i] / m[i] : real(0);
        m[i] = on ? 1 - tf / size : real(0);
      }
      joint(l, [&](int64_t o) {
        const F mine = f;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          mine(at + o + i * stride, cx{m[i], d[i]});
      });
    });
  }

  /// The entries from `lo` to `hi` of a pass of common/differences.h, on the
  /// calling thread; returns their sum.  Along a row of the innermost
  /// differentiated axis the neighbours stay at the same distance, but for the
  /// first and the last entry of that axis.
  template <class P> static double stretch(const P &pass, const Grid &grid, int64_t lo, int64_t hi) {
    constexpr int D = P::Rank;
    const int64_t inner = grid.stride[D - 1], last = grid.size[D - 1], row = inner * last;
    double total = 0;
    for (int64_t i = lo, end; i < hi; i = end) {
      const int64_t place = i % row, at = place / inner;
      const bool edge = at == 0 || at == last - 1;
      end = std::min(hi, i - place + (edge ? at + 1 : last - 1) * inner);
      Near<D> beside;
      for (int k = 0; k < D; ++k)
        beside.set(k, i / grid.stride[k] % grid.size[k], grid.size[k], grid.stride[k]);
      const P mine = pass;
      real s[P::Out + 1] = {};
#pragma omp simd reduction(+ : s)
      for (int64_t j = i; j < end; ++j)
        mine(j, beside, s);
      total += s[0];
    }
    return total;
  }

  template <class P> void near(P pass, const Grid &grid, int64_t n, int slot) {
    const int64_t parts = (n + PART - 1) / PART;
    double total = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : total) if (parts > 1)
    for (int64_t part = 0; part < parts; ++part)
      total += stretch(pass, grid, part * PART, std::min(n, (part + 1) * PART));
    if (P::Out)
      slots[slot] = total;
  }

  // --- the rest -------------------------------------------------------------------------

  int low_rank(void *f, void *z, int rank, const int64_t *table, int block, double t,
               void *room) {
    using Fn = const char *(*)(void *, int, const int64_t *, int, float, void *, int);
    return reinterpret_cast<Fn>(f)(z, rank, table, block, static_cast<float>(t), room,
                                    threads) !=
           nullptr;
  }

  int wavelet(void *f, void *c, int rank, const int64_t *stride, const void *steps, int64_t count,
              const float *filters, int taps, int mode) {
    using Fn = const char *(*)(void *, int, const int64_t *, const void *, int64_t, const float *,
                               int, int, int);
    return reinterpret_cast<Fn>(f)(c, rank, stride, steps, count, filters, taps, mode,
                                   threads) != nullptr;
  }

  /// out[(i + sign shift) mod shape] = in[i], for arrays whose last axis is
  /// contiguous.
  void roll(const void *in, const int64_t *from, void *out, const int64_t *into, int rank,
            const int64_t *shape, const int64_t *shift, int sign) {
    const int64_t last = shape[rank - 1];
    const int64_t s = ((sign * shift[rank - 1]) % last + last) % last;
    int64_t rows = 1;
    for (int k = 0; k < rank - 1; ++k)
      rows *= shape[k];
#pragma omp parallel for num_threads(threads) schedule(static) if (rows * last > 2 * PART)
    for (int64_t row = 0; row < rows; ++row) {
      int64_t rest = row;
      const cx *a = static_cast<const cx *>(in);
      cx *b = static_cast<cx *>(out);
      for (int k = rank - 2; k >= 0; --k) {
        const int64_t i = rest % shape[k];
        rest /= shape[k];
        a += i * from[k];
        b += ((i + sign * shift[k]) % shape[k] + shape[k]) % shape[k] * into[k];
      }
      std::memcpy(b + s, a, (last - s) * sizeof(cx));
      std::memcpy(b, a + (last - s), s * sizeof(cx));
    }
  }
};

} // namespace

#define EXPORT extern "C" MRLANG_EXPORT

EXPORT int64_t mrlang_cpu_cg(const System *K, int64_t n, int started, double tol, int64_t iters,
                             int64_t check, int threads) {
  Cpu v{threads};
  return cg(v, *K, n, started, tol, iters, check);
}

EXPORT void mrlang_cpu_adam(void *x, void *m, void *v, const void *g, const void *w, int64_t n,
                            int wide,
                            double beta1, double beta2, double step, double eps, int64_t t,
                            int threads) {
  Cpu c{threads};
  if (wide)
    c.run(adam<double>(x, m, v, g, w, beta1, beta2, step, eps, t), n, {}, {}, false);
  else
    c.run(adam<float>(x, m, v, g, w, beta1, beta2, step, eps, t), n, {}, {}, false);
}

EXPORT double mrlang_cpu_power(const Program *A, int64_t n, int64_t iters, int threads) {
  Cpu v{threads};
  return power(v, *A, n, iters);
}

EXPORT int64_t mrlang_cpu_fista(Fista *f, int threads) {
  Cpu v{threads};
  return fista(v, *f);
}

EXPORT int64_t mrlang_cpu_admm(Admm *f, int threads) {
  Cpu v{threads};
  return admm(v, *f);
}

EXPORT int64_t mrlang_cpu_gauss_newton(Newton *f, int threads) {
  Cpu v{threads};
  return gauss_newton(v, *f);
}

EXPORT int64_t mrlang_cpu_layer(Layer *f, int threads) {
  Cpu v{threads};
  return layer(v, *f);
}
