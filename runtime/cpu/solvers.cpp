// The vector passes of ../solvers.h on the CPU, on PyTorch's OpenMP threads
// (the library is linked without an OpenMP runtime, as the NUFFT module is).
//
// Sums are taken in double over the parts of a fixed split, so that a result
// does not depend on the number of threads.

#include "../solvers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

using namespace mrlang_solvers;

namespace {

constexpr int64_t PART = 1 << 14; // floats
constexpr int64_t RUN = 512;      // groups shrunk at a time

struct Cpu {
  int threads;
  double rs = 0, next = 0, pq = 0, size = 0;
  float step = 0;
  enum { S0, S1, S2, S3, S4, SLOTS };
  double slots[SLOTS] = {};

  template <class F> void each(int64_t n, F f) {
    const int64_t m = 2 * n, parts = (m + PART - 1) / PART;
#pragma omp parallel for num_threads(threads) schedule(static) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k)
      f(k * PART, std::min(m, (k + 1) * PART));
  }

  template <class F> double sum(int64_t n, F f) {
    const int64_t m = 2 * n, parts = (m + PART - 1) / PART;
    double total = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : total) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k)
      total += f(k * PART, std::min(m, (k + 1) * PART));
    return total;
  }

  void combine(bool add, double factor, void *in, void *out, int64_t n) {
    auto *a = static_cast<const float *>(in);
    auto *b = static_cast<float *>(out);
    const float f = static_cast<float>(factor);
    each(n, [=](int64_t i, int64_t end) {
      if (add)
        for (; i < end; ++i)
          b[i] += f * a[i];
      else if (f == 0) // whatever a holds: the array may be new
        std::fill(b + i, b + end, 0.0f);
      else
        for (; i < end; ++i)
          b[i] = f * a[i];
    });
  }

  /// size = |r|^2;  r -= q + rho t + lam x.
  void residual(void *x_, void *r_, void *q_, void *t_, double rho, double lam, int64_t n) {
    auto *x = static_cast<const float *>(x_), *q = static_cast<const float *>(q_);
    auto *t = static_cast<const float *>(t_);
    auto *r = static_cast<float *>(r_);
    const float l = static_cast<float>(lam), h = static_cast<float>(rho);
    size = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int64_t j = i; j < end; ++j) {
        s += r[j] * r[j];
        r[j] -= q[j] + l * x[j];
      }
      if (t)
#pragma omp simd
        for (int64_t j = i; j < end; ++j)
          r[j] -= h * t[j];
      return static_cast<double>(s);
    });
  }

  void start(void *r_, void *p_, bool started, int64_t n) {
    auto *r = static_cast<const float *>(r_);
    auto *p = static_cast<float *>(p_);
    rs = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int64_t j = i; j < end; ++j) {
        p[j] = r[j];
        s += r[j] * r[j];
      }
      return static_cast<double>(s);
    });
    if (!started)
      size = rs;
  }

  void curvature(void *p_, void *q_, void *t_, double rho, double lam, int64_t n) {
    auto *p = static_cast<const float *>(p_), *t = static_cast<const float *>(t_);
    auto *q = static_cast<float *>(q_);
    const float l = static_cast<float>(lam), h = static_cast<float>(rho);
    pq = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
      if (t) {
#pragma omp simd reduction(+ : s)
        for (int64_t j = i; j < end; ++j) {
          q[j] += h * t[j] + l * p[j];
          s += p[j] * q[j];
        }
      } else if (l == 0) {
#pragma omp simd reduction(+ : s)
        for (int64_t j = i; j < end; ++j)
          s += p[j] * q[j];
      } else {
#pragma omp simd reduction(+ : s)
        for (int64_t j = i; j < end; ++j) {
          q[j] += l * p[j];
          s += p[j] * q[j];
        }
      }
      return static_cast<double>(s);
    });
  }

  void reduce(void *r_, void *q_, int64_t n) {
    auto *r = static_cast<float *>(r_);
    auto *q = static_cast<const float *>(q_);
    const float a = step = pq > 0 ? static_cast<float>(rs / pq) : 0.0f;
    next = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int64_t j = i; j < end; ++j) {
        r[j] -= a * q[j];
        s += r[j] * r[j];
      }
      return static_cast<double>(s);
    });
  }

  bool converged(double tol) { return next <= tol * tol * size; }

  void turn(void *x_, void *r_, void *p_, bool last, int64_t n) {
    auto *x = static_cast<float *>(x_), *p = static_cast<float *>(p_);
    auto *r = static_cast<const float *>(r_);
    const float a = step, b = rs > 0 ? static_cast<float>(next / rs) : 0.0f;
    rs = next;
    each(n, [=](int64_t i, int64_t end) {
      if (last)
#pragma omp simd
        for (int64_t j = i; j < end; ++j)
          x[j] += a * p[j];
      else
#pragma omp simd
        for (int64_t j = i; j < end; ++j) {
          x[j] += a * p[j];
          p[j] = r[j] + b * p[j];
        }
    });
  }

  // --- sums the loops read ---------------------------------------------------------

  void norm(void *x_, int slot, int64_t n) {
    auto *x = static_cast<const float *>(x_);
    slots[slot] = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int64_t j = i; j < end; ++j)
        s += x[j] * x[j];
      return static_cast<double>(s);
    });
  }

  void normalize(void *x, void *y, int slot, int64_t n) {
    combine(false, slots[slot] > 0 ? 1.0 / std::sqrt(slots[slot]) : 0.0, x, y, n);
  }

  void read(int slot, int count, double *out) { std::copy_n(slots + slot, count, out); }

  void clear() { slots[S0] = slots[S1] = slots[S2] = 0; }

  void distance(void *a_, void *b_, int slot, int64_t n) {
    auto *a = static_cast<const float *>(a_), *b = static_cast<const float *>(b_);
    slots[slot] = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int64_t j = i; j < end; ++j)
        s += (a[j] - b[j]) * (a[j] - b[j]);
      return static_cast<double>(s);
    });
  }

  void replace(void *fresh, void *old, int slot, int64_t n) {
    distance(fresh, old, slot, n);
    combine(false, 1.0, fresh, old, n);
  }

  void measure(void *gx_, void *z_, int64_t n) {
    auto *g = static_cast<const float *>(gx_), *z = static_cast<const float *>(z_);
    const int64_t m = 2 * n, parts = (m + PART - 1) / PART;
    double r2 = 0, x2 = 0, z2 = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : r2, x2, z2)           \
    if (parts > 1)
    for (int64_t k = 0; k < parts; ++k) {
      float a = 0, b = 0, c = 0;
      const int64_t end = std::min(m, (k + 1) * PART);
#pragma omp simd reduction(+ : a, b, c)
      for (int64_t j = k * PART; j < end; ++j) {
        a += (g[j] - z[j]) * (g[j] - z[j]);
        b += g[j] * g[j];
        c += z[j] * z[j];
      }
      r2 += a, x2 += b, z2 += c;
    }
    slots[S0] += r2, slots[S1] += x2, slots[S2] += z2;
  }

  // --- updates ----------------------------------------------------------------------

  /// z -= step (g - b)
  void descend(void *z_, void *g_, void *b_, double step, int64_t n) {
    auto *z = static_cast<float *>(z_);
    auto *g = static_cast<const float *>(g_), *b = static_cast<const float *>(b_);
    const float f = static_cast<float>(step);
    each(n, [=](int64_t i, int64_t end) {
#pragma omp simd
      for (int64_t j = i; j < end; ++j)
        z[j] -= f * (g[j] - b[j]);
    });
  }

  /// x = c x + d y
  void mix(void *x_, void *y_, double c, double d, int64_t n) {
    auto *x = static_cast<float *>(x_);
    auto *y = static_cast<const float *>(y_);
    const float cf = static_cast<float>(c), df = static_cast<float>(d);
    each(n, [=](int64_t i, int64_t end) {
#pragma omp simd
      for (int64_t j = i; j < end; ++j)
        x[j] = cf * x[j] + df * y[j];
    });
  }

  /// r = b + rho (p - q), q possibly absent
  void gap(void *b_, void *p_, void *q_, double rho, void *r_, int64_t n) {
    auto *b = static_cast<const float *>(b_), *p = static_cast<const float *>(p_);
    auto *q = static_cast<const float *>(q_);
    auto *r = static_cast<float *>(r_);
    const float h = static_cast<float>(rho);
    each(n, [=](int64_t i, int64_t end) {
      if (q)
#pragma omp simd
        for (int64_t j = i; j < end; ++j)
          r[j] = b[j] + h * (p[j] - q[j]);
      else
#pragma omp simd
        for (int64_t j = i; j < end; ++j)
          r[j] = b[j] + h * p[j];
    });
  }

  /// u += a g + old z;  z = u.  g may be z.
  void absorb(void *u_, void *z_, void *g_, double a, double old, int64_t n) {
    auto *u = static_cast<float *>(u_), *z = static_cast<float *>(z_);
    auto *g = static_cast<const float *>(g_);
    const float af = static_cast<float>(a), of = static_cast<float>(old);
    each(n, [=](int64_t i, int64_t end) {
#pragma omp simd
      for (int64_t j = i; j < end; ++j)
        z[j] = u[j] += af * g[j] + of * z[j];
    });
  }

  void clamp(void *z_, int64_t n) {
    auto *z = static_cast<float *>(z_);
    each(n, [=](int64_t i, int64_t end) {
#pragma omp simd
      for (int64_t j = i; j < end; ++j)
        z[j] = z[j] < 0 ? 0.0f : z[j];
    });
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

  /// With u: w = u + a g + old z, z = the shrunk w, u = w - z.  Without: z is
  /// shrunk in place.  g may be z.
  void shrink(void *u_, void *z_, void *g_, double a, double old, double t, const Layout &l) {
    auto *u = static_cast<float *>(u_), *z = static_cast<float *>(z_);
    auto *g = static_cast<const float *>(g_);
    const float af = static_cast<float>(a), of = static_cast<float>(old);
    const float tf = static_cast<float>(t);
    runs(l, [=, &l](int64_t at, int64_t count, int64_t s) {
      float m[RUN];
      std::fill_n(m, count, 0.0f);
      // A stride of one is by far the usual case: let the compiler see it.
      auto both = [&](auto stride) {
        joint(l, [&](int64_t o) {
          float *__restrict w = (u ? u : z) + 2 * (at + o);
          if (u) {
            const float *zz = z + 2 * (at + o), *gg = g + 2 * (at + o);
#pragma omp simd
            for (int64_t i = 0; i < count; ++i) {
              const int64_t j = 2 * i * stride;
              w[j] += af * gg[j] + of * zz[j];
              w[j + 1] += af * gg[j + 1] + of * zz[j + 1];
            }
          }
#pragma omp simd
          for (int64_t i = 0; i < count; ++i) {
            const int64_t j = 2 * i * stride;
            m[i] += w[j] * w[j] + w[j + 1] * w[j + 1];
          }
        });
        // c = t / max(|w|, t):  z = (1 - c) w  and  u = c w.
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          m[i] = tf / std::max(std::sqrt(m[i]), tf);
        joint(l, [&](int64_t o) {
          float *__restrict zz = z + 2 * (at + o);
          float *uu = u + (u ? 2 * (at + o) : 0);
          if (u) {
#pragma omp simd
            for (int64_t i = 0; i < count; ++i) {
              const int64_t j = 2 * i * stride;
              const float x = uu[j], y = uu[j + 1], c = m[i];
              zz[j] = (1 - c) * x, zz[j + 1] = (1 - c) * y;
              uu[j] = c * x, uu[j + 1] = c * y;
            }
          } else {
#pragma omp simd
            for (int64_t i = 0; i < count; ++i) {
              const int64_t j = 2 * i * stride;
              zz[j] *= 1 - m[i], zz[j + 1] *= 1 - m[i];
            }
          }
        });
      };
      if (s == 1)
        both(std::integral_constant<int64_t, 1>{});
      else
        both(s);
    });
  }

  /// z = the derivative of the shrinkage by t, at `point`, applied to z:
  /// (1 - c) z + c p <p, z> / |p|^2 where |p| > t, and zero elsewhere.
  void tangent(void *z_, void *point_, double t, const Layout &l) {
    auto *z = static_cast<float *>(z_);
    auto *p = static_cast<const float *>(point_);
    const float tf = static_cast<float>(t);
    runs(l, [=, &l](int64_t at, int64_t count, int64_t s) {
      float m[RUN], d[RUN];
      std::fill_n(m, count, 0.0f);
      std::fill_n(d, count, 0.0f);
      joint(l, [&](int64_t o) {
        for (int64_t i = 0; i < count; ++i) {
          const int64_t j = 2 * (at + o + i * s);
          m[i] += p[j] * p[j] + p[j + 1] * p[j + 1];
          d[i] += p[j] * z[j] + p[j + 1] * z[j + 1];
        }
      });
      for (int64_t i = 0; i < count; ++i) {
        const float size = std::sqrt(m[i]);
        d[i] = size > tf ? tf / size * d[i] / m[i] : 0.0f;
        m[i] = size > tf ? 1 - tf / size : 0.0f;
      }
      joint(l, [&](int64_t o) {
        for (int64_t i = 0; i < count; ++i) {
          const int64_t j = 2 * (at + o + i * s);
          z[j] = m[i] * z[j] + d[i] * p[j];
          z[j + 1] = m[i] * z[j + 1] + d[i] * p[j + 1];
        }
      });
    });
  }

  // --- the rest -------------------------------------------------------------------------

  int low_rank(void *f, void *z, int rank, const int64_t *table, int block, double t) {
    using Fn = const char *(*)(void *, int, const int64_t *, int, float, int);
    return reinterpret_cast<Fn>(f)(z, rank, table, block, static_cast<float>(t), threads) !=
           nullptr;
  }

  /// out[(i + sign shift) mod shape] = in[i]
  void roll(void *in_, void *out_, int rank, const int64_t *shape, const int64_t *shift, int sign) {
    auto *in = static_cast<const float *>(in_);
    auto *out = static_cast<float *>(out_);
    const int64_t last = shape[rank - 1];
    const int64_t s = ((sign * shift[rank - 1]) % last + last) % last;
    int64_t rows = 1;
    for (int k = 0; k < rank - 1; ++k)
      rows *= shape[k];
#pragma omp parallel for num_threads(threads) schedule(static) if (rows * last > PART)
    for (int64_t row = 0; row < rows; ++row) {
      int64_t rest = row, to = 0, stride = 1;
      for (int k = rank - 2; k >= 0; --k) {
        const int64_t i = rest % shape[k];
        rest /= shape[k];
        to += ((i + sign * shift[k]) % shape[k] + shape[k]) % shape[k] * stride;
        stride *= shape[k];
      }
      const float *a = in + 2 * row * last;
      float *b = out + 2 * to * last;
      std::memcpy(b + 2 * s, a, 2 * (last - s) * sizeof(float));
      std::memcpy(b, a + 2 * (last - s), 2 * s * sizeof(float));
    }
  }
};

} // namespace

#define EXPORT extern "C" __attribute__((visibility("default")))

EXPORT int64_t mrlang_cpu_cg(const System *K, int64_t n, int started, double tol, int64_t iters,
                             int64_t check, int threads) {
  Cpu v{threads};
  return cg(v, *K, n, started, tol, iters, check);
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
