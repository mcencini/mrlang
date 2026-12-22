// The vector passes of ../solvers.h on the CPU, on PyTorch's OpenMP threads
// (the library is linked without an OpenMP runtime, as the NUFFT module is).
//
// Sums are taken in double over the parts of a fixed split, so that a result
// does not depend on the number of threads.

#include "../solvers.h"

#include <algorithm>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_solvers;

namespace {

constexpr int64_t PART = 1 << 14; // floats

struct Cpu {
  int threads;
  double rs = 0, next = 0, pq = 0;
  float step = 0;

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
      else
        for (; i < end; ++i)
          b[i] = f * a[i];
    });
  }

  void residual(void *x_, void *r_, void *q_, double lam, int64_t n) {
    auto *x = static_cast<const float *>(x_), *q = static_cast<const float *>(q_);
    auto *r = static_cast<float *>(r_);
    const float l = static_cast<float>(lam);
    each(n, [=](int64_t i, int64_t end) {
      for (; i < end; ++i)
        r[i] -= q[i] + l * x[i];
    });
  }

  void start(void *r_, void *p_, int64_t n) {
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
  }

  void curvature(void *p_, void *q_, double lam, int64_t n) {
    auto *p = static_cast<const float *>(p_);
    auto *q = static_cast<float *>(q_);
    const float l = static_cast<float>(lam);
    pq = sum(n, [=](int64_t i, int64_t end) {
      float s = 0;
      if (l == 0) {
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

  double residual_norm2() { return next; }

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
};

} // namespace

extern "C" MRLANG_EXPORT int64_t
mrlang_cpu_cg(const Program *A, int64_t n, int started, double lam, double stop, int64_t iters,
              int64_t check, int threads) {
  Cpu v{threads};
  return cg(v, *A, n, started, lam, stop, iters, check);
}
