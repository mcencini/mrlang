// Restarted GMRES for the fixed complex64 CPU program in _gmres.py.
// All workspace belongs to the caller. A small SVD solve is delegated to
// the same LAPACK path as the PyTorch loop, once per restart cycle.
#pragma once

#include "../solvers.h"

namespace mrlang_solvers {

struct GMRESStats {
  double initial, residual;
  int64_t cycles, breakdown;
};

using GMRESProject = int (*)(int64_t steps, double beta);

template <class V>
int64_t gmres(V &v, const Program &A, int64_t n, int64_t width, int64_t limit, double tol,
              Complex<double> *basis, Complex<double> *h, Complex<double> *coeff,
              GMRESProject project, GMRESStats &stats) {
  using Z = Complex<double>;
  if (width < 1 || width > 128 || width > n || limit < 1 ||
      n > std::numeric_limits<int64_t>::max() / (width + 1))
    return -1;

  enum { X, B, DIRECTION, PRODUCT };
  auto *x = static_cast<cx *>(A.buffers[X]);
  auto *b = static_cast<const cx *>(A.buffers[B]);
  auto *direction = static_cast<cx *>(A.buffers[DIRECTION]);
  auto *product = static_cast<const cx *>(A.buffers[PRODUCT]);
  // One spare row for the current residual and Arnoldi work vector.
  Z *r = basis + width * n;
  auto norm = [&] {
    double sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int64_t i = 0; i < n; ++i)
      sum += square<double>(r[i]);
    return std::sqrt(sum);
  };

  for (int64_t i = 0; i < n; ++i)
    r[i] = {b[i].x, b[i].y};
  stats = {norm(), 0, 0, 0};
  stats.residual = stats.initial;
  if (!std::isfinite(stats.initial))
    return -2;

  int64_t iterations = 0;
  while (iterations < limit && stats.residual > tol * stats.initial && !stats.breakdown) {
    ++stats.cycles;
    const int64_t count = std::min(width, limit - iterations);
    std::fill_n(h, (width + 1) * width, Z{});
    double beta = stats.residual;
    int64_t steps = 0;
    for (int64_t j = 0; j < count; ++j) {
      Z *q = basis + j * n;
      for (int64_t i = 0; i < n; ++i) {
        q[i] = {r[i].x / beta, r[i].y / beta};
        direction[i] = {float(q[i].x), float(q[i].y)};
      }
      if (apply(v, A, DIRECTION, PRODUCT))
        return -1;
      ++steps;
      for (int64_t i = 0; i < n; ++i)
        r[i] = {product[i].x, product[i].y};
      const double scale = norm();
      if (!std::isfinite(scale))
        return -3;

      // Classical Gram-Schmidt twice. Measure all inner products
      // against the same vector before each subtraction pass.
      for (int pass = 0; pass < 2; ++pass) {
        for (int64_t k = 0; k <= j; ++k) {
          const Z *row = basis + k * n;
          double re = 0, im = 0;
#pragma omp simd reduction(+ : re, im)
          for (int64_t i = 0; i < n; ++i) {
            const Z t = conj(row[i]) * r[i];
            re += t.x;
            im += t.y;
          }
          coeff[k] = {re, im};
          h[k * width + j] = h[k * width + j] + coeff[k];
        }
        for (int64_t k = 0; k <= j; ++k) {
          const Z *row = basis + k * n;
          for (int64_t i = 0; i < n; ++i)
            r[i] = r[i] - coeff[k] * row[i];
        }
      }
      beta = norm();
      h[(j + 1) * width + j] = {beta, 0};
      if (beta <= 32 * std::numeric_limits<double>::epsilon() * scale) {
        stats.breakdown = 1;
        break;
      }
    }

    // coeff now holds the solution of the projected least-squares problem.
    if (project(steps, stats.residual))
      return -1;
    iterations += steps;
    for (int64_t i = 0; i < n; ++i)
      r[i] = {x[i].x, x[i].y};
    for (int64_t k = 0; k < steps; ++k) {
      const Z *row = basis + k * n;
      for (int64_t i = 0; i < n; ++i)
        r[i] = r[i] + coeff[k] * row[i];
    }
    for (int64_t i = 0; i < n; ++i)
      x[i] = {float(r[i].x), float(r[i].y)};
    // Check the rounded iterate, even on an invariant subspace.
    if (apply(v, A, X, PRODUCT))
      return -1;
    for (int64_t i = 0; i < n; ++i)
      r[i] = {double(b[i].x) - product[i].x, double(b[i].y) - product[i].y};
    stats.residual = norm();
    if (!std::isfinite(stats.residual))
      return -4;
  }
  return iterations;
}

} // namespace mrlang_solvers
