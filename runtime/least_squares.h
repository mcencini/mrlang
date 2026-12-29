// Golub-Kahan bidiagonalization with the rotations of Paige & Saunders
// (LSQR, 1982) or Fong & Saunders (LSMR, 2011). Real rotation scalars
// suffice for complex operators. All products use the two original programs.
#pragma once

#include "solvers.h"
#include <limits>

namespace mrlang_solvers {

template <class V>
int64_t least_squares(V &v, const Program &A, const Program &AH, int64_t n, int64_t m,
                      int64_t limit, int64_t check, double damp, double tol, bool mr,
                      double *stats) {
  // Pool order in _least_squares.py. Reuse next U and V for true residuals.
  enum { X, B, H, HB, U, R, P, Q };
  int u = U, r = R, p = P, q = Q;
  auto t = A.buffers;
  auto norm = [&](int i, int64_t size) {
    double sum;
    v.norm(t[i], S0, size);
    v.read(S0, 1, &sum);
    // Underflow of float squares must never certify a zero residual.
    if (sum < std::numeric_limits<real>::min() || !std::isfinite(sum)) {
      const Norm pass{static_cast<const cx *>(t[i])};
      sum = 0;
      for (int64_t j = 0; j < size; ++j)
        pass(j, &sum);
    }
    return std::sqrt(sum);
  };
  auto scale = [&](int i, double f, int64_t size) { v.combine(false, f, t[i], t[i], size); };
  auto add = [&](int i, double f, int j, int64_t size) {
    v.combine(true, f, t[j], t[i], size);
  };
  auto product = [&](const Program &op, int i, int j) {
    stats[&op == &A ? 3 : 4]++;
    return apply(v, op, i, j);
  };
  // Initial normal residual, measured before normalization.
  if (product(AH, B, p))
    return -1;
  double beta = stats[0] = norm(B, m);
  double initial = stats[1] = stats[2] = norm(p, n);
  if (!std::isfinite(initial) || !std::isfinite(beta))
    return -1;
  if (!initial || !beta)
    return 0;
  v.combine(false, 1 / beta, t[B], t[u], m);
  scale(p, 1 / initial, n);
  v.combine(false, 1, t[p], t[H], n);
  double alpha = initial / beta, bar = alpha, phiBar = beta;
  double rho = 1, rhoBar = 1, cBar = 1, sBar = 0, zetaBar = initial;
  for (int64_t k = 1; k <= limit; ++k) {
    if (product(A, p, r))
      return -1;
    add(r, -alpha, u, m);
    std::swap(u, r);
    beta = norm(u, m);
    alpha = 0;
    if (beta) {
      scale(u, 1 / beta, m);
      if (product(AH, u, q))
        return -1;
      add(q, -beta, p, n);
      std::swap(p, q);
      alpha = norm(p, n);
      if (alpha)
        scale(p, 1 / alpha, n);
    }
    const double hat = std::hypot(bar, damp), oldRho = rho;
    rho = std::hypot(hat, beta);
    if (!rho || !std::isfinite(rho) || !std::isfinite(alpha))
      return -1;
    const double c = (mr ? hat : bar) / rho, s = beta / rho, theta = s * alpha;
    if (mr) {
      bar = c * alpha;
      const double oldBar = rhoBar, thetaBar = sBar * rho, temp = cBar * rho;
      rhoBar = std::hypot(temp, theta);
      if (!rhoBar)
        return -1;
      cBar = temp / rhoBar;
      sBar = theta / rhoBar;
      scale(HB, -thetaBar * rho / (oldRho * oldBar), n);
      add(HB, 1, H, n);
      add(X, cBar * zetaBar / (rho * rhoBar), HB, n);
      zetaBar *= -sBar;
    } else {
      // Combined damping and subdiagonal rotations, with signed bar.
      add(X, c * phiBar / rho, H, n);
      phiBar *= hat ? s * bar / hat : 0;
      bar = hat ? -hat * alpha / rho : 0;
    }
    const bool end = !alpha || k == limit;
    if (end || k % check == 0) {
      if (product(A, X, r))
        return -1;
      add(r, -1, B, m);
      stats[0] = norm(r, m);
      if (product(AH, r, q))
        return -1;
      add(q, damp * damp, X, n);
      stats[1] = norm(q, n);
      if (!std::isfinite(stats[0]) || !std::isfinite(stats[1]))
        return -1;
      if (end || stats[1] <= tol * initial)
        return k;
    }
    scale(H, -theta / rho, n);
    add(H, 1, p, n);
  }
  return -1;
}

} // namespace mrlang_solvers
