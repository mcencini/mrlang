// Golub-Kahan bidiagonalization with the rotations of Paige & Saunders
// (LSQR, 1982) or Fong & Saunders (LSMR, 2011), the latter as in riesling's
// cxx/gewurz/algo/lsmr.cuh.  Real rotation scalars suffice for complex
// operators. All products use the two original programs.
//
// The vectors are kept as U = beta u and V = alpha v, as the recurrence leaves
// them, so that no pass only divides by a norm.  What the rotations carry from
// step to step lies where the passes run (`Held`): on a card the host waits
// only where it looks whether to stop.
#pragma once

#include "solvers.h"
#include <limits>

namespace mrlang_solvers {

/// a / b, or zero where the bidiagonalization has ended.
MRLANG_HD double quotient(double a, double b) { return b > 0 ? a / b : 0.0; }

/// The numbers of a solve.  An array of doubles for the backends.
struct Held {
  double alpha, beta; // of the last V and U
  double by_v,
      by_u;                    // what their entries are multiplied by before they are squared
  double damp, bar, rho, left; // left: phi bar of LSQR, zeta bar of LSMR
  double rho_bar, c_bar, s_bar;
  double back, step,
      turn;      // hb = h + back hb,  x += step (hb or h),  h = v + turn h
  double normal; // the residual of the normal equations by recurrence
};
constexpr int HELD = sizeof(Held) / sizeof(double);
static_assert(HELD <= NUMBERS);

/// y = a y + b x;  |by y|^2
struct Combined {
  static constexpr int In = 0, Out = 1;
  const cx *x;
  cx *y;
  real a, b, by;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx v = a * y[i] + b * x[i];
    y[i] = v;
    s[0] += square<S>(by * v);
  }
};

/// y = A v / alpha less what of it lies along the U before, x.  In: |by_v V|^2
struct NextU : Combined {
  static constexpr int In = 1;
  static constexpr bool Whole = true;
  const Held *held;
  MRLANG_HD void prepare(const double *in) {
    const double alpha = sqrt(in[0]) / held->by_v;
    a = real(quotient(1, alpha)), b = real(-quotient(alpha, held->beta)), by = real(held->by_u);
  }
};

/// y = A^H u / beta less what of it lies along the V before, x.  In: |by_u U|^2
struct NextV : Combined {
  static constexpr int In = 1;
  static constexpr bool Whole = true;
  const Held *held;
  MRLANG_HD void prepare(const double *in) {
    const double beta = sqrt(in[0]) / held->by_u;
    a = real(quotient(1, beta)), b = real(-quotient(beta, held->alpha)), by = real(held->by_v);
  }
};

/// The rotations of a step.  In: |by_u U|^2, |by_v V|^2
template <bool Mr> struct Rotate {
  static constexpr int In = 2;
  MRLANG_HD void on(const double *in, double *numbers) const {
    Held &h = *reinterpret_cast<Held *>(numbers);
    const double beta = sqrt(in[0]) / h.by_u, alpha = sqrt(in[1]) / h.by_v;
    const double hat = hypot(h.bar, h.damp), rho = hypot(hat, beta);
    const double c = quotient(Mr ? hat : h.bar, rho);
    const double s = quotient(beta, rho), theta = s * alpha;
    if (Mr) {
      const double temp = h.c_bar * rho, rho_bar = hypot(temp, theta);
      h.back = -quotient(h.s_bar * rho * rho, h.rho * h.rho_bar);
      h.c_bar = quotient(temp, rho_bar), h.s_bar = quotient(theta, rho_bar);
      h.step = quotient(h.c_bar * h.left, rho * rho_bar);
      h.left *= -h.s_bar;
      h.normal = fabs(h.left);
      h.rho_bar = rho_bar, h.bar = c * alpha;
    } else {
      // Combined damping and subdiagonal rotations, with signed bar.
      const double phi = c * h.left;
      h.step = quotient(phi, rho);
      h.normal = fabs(theta * phi);
      h.left *= quotient(s * h.bar, hat);
      h.bar = -quotient(hat * alpha, rho);
    }
    h.turn = -quotient(theta, rho);
    h.rho = rho, h.alpha = alpha, h.beta = beta;
  }
};

/// hb = h + back hb;  x += step hb;  h = v + turn h, or without hb (LSQR) that
/// x and h.
template <bool Mr> struct Advance {
  static constexpr int In = 0, Out = 0;
  static constexpr bool Whole = true;
  const Held *held;
  const cx *v;
  cx *h, *hb, *x;
  real back = 0, step = 0, turn = 0, one = 0;
  MRLANG_HD void prepare(const double *) {
    back = real(held->back), step = real(held->step), turn = real(held->turn);
    one = real(quotient(1, held->alpha));
  }
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    // All reads first, see Turn.
    const cx a = h[i], b = v[i], e = x[i];
    if constexpr (Mr) {
      const cx d = a + back * hb[i];
      hb[i] = d;
      x[i] = e + step * d;
    } else {
      x[i] = e + step * a;
    }
    h[i] = one * b + turn * a;
  }
};

/// |by x|^2
struct SizeBy {
  static constexpr int In = 0, Out = 1;
  const cx *x;
  real by;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    s[0] += square<S>(by * x[i]);
  }
};

/// What a solve reports, from the two original programs.  Buffers by number: r
/// and q are for the residual and its image.
template <class V> struct Measured {
  V &v;
  const Program &A, &AH;
  int64_t n, m;
  int32_t x, b, r, q;
  double damp;
  double *stats; // see least_squares
  double by_b = 1, by_n = 1;

  cx *at(int i) const { return static_cast<cx *>(A.buffers[i]); }
  double summed(int slot) {
    double sum;
    v.read(slot, 1, &sum);
    return sum;
  }
  /// A norm, and the factor that keeps its squares far from the ends of the
  /// precision's range: no small vector may pass for zero.
  double norm(int i, int64_t size, int slot, double &by) {
    constexpr double FAR = 1e10;
    by = 1;
    for (int turn = 0;; ++turn) {
      v.run(SizeBy{at(i), real(by)}, size, {}, {slot}, false);
      const double sum = summed(slot);
      if (turn == 3 || (sum > 1 / FAR && sum < FAR))
        return std::sqrt(sum) / by;
      by *= sum > 1e-30 && sum < 1e30 ? 1 / std::sqrt(sum) : sum < 1 ? 1e12 : 1e-12;
    }
  }
  bool product(const Program &op, int i, int j) {
    stats[&op == &A ? 3 : 4]++;
    return !apply(v, op, i, j);
  }
  /// q = A^H b;  the sizes of b (to S0) and of that (to S1).  False: a step
  /// failed.
  bool begin() {
    if (!product(AH, b, q))
      return false;
    stats[0] = norm(b, m, S0, by_b);
    stats[1] = stats[2] = norm(q, n, S1, by_n);
    return std::isfinite(stats[0]) && std::isfinite(stats[1]);
  }
  /// y += f x and its norm.  Sums over m and over n fill different numbers of
  /// parts: a slot for each.
  double combined(int from, double f, int to, int64_t size, double by, int slot) {
    v.run(Combined{at(from), at(to), 1, real(f), real(by)}, size, {}, {slot}, false);
    return std::sqrt(summed(slot)) / by;
  }
  /// |A x - b| and |A^H (A x - b) + damp^2 x|
  bool end() {
    if (!product(A, x, r))
      return false;
    stats[0] = combined(b, -1, r, m, by_b, S2);
    if (!product(AH, r, q))
      return false;
    stats[1] = combined(x, damp * damp, q, n, by_n, S3);
    return std::isfinite(stats[0]) && std::isfinite(stats[1]);
  }
};

/// Before a solve by another method: buffer 3 = A^H b, with b in buffer 1.  After it
/// (`end`), with x in buffer 0 and room like b in 2: A^H (A x - b) + damp^2 x in 3.
/// `stats` as below; after a solve it holds what this gave before.  0, 1: a norm
/// is not finite, or -1: a product failed.
template <class V>
int64_t measure(V &v, const Program &A, const Program &AH, int64_t n, int64_t m, double damp,
                bool end, double *stats) {
  Measured<V> is{v, A, AH, n, m, 0, 1, 2, 3, damp, stats};
  if (end) {
    is.by_b = stats[0] > 0 ? 1 / stats[0] : 1;
    is.by_n = stats[2] > 0 ? 1 / stats[2] : 1;
  }
  if (end ? is.end() : is.begin())
    return 0;
  return std::isfinite(stats[0]) && std::isfinite(stats[1]) ? -1 : 1;
}

/// `stats`: the residual, that of the normal equations and its value at the
/// start, the products with A and with A^H.
template <class V>
int64_t least_squares(V &v, const Program &A, const Program &AH, int64_t n, int64_t m,
                      int64_t limit, int64_t check, double damp, double tol, bool mr,
                      double *stats) {
  // Pool order in _least_squares.py. Reuse next U and V for true residuals.
  enum { X, B, H, HB, U, R, P, Q };
  int u = U, r = R, p = P, q = Q;
  auto t = A.buffers;
  auto at = [&](int i) { return static_cast<cx *>(t[i]); };
  Measured<V> is{v, A, AH, n, m, X, B, r, p, damp, stats};
  // Initial normal residual, measured before normalization.
  if (!is.begin())
    return -1;
  const double size = stats[0], initial = stats[2];
  if (!initial || !size)
    return 0;
  const double alpha = initial / size;
  Held start{};
  start.alpha = alpha, start.beta = size;
  start.by_u = start.by_v = 1 / alpha; // from the second U on, both are as large as A
  start.damp = damp, start.bar = alpha, start.rho = 1, start.left = mr ? initial : size;
  start.rho_bar = 1, start.c_bar = 1;
  v.hold(&start.alpha, HELD);
  const Held *const held = reinterpret_cast<const Held *>(v.held());
  v.combine(false, 1, t[B], t[u], m);
  v.combine(false, 1 / initial, t[p], t[H], n);
  v.run(Combined{at(p), at(p), 0, real(1 / size), real(1 / alpha)}, n, {}, {S1}, false);
  for (int64_t k = 1; k <= limit; ++k) {
    if (!is.product(A, p, r))
      return -1;
    v.run(NextU{{at(u), at(r), 0, 0, 0}, held}, m, {S1}, {S0}, false);
    std::swap(u, r);
    if (!is.product(AH, u, q))
      return -1;
    v.run(NextV{{at(p), at(q), 0, 0, 0}, held}, n, {S0}, {S1}, false);
    std::swap(p, q);
    if (mr) {
      v.scalar(Rotate<true>{}, {S0, S1});
      v.run(Advance<true>{held, at(p), at(H), at(HB), at(X)}, n, {}, {}, false);
    } else {
      v.scalar(Rotate<false>{}, {S0, S1});
      v.run(Advance<false>{held, at(p), at(H), nullptr, at(X)}, n, {}, {}, false);
    }
    const bool due = k == limit || k % check == 0;
    if (!due && V::Fetches) // to look costs a wait
      continue;
    Held now;
    v.look(&now.alpha, HELD);
    if (!std::isfinite(now.rho) || !std::isfinite(now.alpha) || !std::isfinite(now.step))
      return -1;
    const bool end = !(now.alpha > 0) || k == limit;
    // The recurrence says nearly what the residual is: the two products that
    // measure it wait until it may be small enough.
    if (end || (due && now.normal <= 2 * tol * initial)) {
      is.r = r, is.q = q;
      if (!is.end())
        return -1;
      if (end || stats[1] <= tol * initial)
        return k;
    }
  }
  return -1;
}

} // namespace mrlang_solvers
