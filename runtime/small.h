// Many small least-squares problems at once: for every place, the few unknowns
// that a fixed encoding couples there, solved in double precision.
//
//   (M^H G^2 M / divisor + lam) x = t
//
// M is a coil map at the places that regular undersampling folds onto each
// other (bartorch's src/bartorch/apps/_unfold.py), a matrix that mixes images,
// or one column of weights.  Only addresses tell these apart, so nothing is
// copied or regrouped first.
//
// Each place is done from start to end by one thread: Gram matrix, Cholesky
// factor, solution, its rounding, and the residual of the equation at the
// rounded solution.  A matrix that many vectors share is factored once.  Where
// the shift is weak beside the Gram matrix, whose rounding would then decide,
// the singular values of G M take its place (one-sided Jacobi).
#pragma once

#include "solvers.h"
#include <algorithm>

namespace mrlang_small {

using cz = mrlang::Complex<double>;
using cf = mrlang::Complex<float>;
using mrlang::Complex;
using mrlang_solvers::MAX_RANK;

/// What t is and what is wanted.
enum Asked : int32_t {
  GIVEN = 0,  // t is given, x is wanted
  RHS = 1,    // b is given, t = M^H b
  APPLIED = 2, // t is given, M x is wanted: the transposed problem
  ROUNDED = 3  // t = M^H b is given in single precision, x is wanted
};

/// Mirrored by _mix_solve._Small.  Strides and offsets count entries.
struct Small {
  int64_t rows, cols;
  const void *w;
  int32_t complex, conj; // the weights are complex; and conjugated
  int64_t row;           // from a row of M to the next
  const int64_t *col;    // where each column starts
  const double *gain;    // of each row, or null
  int64_t rank;
  int64_t shape[MAX_RANK]; // places; first `shared` axes along which M stays the same
  int64_t shared;
  int64_t w_by[MAX_RANK];
  int64_t in_by[MAX_RANK], out_by[MAX_RANK];
  const cf *in;
  cf *out;
  const int64_t *in_at, *out_at; // of each entry of a place's vector
  const cz *turn;                // null, or phases q of the unknowns: x = conj(q) x', t' = q t
  const int64_t *copies;         // APPLIED: M x / count at each of these, times conj(q)
  int64_t count;
  double lam, divisor, tol;
  int64_t tile; // places at once in memory of their own, at most
  int32_t asked;
  int32_t single; // Gram matrix and factor in single precision, with their own checks
};

/// Sums over the places of what went wrong, and of weak shifts left for later.
enum Count : int { RESIDUAL, IMAGE, CHOLESKY, UNSAFE, MATRIX, RIGHT, WEAK, COUNTS };

template <class T> MRLANG_HD Complex<T> times(Complex<T> a, Complex<T> b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
/// conj(a) b
template <class T> MRLANG_HD Complex<T> inner(Complex<T> a, Complex<T> b) {
  return {a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x};
}
template <class T> MRLANG_HD T power(Complex<T> a) { return a.x * a.x + a.y * a.y; }
MRLANG_HD cz wide(cf a) { return {a.x, a.y}; }
MRLANG_HD cf round(cz a) { return {float(a.x), float(a.y)}; }
template <class T> MRLANG_HD Complex<T> to(cz a) { return {T(a.x), T(a.y)}; }
MRLANG_HD bool finite(double a) { return a - a == 0; }
/// Of the lower triangle, j <= i.
MRLANG_HD int64_t packed(int64_t i, int64_t j) { return i * (i + 1) / 2 + j; }

/// A place: where its weights, gains, input and output start.
struct Place {
  int64_t w = 0, in = 0, out = 0;
  MRLANG_HD Place(const Small &s, int64_t i) {
    for (int64_t k = s.rank - 1; k >= 0; --k) {
      const int64_t j = i % s.shape[k];
      i /= s.shape[k];
      w += j * s.w_by[k];
      in += j * s.in_by[k], out += j * s.out_by[k];
    }
  }
};

/// The equation of one place.  `n` is a constant where few unknowns are common.
template <class T> struct Equation {
  using C = Complex<T>; // of the factor
  const Small &s;
  const Place &p;
  const int64_t n;

  /// Entry (r, c) of M.
  MRLANG_HD cz map(int64_t r, int64_t c) const {
    const int64_t at = p.w + r * s.row + s.col[c];
    if (!s.complex)
      return {static_cast<const float *>(s.w)[at], 0};
    const cz a = wide(static_cast<const cf *>(s.w)[at]);
    return {a.x, s.conj ? -a.y : a.y};
  }
  MRLANG_HD double gain(int64_t r) const { return s.gain ? s.gain[r] : 1.0; }

  /// A row of M, which every later use of it finds with the thread.
  MRLANG_HD void take(int64_t r, cz *line) const {
    for (int64_t c = 0; c < n; ++c)
      line[c] = map(r, c);
  }

  /// The lower triangle of the Gram matrix.  `line`: room for a row.
  MRLANG_HD void gram(C *H, cz *line) const {
    for (int64_t k = 0; k < packed(n, 0); ++k)
      H[k] = {0, 0};
    for (int64_t r = 0; r < s.rows; ++r) {
      const double g = gain(r);
      take(r, line);
      for (int64_t i = 0; i < n; ++i) {
        const C a = T(1 / s.divisor) * to<T>(g * line[i]);
        for (int64_t j = 0; j <= i; ++j)
          H[packed(i, j)] = H[packed(i, j)] + inner(a, to<T>(g * line[j]));
      }
    }
  }
  /// Its largest diagonal entry.
  MRLANG_HD double scale(const C *H) const {
    double most = 0;
    for (int64_t i = 0; i < n; ++i) {
      const double d = H[packed(i, i)].x;
      most = d > most || !finite(d) ? d : most;
    }
    return most;
  }
  /// H = L L^H, the diagonal of L inverted.  False: not positive definite.
  MRLANG_HD bool factor(C *H) const {
    for (int64_t j = 0; j < n; ++j) {
      T d = H[packed(j, j)].x + T(s.lam);
      for (int64_t k = 0; k < j; ++k)
        d -= power(H[packed(j, k)]);
      if (!(d > 0))
        return false;
      const T over = 1 / sqrt(d);
      H[packed(j, j)] = {over, 0};
      for (int64_t i = j + 1; i < n; ++i) {
        C a = H[packed(i, j)];
        for (int64_t k = 0; k < j; ++k)
          a = a - inner(H[packed(j, k)], H[packed(i, k)]);
        H[packed(i, j)] = over * a;
      }
    }
    return true;
  }
  /// x = (L L^H)^-1 x
  MRLANG_HD void back(const C *L, C *x) const {
    for (int64_t i = 0; i < n; ++i) {
      C a = x[i];
      for (int64_t k = 0; k < i; ++k)
        a = a - times(L[packed(i, k)], x[k]);
      x[i] = L[packed(i, i)].x * a;
    }
    for (int64_t i = n - 1; i >= 0; --i) {
      C a = x[i];
      for (int64_t k = i + 1; k < n; ++k)
        a = a - inner(L[packed(k, i)], x[k]);
      x[i] = L[packed(i, i)].x * a;
    }
  }

  MRLANG_HD cz given(int64_t k) const { return wide(s.in[p.in + s.in_at[k]]); }
  MRLANG_HD cz turned(int64_t c) const {
    return s.turn && s.asked != RHS ? times(s.turn[c], given(c)) : given(c);
  }
  /// t, and whether it is finite.
  MRLANG_HD bool right(cz *t) const {
    double size = 0;
    for (int64_t c = 0; c < n; ++c) {
      cz a = {0, 0};
      if (s.asked == RHS)
        for (int64_t r = 0; r < s.rows; ++r)
          a = a + inner(map(r, c), given(r));
      else
        a = turned(c);
      t[c] = a;
      size += power(a);
    }
    return finite(size);
  }

  /// Writes x, whose entries `x(k)` are, and says whether it solves the
  /// equation once rounded, |K x - t| <= tol |t|: COUNTS, or what is wrong.
  /// `sum`, `line`: room for n.  `K`: null, or the lower triangle of the Gram matrix, for
  /// n^2 products in the place of 2 n for each row of M.
  template <class X>
  MRLANG_HD Count written(const X &x, const cz *t, cz *sum, cz *line, const cz *K = nullptr) const {
    double off = 0, size = 0;
    for (int64_t c = 0; c < n; ++c)
      sum[c] = {0, 0};
    if (s.asked != APPLIED) {
      // As read back: with the phases, whose size is one, taken off.
      for (int64_t c = 0; c < n; ++c) {
        const cz a = x(c);
        s.out[p.out + s.out_at[c]] = round(s.turn ? inner(s.turn[c], a) : a);
      }
      const auto made = [&](int64_t c) {
        const cz a = wide(s.out[p.out + s.out_at[c]]);
        return s.turn ? times(s.turn[c], a) : a;
      };
      if (K) {
        for (int64_t c = 0; c < n; ++c)
          line[c] = made(c);
        for (int64_t i = 0; i < n; ++i)
          for (int64_t j = 0; j <= i; ++j) {
            const cz k = K[packed(i, j)];
            sum[i] = sum[i] + times(k, line[j]);
            if (j < i)
              sum[j] = sum[j] + inner(k, line[i]);
          }
      }
      for (int64_t r = 0; r < (K ? 0 : s.rows); ++r) {
        cz y = {0, 0};
        take(r, line);
        for (int64_t c = 0; c < n; ++c)
          y = y + times(line[c], made(c));
        y = gain(r) * gain(r) / s.divisor * y;
        for (int64_t c = 0; c < n; ++c)
          sum[c] = sum[c] + inner(line[c], y);
      }
      double image = 0;
      for (int64_t c = 0; c < n; ++c) {
        off += power(sum[c] + s.lam * made(c) - t[c]);
        size += power(t[c]);
        image += power(made(c));
      }
      if (!(off <= s.tol * s.tol * size))
        return RESIDUAL;
      // The exact solution differs by |K x - t| / lam at most.
      const double most = s.lam * s.tol / (1 + s.tol);
      return s.single && !(off <= most * most * image) ? IMAGE : COUNTS;
    }
    // The equation of G M x: (G M M^H G / divisor + lam) y = G M t.
    const auto made = [&](int64_t r) { return gain(r) * wide(round(x(r))); };
    for (int64_t r = 0; r < s.rows; ++r) {
      const cz y = made(r);
      for (int64_t c = 0; c < n; ++c)
        sum[c] = sum[c] + inner(gain(r) * map(r, c), y);
    }
    for (int64_t r = 0; r < s.rows; ++r) {
      cz a = {0, 0}, b = {0, 0};
      for (int64_t c = 0; c < n; ++c) {
        const cz m = gain(r) * map(r, c);
        a = a + times(m, sum[c]);
        b = b + times(m, t[c]);
      }
      off += power(1 / s.divisor * a + s.lam * made(r) - b);
      size += power(b);
    }
    for (int64_t r = 0; r < s.rows; ++r) {
      const cz y = x(r);
      if (!s.copies) {
        s.out[p.out + s.out_at[r]] = round(y);
        continue;
      }
      for (int64_t k = 0; k < s.count; ++k) {
        const cz a = 1.0 / double(s.count) * (s.turn ? inner(s.turn[k], y) : y);
        s.out[p.out + s.out_at[r] + s.copies[k]] = round(a);
      }
    }
    return off <= s.tol * s.tol * size ? COUNTS : RESIDUAL;
  }
};

constexpr double WEAK_SHIFT = 1.4901161193847656e-08;  // sqrt(2^-52)
constexpr double WEAK_SINGLE = 3.4526698300124393e-04; // sqrt(2^-23)
// Unknowns kept with the thread, and those that take no more there beside a shared factor.
constexpr int FEW = 8, MORE = 16;

/// The matrix of place p, factored into H, and in `K`, where there is one, as it was.
/// False, and counted: it cannot be.
template <class T, class S>
MRLANG_HD bool factored(const Equation<T> &e, Complex<T> *H, cz *line, S *sums, cz *K = nullptr) {
  const Small &s = e.s;
  e.gram(H, line);
  for (int64_t k = 0; K && k < packed(e.n, 0); ++k)
    K[k] = {H[k].x, H[k].y};
  const double most = e.scale(H);
  // The solution amplifies the rounding of t by 1 / lam, that of b by 1 / sqrt(lam).
  const double weak = s.asked == ROUNDED ? WEAK_SINGLE : WEAK_SHIFT;
  const Count bad = !finite(most)                                    ? MATRIX
                    : s.single && s.lam <= WEAK_SINGLE * most        ? UNSAFE
                    : s.asked != GIVEN && s.lam <= weak * most       ? WEAK
                    : !e.factor(H)                                   ? CHOLESKY
                                                                     : COUNTS;
  if (bad != COUNTS)
    sums[bad] += 1;
  return bad == COUNTS;
}

/// The factor of each matrix that several vectors share, that matrix where it is `kept`
/// to check their answers, and a row's room: `step` numbers.  A place is a matrix here.
template <class T> struct Factor {
  static constexpr int Out = COUNTS;
  Small s;
  cz *room;
  int64_t step, first;
  bool kept;
  template <class S> MRLANG_HD void operator()(int64_t i, int64_t, S *sums) const {
    const Place p(s, i);
    cz *const at = room + (i - first) * step, *const line = at + step - s.cols;
    Complex<T> *const H = reinterpret_cast<Complex<T> *>(at);
    // A diagonal that is not above zero marks what `Solve` leaves.
    if (!factored(Equation<T>{s, p, s.cols}, H, line, sums,
                  kept ? at + packed(s.cols, 0) : nullptr))
      H[0].x = -1;
  }
};

/// One place: x from the factor in `shared`, or, where that is null, from its
/// own.  There are N unknowns, or, where that is not `Exactly` so, up to N; N =
/// 0: more than FEW, which work in `room`, `beside` numbers for each place at
/// work.
template <class T, int N, bool Exactly> struct Solve {
  static constexpr int Out = COUNTS;
  Small s;
  const cz *shared;
  int64_t step;                   // from one shared factor to the next
  bool kept;                      // with the matrix behind it
  int64_t matrices, first, count; // in all; those that are factored now
  cz *room;
  int64_t beside;
  template <class S> MRLANG_HD void operator()(int64_t i, int64_t mine, S *sums) const {
    constexpr int M = N ? N : 1;
    // More than FEW: only beside a shared factor.
    cz own[(M > FEW ? 0 : M * (M + 1) / 2) + 4 * M];
    cz *const at = N ? own : room + mine * beside;
    const int64_t n = Exactly ? N : s.cols;
    const int64_t matrix = first + i % count;
    const Place p(s, i / count * matrices + matrix);
    const Equation<T> e{s, p, n};
    cz *const t = at + (N > FEW ? 0 : packed(n, 0)), *const sum = t + 2 * n, *const line = sum + n;
    Complex<T> *const H = reinterpret_cast<Complex<T> *>(at);
    Complex<T> *const x = reinterpret_cast<Complex<T> *>(t + n);
    const Complex<T> *L = H;
    const cz *K = nullptr;
    if (shared) {
      const cz *const its = shared + i % count * step;
      L = reinterpret_cast<const Complex<T> *>(its);
      K = kept ? its + packed(n, 0) : nullptr;
      if (!(L[0].x > 0))
        return;
    } else if (N > FEW || !factored(e, H, line, sums)) {
      return;
    }
    if (!e.right(t)) {
      sums[RIGHT] += 1;
      return;
    }
    for (int64_t c = 0; c < n; ++c)
      x[c] = to<T>(t[c]);
    e.back(L, x);
    const auto got = [&](int64_t k) {
      if (s.asked != APPLIED)
        return to<double>(cz{x[k].x, x[k].y});
      cz y = {0, 0};
      for (int64_t c = 0; c < n; ++c)
        y = y + times(e.map(k, c), cz{x[c].x, x[c].y});
      return y;
    };
    if (const Count bad = e.written(got, t, sum, line, K); bad != COUNTS)
      sums[bad] += 1;
  }
};

/// The places whose shift is weak, from the singular values of B = G M:
/// Hestenes' rotations of its columns.  Room of a place: B, V and five vectors.
struct Weak {
  static constexpr int Out = COUNTS;
  Small s;
  cz *room;
  int64_t each;
  static int64_t numbers(const Small &s) { return s.rows * s.cols + s.cols * s.cols + 5 * s.cols; }
  template <class S> MRLANG_HD void operator()(int64_t i, int64_t mine, S *sums) const {
    const int64_t n = s.cols, m = s.rows;
    const Place p(s, i);
    const Equation<double> e{s, p, n};
    cz *const B = room + mine * each, *const V = B + m * n, *const t = V + n * n;
    cz *const x = t + n, *const sum = x + n, *const size = sum + n;
    cz *const line = size + n;
    double most = 0;
    for (int64_t c = 0; c < n; ++c) {
      double d = 0;
      for (int64_t r = 0; r < m; ++r) {
        B[c * m + r] = e.gain(r) * e.map(r, c);
        d += power(B[c * m + r]);
      }
      size[c] = {sqrt(d), 0}; // of the column, kept for the test of its rank
      most = d > most || !finite(d) ? d : most;
      for (int64_t r = 0; r < n; ++r)
        V[c * n + r] = {r == c ? 1.0 : 0.0, 0};
    }
    if (!finite(most) || !(s.lam <= 1.000001 * WEAK_SHIFT * most / s.divisor))
      return; // counted, or solved, by the others
    if (!e.right(t)) {
      sums[RIGHT] += 1;
      return;
    }
    constexpr double EPS = 2.220446049250313e-16;
    for (int sweep = 0; sweep < 40; ++sweep) {
      bool moved = false;
      for (int64_t a = 0; a < n; ++a)
        for (int64_t b = a + 1; b < n; ++b)
          moved |= rotate(B + a * m, B + b * m, V + a * n, V + b * n, m, n);
      if (!moved)
        break;
    }
    const double rounding = double(m > n ? m : n) * EPS;
    for (int64_t c = 0; c < n; ++c)
      sum[c] = {0, 0};
    // sum: the coefficients of the solution, over V (x) or over B (M x).
    for (int64_t c = 0; c < n; ++c) {
      double square = 0, scale = 0;
      cz along = {0, 0};
      for (int64_t r = 0; r < m; ++r) {
        square += power(B[c * m + r]);
        if (s.asked == RHS)
          along = along + inner(B[c * m + r], 1 / e.gain(r) * e.given(r));
      }
      for (int64_t r = 0; r < n; ++r) {
        scale += sqrt(power(V[c * n + r])) * size[r].x;
        if (s.asked != RHS)
          along = along + inner(V[c * n + r], t[r]);
      }
      if (sqrt(square) > rounding * scale)
        sum[c] = 1 / (square / s.divisor + s.lam) * along;
    }
    for (int64_t r = 0; r < n; ++r) {
      x[r] = {0, 0};
      for (int64_t c = 0; c < n; ++c)
        x[r] = x[r] + times(V[c * n + r], sum[c]);
    }
    for (int64_t c = 0; c < n; ++c)
      size[c] = sum[c];
    const auto got = [&](int64_t k) {
      if (s.asked != APPLIED)
        return x[k];
      cz y = {0, 0};
      for (int64_t c = 0; c < n; ++c)
        y = y + times(B[c * m + k], size[c]);
      return 1 / e.gain(k) * y;
    };
    if (const Count bad = e.written(got, t, sum, line); bad != COUNTS)
      sums[bad] += 1;
  }
  /// Makes two columns orthogonal.  False: they are.
  MRLANG_HD static bool rotate(cz *a, cz *b, cz *va, cz *vb, int64_t m, int64_t n) {
    double aa = 0, bb = 0;
    cz ab = {0, 0};
    for (int64_t r = 0; r < m; ++r) {
      aa += power(a[r]), bb += power(b[r]);
      ab = ab + inner(a[r], b[r]);
    }
    const double size = sqrt(power(ab));
    if (!(size > 1e-15 * sqrt(aa * bb)))
      return false;
    const double zeta = (bb - aa) / (2 * size);
    const double tan = (zeta >= 0 ? 1 : -1) / (fabs(zeta) + sqrt(1 + zeta * zeta));
    const double c = 1 / sqrt(1 + tan * tan), s = c * tan;
    const cz phase = 1 / size * ab;
    const auto turn = [&](cz *p, cz *q, int64_t count) {
      for (int64_t r = 0; r < count; ++r) {
        const cz u = p[r], v = inner(phase, q[r]);
        p[r] = c * u - s * v;
        q[r] = s * u + c * v;
      }
    };
    turn(a, b, m);
    turn(va, vb, n);
    return true;
  }
};

/// f(N, Exactly) of `Solve`, both constants to the compiler.
template <class F> void with_few(int64_t n, bool shared, F f) {
  switch (n) {
  case 1:
    return f(std::integral_constant<int, 1>{}, std::true_type{});
  case 2:
    return f(std::integral_constant<int, 2>{}, std::true_type{});
  case 3:
    return f(std::integral_constant<int, 3>{}, std::true_type{});
  case 4:
    return f(std::integral_constant<int, 4>{}, std::true_type{});
  default:
    if (n <= FEW)
      return f(std::integral_constant<int, FEW>{}, std::false_type{});
    if (shared && n <= MORE)
      return f(std::integral_constant<int, MORE>{}, std::false_type{});
    return f(std::integral_constant<int, 0>{}, std::false_type{});
  }
}

/// How the places share matrices, and what room that takes, in numbers.
struct Plan {
  int64_t vectors = 1, matrices = 1, factor, beside;
  bool kept; // a matrix of `double`, whose rounding is nothing beside that of an answer
  Plan(const Small &s, bool weak) : kept(!s.single && s.asked != APPLIED) {
    const int64_t each = packed(s.cols, 0);
    for (int64_t k = 0; k < s.rank; ++k)
      (k < s.shared ? vectors : matrices) *= s.shape[k];
    factor = vectors > 1 ? (kept ? 2 : 1) * each + s.cols : 0;
    const bool stack = s.cols <= (factor ? MORE : FEW);
    beside = weak ? Weak::numbers(s) : stack ? 0 : each + 4 * s.cols;
  }
  /// `workers`: places at work at once on a processor, 0 on a card.
  int64_t room(const Small &s, int64_t workers) const {
    const int64_t most = workers ? workers : std::min(s.tile, vectors * matrices);
    return factor * std::min(s.tile, matrices) + beside * most;
  }
};

/// Room for what comes first, or, with `weak`, for the places that it leaves.
template <class V> int64_t room(V &v, const Small &s, bool weak) {
  return Plan(s, weak).room(s, v.workers());
}

/// Solves all places, or, with `weak`, those with a weak shift.  `counts`: see
/// Count.
template <class V> void solve(V &v, const Small &s, cz *room, bool weak, double *counts) {
  const Plan plan(s, weak);
  const auto walk = [&](const auto &pass, int64_t n) {
    // As many at once as there is room beside them for.
    const int64_t step = plan.beside && !v.workers() ? s.tile : n;
    for (int64_t from = 0; from < n; from += step)
      v.places(pass, from, std::min(n, from + step));
  };
  if (weak) {
    walk(Weak{s, room, plan.beside}, plan.vectors * plan.matrices);
    return v.counted(COUNTS, counts);
  }
  const auto of = [&](auto like) {
    using T = decltype(like);
    const int64_t some = plan.factor ? std::min(s.tile, plan.matrices) : plan.matrices;
    cz *const beside = room + plan.factor * some;
    for (int64_t first = 0; first < plan.matrices; first += some) {
      const int64_t count = std::min(some, plan.matrices - first);
      if (plan.factor)
        v.places(Factor<T>{s, room, plan.factor, first, plan.kept}, first, first + count);
      with_few(s.cols, plan.factor > 0, [&](auto n, auto exactly) {
        walk(Solve<T, decltype(n)::value, decltype(exactly)::value>{s, plan.factor ? room : nullptr,
                                                                    plan.factor, plan.kept,
                                                                    plan.matrices, first, count,
                                                                    beside, plan.beside},
             plan.vectors * count);
      });
    }
  };
  if (s.single)
    of(float());
  else
    of(double());
  v.counted(COUNTS, counts);
}

} // namespace mrlang_small
