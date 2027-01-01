// The vector passes of the iterative solvers, written once for every device.
//
// A pass is a struct with the arrays and numbers it works on, the numbers of
// scalars it reads (`In`) and of sums it makes (`Out`), and
//
//   prepare(in)       turns the scalars it reads into the factors it uses
//   operator()(i, s)  does entry i and adds to the sums s
//
// A backend is one template that runs any of them: solvers.cpp in parallel
// over fixed parts of the arrays, solvers.cu as a kernel.  There the scalars
// never leave the card, which is why a pass, and not the loop, divides them.
// `Passes` gives the loops of solvers.h their names on top of a backend.

#ifndef MRLANG_COMMON_PASSES_H
#define MRLANG_COMMON_PASSES_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "complex.h"

#ifndef MRLANG_REAL
#define MRLANG_REAL float
#endif

namespace mrlang_solvers {

using mrlang::Complex;
using mrlang::dot;
using mrlang::square;

/// The precision of the arrays: single, or double in a library of its own
/// that is compiled from the same sources with MRLANG_REAL=double.
using real = MRLANG_REAL;
using cx = Complex<real>;

/// a / b, and zero once either is so small that squares of numbers of this
/// precision have lost digits: a system that is solved already.  Without a
/// tolerance the iterations go on past that point, and the quotients of what
/// is left would make the search direction grow until it overflows.
MRLANG_HD real ratio(double a, double b) {
  constexpr double least =
      double(std::numeric_limits<real>::min()) / std::numeric_limits<real>::epsilon();
  return a > least && b > least ? static_cast<real>(a / b) : real(0);
}

/// A residual below this part of the right-hand side is the rounding of the products.
/// Of a singular system some of it lies where the operator is zero, and a step along
/// that is as long as the operator is small there: 3e8 times the image after five
/// steps on Cartesian data, which the first one had solved.
constexpr double ROUNDING = 4.0 * std::numeric_limits<real>::epsilon();

/// The step rs / pq, and none where the squared residual `left` is `noise` times the
/// size of the right-hand side, or less.  Nobody may have written those two where `noise`
/// is below zero.
MRLANG_HD real stride(double rs, double pq, double left, double size, double noise) {
  return noise < 0 || left > noise * size ? ratio(rs, pq) : real(0);
}

struct Copy {
  static constexpr int In = 0, Out = 0;
  real f;
  const cx *in;
  cx *out;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { out[i] = f * in[i]; }
};

struct Add {
  static constexpr int In = 0, Out = 0;
  real f;
  const cx *in;
  cx *out;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    out[i] = out[i] + f * in[i];
  }
};

/// |r|^2;  r -= q + rho t + lam x
template <bool Rest> struct Residual {
  static constexpr int In = 0, Out = 1;
  const cx *x;
  cx *r;
  const cx *q, *t;
  real rho, lam;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx a = r[i];
    s[0] += square<S>(a);
    cx k = q[i] + lam * x[i];
    if (Rest)
      k = k + rho * t[i];
    r[i] = a - k;
  }
};

/// p = r;  |r|^2.  `imag`: 1, or 0 where only the real part of r counts.
struct Start {
  static constexpr int In = 0, Out = 1;
  const cx *r;
  cx *p;
  real imag;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx a = {r[i].x, imag * r[i].y};
    p[i] = a;
    s[0] += square<S>(a);
  }
};

/// q += rho t + lam p;  <p, q>
template <bool Rest, bool Shift> struct Curvature {
  static constexpr int In = 0, Out = 1;
  const cx *p;
  cx *q;
  const cx *t;
  real rho, lam;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx a = p[i];
    cx b = q[i];
    if (Shift)
      b = b + lam * a;
    if (Rest)
      b = b + rho * t[i];
    if (Rest || Shift)
      q[i] = b;
    s[0] += dot<S>(a, b);
  }
};

/// In: rs, pq, |r|^2 before, |b|^2.  r -= (rs / pq) q;  |r|^2.  `imag`: see Start.
struct Reduce {
  static constexpr int In = 4, Out = 1;
  cx *r;
  const cx *q;
  double noise; // see `stride`; below zero for none
  real imag, a = 0;
  MRLANG_HD void prepare(const double *in) { a = -stride(in[0], in[1], in[2], in[3], noise); }
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx sum = r[i] + a * q[i], v = {sum.x, imag * sum.y};
    r[i] = v;
    s[0] += square<S>(v);
  }
};

/// In: rs, pq, |r|^2 before the step, |b|^2, the new rs.  x += (rs / pq) p;
/// p = r + (new / rs) p
template <bool Last> struct Turn {
  static constexpr int In = 5, Out = 0;
  cx *x;
  const cx *r;
  cx *p;
  double noise;
  real a = 0, b = 0;
  MRLANG_HD void prepare(const double *in) {
    a = stride(in[0], in[1], in[2], in[3], noise);
    b = ratio(in[4], in[0]);
  }
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    // All reads first: a card moves none over a store, and would wait again for each.
    const cx d = p[i], e = x[i] + a * d;
    if (Last) {
      x[i] = e;
      return;
    }
    const cx f = r[i] + b * d;
    x[i] = e;
    p[i] = f;
  }
};

/// In: rs, the new rs.  The same for who wants no x.
struct Follow {
  static constexpr int In = 2, Out = 0;
  const cx *r;
  cx *p;
  real b = 0;
  MRLANG_HD void prepare(const double *in) { b = ratio(in[1], in[0]); }
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { p[i] = r[i] + b * p[i]; }
};

/// p = z;  <r, z>
struct Lead {
  static constexpr int In = 0, Out = 1;
  const cx *r, *z;
  cx *p;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx a = z[i];
    p[i] = a;
    s[0] += dot<S>(r[i], a);
  }
};

/// <r, z>
struct Inner {
  static constexpr int In = 0, Out = 1;
  const cx *r, *z;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    s[0] += dot<S>(r[i], z[i]);
  }
};

/// |x|^2
struct Norm {
  static constexpr int In = 0, Out = 1;
  const cx *x;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const { s[0] += square<S>(x[i]); }
};

/// |x - y|^2
struct Distance {
  static constexpr int In = 0, Out = 1;
  const cx *x, *y;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    s[0] += square<S>(x[i] - y[i]);
  }
};

/// In: |x|^2.  y = x / |x|
struct Normalize {
  static constexpr int In = 1, Out = 0;
  const cx *x;
  cx *y;
  real f = 0;
  MRLANG_HD void prepare(const double *in) {
    f = in[0] > 0 ? static_cast<real>(1.0 / sqrt(in[0])) : real(0);
  }
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { y[i] = f * x[i]; }
};

/// r += a - b;  |a|^2
struct Join {
  static constexpr int In = 0, Out = 1;
  const cx *a, *b;
  cx *r;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx v = a[i];
    s[0] += square<S>(v);
    r[i] = r[i] + (v - b[i]);
  }
};

/// |g - z|^2, |g|^2 and |z|^2
struct Measure {
  static constexpr int In = 0, Out = 3;
  const cx *g, *z;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx a = g[i], b = z[i];
    s[0] += square<S>(a - b);
    s[1] += square<S>(a);
    s[2] += square<S>(b);
  }
};

/// z -= step (g - b)
struct Descend {
  static constexpr int In = 0, Out = 0;
  cx *z;
  const cx *g, *b;
  real step;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    z[i] = z[i] - step * (g[i] - b[i]);
  }
};

/// w = x - step (g - b), then x = of_w w + u + of_x x and u = keep_w w + keep_x x
template <class F> struct Leap {
  static constexpr int In = 0, Out = 0;
  const cx *x, *u, *g, *b;
  cx *made_x, *made_u;
  real step, of_w, of_x, keep_w, keep_x;
  F then;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const cx old = x[i], w = old - step * (g[i] - b[i]);
    const cx made = of_w * w + u[i] + of_x * old;
    // The momentum keeps the extrapolated value before the proximal step.
    made_x[i] = then(made);
    made_u[i] = keep_w * w + keep_x * made;
  }
};

/// x = c x + d y
struct Mix {
  static constexpr int In = 0, Out = 0;
  cx *x;
  const cx *y;
  real c, d;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    x[i] = c * x[i] + d * y[i];
  }
};

/// r = b + rho (p - q), or b + rho p
/// |w|^2
template <class W> struct NormOf {
  static constexpr int In = 0, Out = 1;
  W w;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    s[0] += square<S>(w(i));
  }
};

template <bool Both> struct Gap {
  static constexpr int In = 0, Out = 0;
  const cx *b, *p, *q;
  real rho;
  cx *r;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    r[i] = b[i] + rho * (Both ? p[i] - q[i] : p[i]);
  }
};

/// sum_i c_i in_i
template <int N> struct Sum {
  const cx *in[N];
  real c[N];
  MRLANG_HD cx operator()(int64_t i) const {
    cx v = c[0] * in[0][i];
    for (int k = 1; k < N; ++k)
      v = v + c[k] * in[k][i];
    return v;
  }
};

/// out = w, a function of the index such as a sum of arrays
template <class W> struct Assign {
  static constexpr int In = 0, Out = 0;
  W w;
  cx *out;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { out[i] = w(i); }
};

/// Two sums of the same arrays, into the memory of any of them
template <int N> struct Both {
  static constexpr int In = 0, Out = 0;
  Sum<N> w;
  real d[N];
  cx *out, *dual;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    cx a = w.c[0] * w.in[0][i], b = d[0] * w.in[0][i];
    for (int k = 1; k < N; ++k) {
      const cx v = w.in[k][i];
      a = a + w.c[k] * v;
      b = b + d[k] * v;
    }
    out[i] = a;
    dual[i] = b;
  }
};

/// The derivative of a shrinkage by `own`, of a group whose point has the size `length` and
/// is `size` before it was shrunk, applied to b:  b[o] -> m b[o] + d a[o], where `square` is
/// |a|^2 and `along` is <a, b>.  With `rest` b less that.
struct Bend {
  real m, d;
  bool on;
  MRLANG_HD Bend(real square, real along, real length, real size, real own, bool rest) {
    on = length > 0 && size > own;
    d = on ? own / size * along / square : real(0);
    m = on ? own / size : real(1);
    d = rest ? -d : d;
    m = rest ? m : 1 - m;
  }
  MRLANG_HD cx operator()(cx b, cx a) const { return {m * b.x + d * a.x, m * b.y + d * a.y}; }
};

/// The parts of z stay where those of p are above zero: the derivative of Clamp,
/// from what that returned.
struct Mask {
  static constexpr int In = 0, Out = 0;
  cx *z;
  const cx *p;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const cx a = z[i], b = p[i];
    z[i] = {b.x > 0 ? a.x : real(0), b.y > 0 ? a.y : real(0)};
  }
};

/// Both parts of z are at least zero.
struct Clamp {
  static constexpr int In = 0, Out = 0;
  cx *z;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const cx a = z[i];
    z[i] = {a.x < 0 ? real(0) : a.x, a.y < 0 ? real(0) : a.y};
  }
};

/// z is real, and at least `least`.
struct Above {
  static constexpr int In = 0, Out = 0;
  cx *z;
  real least;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const real a = z[i].x;
    z[i] = {a < least ? least : a, real(0)};
  }
};

/// Real and imaginary part each between two numbers.
struct Boxed {
  static constexpr int In = 0, Out = 0;
  cx *z;
  real low, high;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const cx a = z[i];
    const real x = a.x < low ? low : a.x, y = a.y < low ? low : a.y;
    z[i] = {x > high ? high : x, y > high ? high : y};
  }
};

/// The two broadcast views of a Box, laid out over the real components
/// (also the last axis of a complex array). See _native._TensorBounds.
struct TensorBounds {
  const void *low, *high;
  int64_t rank, shape[9], lower[9], upper[9];
};

template <class T, int Width = 1> struct Projected {
  static constexpr int In = 0, Out = 0;
  T *x;
  TensorBounds b;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    for (int j = 0; j < Width; ++j) {
      const int64_t k = Width * i + j;
      int64_t rest = k, lo = 0, hi = 0;
      for (int64_t d = b.rank; d-- > 0;) {
        const int64_t at = rest % b.shape[d];
        rest /= b.shape[d];
        lo += at * b.lower[d];
        hi += at * b.upper[d];
      }
      const T l = static_cast<const T *>(b.low)[lo];
      const T h = static_cast<const T *>(b.high)[hi];
      const T raised = x[k] < l ? l : x[k];
      x[k] = l != l ? l : h != h || raised > h ? h : raised;
    }
  }
};

/// <s, a - 2 b>;  r = b - a.  For a = N s that is the misfit but for |y|^2,
/// and what the adjoint of the derivative is applied to.  r may be a.
struct Misfit {
  static constexpr int In = 0, Out = 1;
  const cx *s_, *a, *b;
  cx *r;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx image = a[i], data = b[i];
    s[0] += dot<S>(s_[i], image - real(2) * data);
    r[i] = data - image;
  }
};

/// r -= lam (x - x0), or lam x;  the squared size of what lam weighs
template <bool Centre> struct Pull {
  static constexpr int In = 0, Out = 1;
  const cx *x, *x0;
  cx *r;
  real lam;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx away = Centre ? x[i] - x0[i] : x[i];
    s[0] += square<S>(away);
    r[i] = r[i] - lam * away;
  }
};

/// A pass that sets `Whole` reads scalars that sums over other sizes than its own left,
/// or numbers that `scalar` holds: `prepare` runs even where it reads no sum.
template <class P, class = void> struct TakesWhole : std::false_type {};
template <class P> struct TakesWhole<P, std::enable_if_t<P::Whole>> : std::true_type {};

/// Where a backend keeps a scalar.
enum Slot : int { S0, S1, S2, S3, S4, PQ, SIZE, RS, NEXT, LEFT, FRESH, SLOTS };

/// How many numbers a backend holds for the loop beside its sums, see `scalar`.
constexpr int NUMBERS = 32;

/// `Backend` has run<Pass>(pass, n, in slots, out slots, add), read(slot,
/// count, out), zero(array, n) and clear(slot, count), beside the passes that
/// are not a plain walk over the entries (shrink, tangent, roll, low_rank).
template <class Backend> class Passes {
  int rs = RS, next = NEXT; // they trade places
  // |r|^2 before a step and after it: with a preconditioner the scalars above are others.
  int left = RS, fresh = NEXT;
  double noise = -1;

  template <class P>
  void run(P pass, int64_t n, std::array<int, P::In> in = {}, std::array<int, P::Out> out = {},
           bool add = false) {
    static_cast<Backend *>(this)->run(pass, n, in, out, add);
  }
  static cx *c(void *p) { return static_cast<cx *>(p); }

public:
  /// Whether every pass reads its arrays from memory again: then it is worth more to join
  /// two of them than where they share their trips through a cache (cpu/sweep.h).
  static constexpr bool Fetches = false;
  static constexpr bool joins_leap() { return true; }
  /// Whether several passes can share one way through memory, see `swept` in layers.h.
  static constexpr bool Sweeps = false;

  /// out = f in, or out += f in
  void combine(bool add, double f, void *in, void *out, int64_t n) {
    if (add)
      run(Add{real(f), c(in), c(out)}, n);
    else if (f == 0) // whatever `in` holds: the array may be new
      static_cast<Backend *>(this)->zero(out, n);
    else if (f != 1 || in != out)
      run(Copy{real(f), c(in), c(out)}, n);
  }

  // Conjugate gradients.
  void residual(void *x, void *r, void *q, void *t, double rho, double lam, int64_t n) {
    if (t)
      run(Residual<true>{c(x), c(r), c(q), c(t), real(rho), real(lam)}, n, {}, {SIZE});
    else
      run(Residual<false>{c(x), c(r), c(q), nullptr, 0, real(lam)}, n, {}, {SIZE});
  }
  void join(void *a, void *b, void *r, int64_t n) {
    run(Join{c(a), c(b), c(r)}, n, {}, {SIZE});
  }
  /// How the scalars of a solve are kept, before its first pass.
  void solving(bool plain) {
    left = plain ? rs : int(LEFT), fresh = plain ? next : int(FRESH);
    noise = -1;
  }
  /// From the next step on a residual that is rounding makes no step: that of b, or
  /// `more` times b where b is a part of something larger.
  void guarded(double more) {
    const double least = more > ROUNDING ? more : ROUNDING;
    noise = least * least;
  }
  void start(void *r, void *p, bool started, int64_t n, bool is_real = false) {
    run(Start{c(r), c(p), real(!is_real)}, n, {}, {rs});
    if (!started)
      static_cast<Backend *>(this)->same(rs, SIZE);
  }
  void curvature(void *p, void *q, void *t, double rho, double lam, int64_t n) {
    if (t)
      run(Curvature<true, true>{c(p), c(q), c(t), real(rho), real(lam)}, n, {}, {PQ});
    else if (lam != 0)
      run(Curvature<false, true>{c(p), c(q), nullptr, 0, real(lam)}, n, {}, {PQ});
    else
      run(Curvature<false, false>{c(p), c(q), nullptr, 0, 0}, n, {}, {PQ});
  }
  /// The same left to the operator's kernel: where the sum goes.
  template <class E> void asked(E &ends, int64_t n) {
    static_cast<Backend *>(this)->clear(PQ, 1);
    ends.parts = static_cast<Backend *>(this)->parts(PQ, n, ends.count);
  }
  /// With a preconditioner z = M r: p = z and the scalar <r, z> in the place
  /// of |r|^2.  The size of the right-hand side is still that of r.
  void lead(void *r, void *z, void *p, bool started, int64_t n) {
    if (!started)
      run(Norm{c(r)}, n, {}, {SIZE});
    run(Lead{c(r), c(z), c(p)}, n, {}, {rs});
  }
  void inner(void *r, void *z, int64_t n) { run(Inner{c(r), c(z)}, n, {}, {next}); }
  void reduce(void *r, void *q, int64_t n, bool is_real = false) {
    run(Reduce{c(r), c(q), noise, real(!is_real)}, n, {rs, PQ, left, SIZE}, {fresh});
  }
  void turn(void *x, void *r, void *p, bool last, int64_t n) {
    if (!x)
      run(Follow{c(r), c(p)}, n, {rs, next});
    else if (last)
      run(Turn<true>{c(x), c(r), c(p), noise}, n, {rs, PQ, left, SIZE, next});
    else
      run(Turn<false>{c(x), c(r), c(p), noise}, n, {rs, PQ, left, SIZE, next});
    std::swap(rs, next);
    std::swap(left, fresh);
  }
  /// After `turn`: <p, N p>, |r|^2 before the step and after it.
  void moved(double *out) {
    double s[SLOTS - PQ];
    static_cast<Backend *>(this)->read(PQ, SLOTS - PQ, s);
    out[0] = s[0], out[1] = s[next - PQ], out[2] = s[rs - PQ];
  }
  /// Whether the residual has fallen to `tol` times the right-hand side.
  bool converged(double tol) {
    double s[SLOTS - SIZE];
    static_cast<Backend *>(this)->read(SIZE, SLOTS - SIZE, s);
    return s[fresh - SIZE] <= tol * tol * s[0];
  }
  /// Or, after the first step or a later one, to `drop` times what it was before the
  /// first: `first` is |r|^2 then, negative as long as it is not known.  It is the
  /// scalar of the first step, or with a preconditioner what was left in S4.
  bool fallen(double tol, double drop, bool plain, double &first) {
    double s[SLOTS - S4];
    static_cast<Backend *>(this)->read(S4, SLOTS - S4, s);
    if (first < 0)
      first = s[plain ? rs - S4 : 0];
    const double size = tol > 0 ? tol * tol * s[SIZE - S4] : 0;
    return s[fresh - S4] <= std::max(size, drop * drop * first);
  }

  // Sums.
  void norm(void *x, int slot, int64_t n) { run(Norm{c(x)}, n, {}, {slot}); }
  void distance(void *a, void *b, int slot, int64_t n) {
    run(Distance{c(a), c(b)}, n, {}, {slot});
  }
  void normalize(void *x, void *y, int slot, int64_t n) {
    run(Normalize{c(x), c(y)}, n, {slot});
  }
  void measure(void *gx, void *z, int64_t n) {
    run(Measure{c(gx), c(z)}, n, {}, {S0, S1, S2}, true);
  }

  void overlap(void *a, void *b, int slot, int64_t n) {
    run(Inner{c(a), c(b)}, n, {}, {slot});
  }
  void misfit(void *s, void *a, void *b, void *r, int slot, int64_t n) {
    run(Misfit{c(s), c(a), c(b), c(r)}, n, {}, {slot});
  }
  void pull(void *x, void *x0, void *r, double lam, int slot, int64_t n) {
    if (x0)
      run(Pull<true>{c(x), c(x0), c(r), real(lam)}, n, {}, {slot});
    else
      run(Pull<false>{c(x), nullptr, c(r), real(lam)}, n, {}, {slot});
  }

  // Updates.
  void descend(void *z, void *g, void *b, double step, int64_t n) {
    run(Descend{c(z), c(g), c(b), real(step)}, n);
  }
  template <class F> void leap(const Leap<F> &l, int64_t n) { run(l, n); }
  void mix(void *x, void *y, double a, double b, int64_t n) {
    run(Mix{c(x), c(y), real(a), real(b)}, n);
  }
  void gap(void *b, void *p, void *q, double rho, void *r, int64_t n) {
    if (q)
      run(Gap<true>{c(b), c(p), c(q), real(rho), c(r)}, n);
    else
      run(Gap<false>{c(b), c(p), nullptr, real(rho), c(r)}, n);
  }
  void clamp(void *z, int64_t n) { run(Clamp{c(z)}, n); }
  void boxed(void *z, double low, double high, int64_t n) {
    run(Boxed{c(z), real(low), real(high)}, n);
  }
  void above(void *z, double least, int64_t n) { run(Above{c(z), real(least)}, n); }
  template <class W> void norm_of(W w, int slot, int64_t n) {
    run(NormOf<W>{w}, n, {}, {slot});
  }
  void mask(void *z, void *p, int64_t n) { run(Mask{c(z), c(p)}, n); }
  template <class W> void assign(W w, void *out, int64_t n) { run(Assign<W>{w, c(out)}, n); }
  template <int N> void both(const Sum<N> &w, const double *d, void *out, void *dual, int64_t n) {
    Both<N> p{w, {}, c(out), c(dual)};
    std::copy_n(d, N, p.d);
    run(p, n);
  }
};

} // namespace mrlang_solvers

#endif
