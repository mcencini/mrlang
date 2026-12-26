// The solvers' passes that read an array beside its neighbours: periodic
// finite differences G along up to four axes, (G x)_k = x[i + e_k] - x[i], as
// mr.Gradient and BART's grad, written once for every device as those of
// passes.h are.
//
// ADMM with total variation keeps one array w = z + u a split.  With
// z = (1 - c) w, its shrinkage, and c one real number an entry (two for the
// derivative of one, which a gradient is solved with), each of its steps is
// one of these passes, with no array for G x or for G^H z.

#ifndef MRLANG_COMMON_DIFFERENCES_H
#define MRLANG_COMMON_DIFFERENCES_H

#include "halves.h"
#include "ops.h"
#include "passes.h"

#include <type_traits>

namespace mrlang_solvers {

// Loops over the axes are gone before the compiler looks at the one over the
// entries, which it turns into vector code only then.
#ifdef __CUDACC__
#define MRLANG_UNROLL _Pragma("unroll")
#else
#define MRLANG_UNROLL _Pragma("GCC unroll 8")
#endif

/// Where the neighbours of an entry are, along each axis, and that one's scale.  With
/// `Pairs` an entry is two real numbers of a real array, one behind the other along its
/// last axis: along that one the first number's neighbour is the second.
template <int D, bool Pairs = false> struct Near {
  int64_t ahead[D], behind[D];
  real scale[D];
  int along; // the axis of the pairs, or -1

  MRLANG_HD Near() : along(-1) {}
  MRLANG_HD void set(int k, int64_t at, const Grid &grid) {
    const int64_t size = grid.size[k], stride = grid.stride[k];
    ahead[k] = at + 1 < size ? stride : -at * stride;
    behind[k] = at ? -stride : (size - 1) * stride;
    scale[k] = real(grid.scale[k]);
    if (Pairs && stride == 1)
      along = k;
  }
  /// The neighbours of entry i of x along axis k, of an array or what is read like one
  template <class X> MRLANG_HD cx after(const X &x, int64_t i, int k) const {
    const cx a = x[i + ahead[k]];
    return Pairs && k == along ? cx{x[i].y, a.x} : a;
  }
  template <class X> MRLANG_HD cx before(const X &x, int64_t i, int k) const {
    const cx a = x[i + behind[k]];
    return Pairs && k == along ? cx{a.y, x[i].x} : a;
  }
  /// The difference along axis k at entry i, without and with the scale
  MRLANG_HD cx raw(const cx *x, int64_t i, int k) const { return after(x, i, k) - x[i]; }
  MRLANG_HD cx step(const cx *x, int64_t i, int k) const { return scale[k] * raw(x, i, k); }
};

/// Whether a pass can read pairs: it says so by `Paired`.
template <class P, class = void> struct TakesPairs : std::false_type {};
template <class P> struct TakesPairs<P, std::void_t<decltype(P::Paired)>> : std::true_type {};

/// The largest eigenvalue that the direction L of a field can have in 1 + E^H E.
inline double steepest(const Grid &grid, int L) {
  double sum = 1 + 2 * grid.scale[L] * grid.scale[L];
  for (int64_t k = 0; k < grid.rank; ++k)
    sum += 2 * grid.scale[k] * grid.scale[k];
  return sum;
}

/// G^H G x, each axis as many times as Grid::times says
template <int D> struct Laplacian {
  const cx *x;
  real times[D];
  template <bool Pairs> MRLANG_HD cx operator()(int64_t i, const Near<D, Pairs> &near) const {
    const cx a = real(2) * x[i];
    cx sum = times[0] * (a - (near.after(x, i, 0) + near.before(x, i, 0)));
    MRLANG_UNROLL
    for (int k = 1; k < D; ++k)
      sum = sum + times[k] * (a - (near.after(x, i, k) + near.before(x, i, k)));
    return sum;
  }
};

/// q += rho G^H G p + lam p + rho t;  <p, q>
template <int D, bool Rest> struct NearCurvature {
  static constexpr int Rank = D, Out = 1;
  static constexpr bool Paired = true;
  Laplacian<D> laplacian;
  cx *q;
  const cx *t;
  real rho, lam;
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *s) const {
    const cx a = laplacian.x[i];
    cx b = q[i] + rho * laplacian(i, near) + lam * a;
    if (Rest)
      b = b + rho * t[i];
    q[i] = b;
    s[0] += dot<S>(a, b);
  }
};

/// |r|^2;  r -= q + rho G^H G x + lam x + rho t
template <int D, bool Rest> struct NearResidual {
  static constexpr int Rank = D, Out = 1;
  static constexpr bool Paired = true;
  Laplacian<D> laplacian;
  cx *r;
  const cx *q, *t;
  real rho, lam;
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *s) const {
    const cx a = r[i];
    s[0] += square<S>(a);
    cx k = q[i] + rho * laplacian(i, near) + lam * laplacian.x[i];
    if (Rest)
      k = k + rho * t[i];
    r[i] = a - k;
  }
};

/// y += f G^H G x
template <int D> struct NearAdd {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = true;
  Laplacian<D> laplacian;
  cx *y;
  real f;
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    y[i] = y[i] + f * laplacian(i, near);
  }
};

/// out = f G^H G x
template <int D> struct NearCurve {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = true;
  Laplacian<D> laplacian;
  cx *out;
  real f;
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    out[i] = f * laplacian(i, near);
  }
};

/// z = (1 - c) w, the shrinkage of a split's w = z + u.  The direction k of w
/// starts at k n, and its c at k each.  W: how w is held, see halves.h.
template <class W> struct Shorter {
  using Array = W;
  using Factor = real;
  W w;
  const real *c;
  int64_t n, each;
  MRLANG_HD cx operator()(int64_t i, int k) const { return (1 - c[i + k * each]) * w[i + k * n]; }
};

/// a and b number by number: what a pair is shrunk by, one factor each.
MRLANG_HD cx each_by(cx a, cx b) { return {a.x * b.x, a.y * b.y}; }
MRLANG_HD cx shorter(real c, cx w) { return (1 - c) * w; }
MRLANG_HD cx shorter(cx c, cx w) { return each_by({1 - c.x, 1 - c.y}, w); }

/// `Shorter` for entries that are pairs of real numbers, each with its c.
template <class W> struct ShorterPairs {
  using Array = W;
  using Factor = cx;
  W w;
  const cx *c;
  int64_t n, each;
  MRLANG_HD cx operator()(int64_t i, int k) const {
    return shorter(c[i + k * each], w[i + k * n]);
  }
};

/// z = m w + e p, the derivative of a shrinkage at p, applied to w: see
/// `tangent` of the backends.
template <class W> struct Leaning {
  using Array = W;
  using Factor = cx; // m and e
  W w;
  const cx *c;
  int64_t n, each;
  const cx *p;
  MRLANG_HD cx operator()(int64_t i, int k) const {
    const cx f = c[i + k * each];
    return f.x * w[i + k * n] + f.y * p[i + k * n];
  }
};

/// z - u, that is 2 z - w, of a split at entry i of direction k
template <class Z> MRLANG_HD cx apart(const Z &z, int64_t i, int k) {
  return real(2) * z(i, k) - z.w[i + k * z.n];
}

/// a z + b w for the shrinkage z of w: what an operation of a layer's list reads of
/// both (runtime/layers.h).  With `apart` the same.
template <class W> struct Shared {
  using Array = W;
  W w;
  const real *c;
  int64_t n, each;
  real both, less; // a + b and a
  MRLANG_HD cx operator()(int64_t i, int k) const {
    return (both - less * c[i + k * each]) * w[i + k * n];
  }
};
template <class W> MRLANG_HD cx apart(const Shared<W> &z, int64_t i, int k) { return z(i, k); }

/// out = b + f G^H (z - u), or with a field v (below) f G^H (z - u - v); b is zero
/// without `Based`
template <int D, class Z, bool Field, bool Based = true> struct Diverge {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = true;
  Z z;
  const cx *b, *v;
  cx *out;
  real f;
  MRLANG_HD cx at(int64_t i, int k) const {
    const cx a = apart(z, i, k);
    return Field ? a - v[i + k * z.n] : a;
  }
  struct Direction {
    const Diverge &pass;
    int k;
    MRLANG_HD cx operator[](int64_t i) const { return pass.at(i, k); }
  };
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    cx sum = {0, 0};
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k)
      sum = sum + near.scale[k] * (near.before(Direction{*this, k}, i, k) - at(i, k));
    out[i] = Based ? b[i] + f * sum : f * sum;
  }
};

/// w += a (G x - z): the dual added to the relaxed G x.
template <int D, class Z> struct Advance {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = true;
  const cx *x;
  Z z;
  typename Z::Array w;
  real a;
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      const int64_t j = i + k * z.n;
      w.put(j, w[j] + a * (near.step(x, i, k) - z(i, k)));
    }
  }
};

// Total generalized variation, a1 |G x + v| + a0 |E v| for the best field v, one
// number a direction (BART's tgv_reg, src/iter/tgv.c).  E v, the symmetrized
// differences, has (D_k v_l + D_l v_k) / 2 at (k, l); its two equal halves are
// kept as one, times root 2, which leaves every norm as it is.  The split's w
// has the D directions of G x + v and then those D (D + 1) / 2.
//
// BART solves for x and v together.  Here v is held once and moves in place, a
// direction at a time, before and after the linear solve for x and in the
// opposite order: symmetric Gauss-Seidel, with which ADMM converges as with the
// joint solution (Li, Sun and Toh, Math. Program. 155, 2016).

/// Where (k, l) of E v is: the diagonal first.
MRLANG_HD constexpr int pair_at(int D, int k, int l) {
  if (k == l)
    return k;
  const int a = k < l ? k : l, b = k < l ? l : k;
  return D + a * (2 * D - a - 1) / 2 + (b - a - 1);
}
constexpr real HALF_ROOT = real(0.70710678118654752440);

/// (E v) at entry i of (k, l)
template <int D>
MRLANG_HD cx strain(const cx *v, int64_t n, int64_t i, const Near<D> &near, int k, int l) {
  const cx *a = v + k * n, *b = v + l * n;
  if (k == l)
    return near.step(b, i, k);
  const real first = HALF_ROOT * near.scale[k], second = HALF_ROOT * near.scale[l];
  return first * near.raw(b, i, k) + second * near.raw(a, i, l);
}

/// q = the direction L of (z1 - u1) - G x - v + E^H (z2 - u2 - E v), the slope
/// that v moves along.
template <int D, int L, class Z> struct Slope {
  static constexpr int Rank = D, Out = 0;
  Z z1, z2;
  const cx *x, *v;
  cx *q;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    const int64_t n = z1.n;
    const cx *a = v + L * n;
    const cx here = a[i];
    cx sum = apart(z1, i, L) - near.step(x, i, L) - here;
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      const int at = pair_at(D, k, L);
      const int64_t j = i + near.behind[k];
      const real s = near.scale[k], half = k == L ? real(1) : real(0.5);
      const real one = (k == L ? real(1) : HALF_ROOT) * s, two = half * s * s;
      const cx second = real(2) * here - (a[i + near.ahead[k]] + a[j]);
      const cx part = apart(z2, j, at) - apart(z2, i, at);
      sum = sum + (one * part - two * second);
      if (k == L)
        continue;
      const cx *b = v + k * n;
      const real both = half * s * near.scale[L];
      sum = sum - both * (near.raw(b, j, L) - near.raw(b, i, L));
    }
    q[i] = sum;
  }
};

/// w += a (G x + v - z1) and a (E v - z2)
template <int D, class Z> struct AdvanceField {
  static constexpr int Rank = D, Out = 0;
  Z z1, z2;
  const cx *x, *v;
  typename Z::Array w;
  real a;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    const int64_t n = z1.n;
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      const int64_t j = i + k * n;
      w.put(j, w[j] + a * (near.step(x, i, k) + v[j] - z1(i, k)));
    }
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k)
      MRLANG_UNROLL
    for (int l = k; l < D; ++l) {
      const int at = pair_at(D, k, l);
      const int64_t j = i + (D + at) * n;
      w.put(j, w[j] + a * (strain(v, n, i, near, k, l) - z2(i, at)));
    }
  }
};

// The same map (x, v) -> (G x + v, E v) and its parts for layers, which take a
// step apart into operations that each have a transpose.

/// The other terms of a `Lift`: of the directions at `Kind` 0, of the strains at 1.
template <int N> struct Others {
  const cx *in[N ? N : 1];
  real c[N ? N : 1];
  int64_t n;
  template <int Kind> MRLANG_HD cx add(cx s, int64_t i, int k, int D) const {
    const int64_t j = i + (Kind ? D + k : k) * n;
    for (int m = 0; m < N; ++m)
      s = s + c[m] * in[m][j];
    return s;
  }
};
/// ... a shrinkage and what it was made of
template <class Z> struct Together {
  Z z1, z2;
  template <int Kind> MRLANG_HD cx add(cx s, int64_t i, int k, int) const {
    return s + (Kind ? z2(i, k) : z1(i, k));
  }
};

/// out = a (G x, 0) + b (v, E v) + the others; or, not `Second`, only the D
/// directions of G x.
template <int D, bool X, bool V, class More, class W, bool Second = true> struct Lift {
  static constexpr int Rank = D, Out = 0;
  const cx *x, *v;
  real a, b;
  More more;
  W out;
  int64_t n;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      cx s = {0, 0};
      if constexpr (X)
        s = s + a * near.step(x, i, k);
      if constexpr (V)
        s = s + b * v[i + k * n];
      out.put(i + k * n, more.template add<0>(s, i, k, D));
    }
    MRLANG_UNROLL
    for (int k = 0; Second && k < D; ++k)
      MRLANG_UNROLL
    for (int l = k; l < D; ++l) {
      cx s = {0, 0};
      if constexpr (V)
        s = b * strain(v, n, i, near, k, l);
      const int at = pair_at(D, k, l);
      out.put(i + (D + at) * n, more.template add<1>(s, i, at, D));
    }
  }
};

/// The transposes: out = G^H w, or a field w + E^H w
template <int D, bool Field> struct Drop {
  static constexpr int Rank = D, Out = 0;
  const cx *w;
  cx *out;
  int64_t n;
  MRLANG_HD cx back(int64_t i, const Near<D> &near, int at, int k) const {
    const cx *a = w + at * n;
    return near.scale[k] * (a[i + near.behind[k]] - a[i]);
  }
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    if constexpr (Field) {
      MRLANG_UNROLL
      for (int l = 0; l < D; ++l) {
        cx s = w[i + l * n];
        MRLANG_UNROLL
        for (int k = 0; k < D; ++k)
          s = s + (k == l ? real(1) : HALF_ROOT) * back(i, near, D + pair_at(D, k, l), k);
        out[i + l * n] = s;
      }
    } else {
      cx s = {0, 0};
      MRLANG_UNROLL
      for (int k = 0; k < D; ++k)
        s = s + back(i, near, k, k);
      out[i] = s;
    }
  }
};

/// The second of them for a split's z - u, of the directions and of the strains.
template <int D, class Z> struct PullField {
  static constexpr int Rank = D, Out = 0;
  Z z1, z2;
  cx *out;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    MRLANG_UNROLL
    for (int l = 0; l < D; ++l) {
      cx s = apart(z1, i, l);
      MRLANG_UNROLL
      for (int k = 0; k < D; ++k) {
        const int at = pair_at(D, k, l);
        s = s + (k == l ? real(1) : HALF_ROOT) * near.scale[k] *
                    (apart(z2, i + near.behind[k], at) - apart(z2, i, at));
      }
      out[i + l * z1.n] = s;
    }
  }
};

/// The direction L of a sweep p from zero with (1 + E^H E) p = r, where r was:
/// that of `Slope`, after those before L or, with `Back`, behind it.
template <int D, int L, bool Back> struct Sweep {
  static constexpr int Rank = D, Out = 0;
  cx *p;
  int64_t n;
  real step;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    cx s = p[i + L * n];
    MRLANG_UNROLL
    for (int k = Back ? L + 1 : 0; k < (Back ? D : L); ++k) {
      const cx *b = p + k * n;
      const int64_t j = i + near.behind[k];
      const real both = real(0.5) * near.scale[k] * near.scale[L];
      s = s - both * (near.raw(b, j, L) - near.raw(b, i, L));
    }
    p[i + L * n] = step * s;
  }
};

/// out = of_g g + of_z z + of_w w for a split's w = z + u, where z, its proximal
/// step, is (1 - c) w.  g may be null; out may be w or g.
template <class W, class O> struct Blend {
  W w;
  const cx *g;
  O out;
  real of_g, of_z, of_w;
  MRLANG_HD void put(int64_t i, cx z) const {
    const cx a = of_z * z + of_w * w[i];
    out.put(i, g ? of_g * g[i] + a : a);
  }
};

/// The proximal steps that take each entry alone: a factor, or the parts kept
/// at zero or above.
template <bool Clamped, class W, class O> struct Blended {
  static constexpr int In = 0, Out = 0;
  Blend<W, O> b;
  real f;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const cx a = b.w[i];
    b.put(i, Clamped ? cx{a.x < 0 ? real(0) : a.x, a.y < 0 ? real(0) : a.y} : f * a);
  }
};

/// What a shrinkage does with an entry and its c (`shrunk` of a backend).
template <class W, class O> struct Shrunk {
  Blend<W, O> b;
  /// c: one, or with pairs one for each of the two numbers
  template <class C> MRLANG_HD void operator()(int64_t i, C c) const {
    b.put(i, shorter(c, b.w[i]));
  }
};

/// Likewise with the m and e of the derivative of one at p (`leaning`).
template <class W, class O> struct Leaned {
  Blend<W, O> b;
  const cx *p;
  MRLANG_HD void operator()(int64_t i, cx f) const { b.put(i, f.x * b.w[i] + f.y * p[i]); }
};

/// Keeps the factors, once for all the directions that share them: then n is
/// that of one, and else zero.
template <class T> struct Keep {
  T *c;
  int64_t n;
  MRLANG_HD void operator()(int64_t i, T v) const {
    if (n == 0 || i < n)
      c[i] = v;
  }
};

/// The passes above on a backend with `near(pass, grid, n, out slot)`, called with the number of
/// axes known to the compiler.
template <class Backend> struct Differences {
  Backend &v;
  const Grid &grid;
  int64_t n;

  template <class F> void ranked(F f) const {
    switch (grid.rank) {
    case 1:
      return f(std::integral_constant<int, 1>{});
    case 2:
      return f(std::integral_constant<int, 2>{});
    case 3:
      return f(std::integral_constant<int, 3>{});
    default:
      return f(std::integral_constant<int, 4>{});
    }
  }
  /// f(0), f(1), ... with numbers known to the compiler
  template <int D, int K = 0, class F> static void each(bool back, F f) {
    if constexpr (K < D) {
      if (back)
        f(std::integral_constant<int, D - 1 - K>{});
      else
        f(std::integral_constant<int, K>{});
      each<D, K + 1>(back, f);
    }
  }
  template <int D> Laplacian<D> laplacian(void *x) const {
    Laplacian<D> out;
    out.x = static_cast<cx *>(x);
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k)
      out.times[k] = real(grid.times[k]);
    return out;
  }
  static cx *c(void *p) { return static_cast<cx *>(p); }

  void curvature(void *p, void *q, void *t, double rho, double lam) const {
    ranked([&](auto d) {
      constexpr int D = d;
      const auto l = laplacian<D>(p);
      if (t)
        v.near(NearCurvature<D, true>{l, c(q), c(t), real(rho), real(lam)}, grid, n, PQ);
      else
        v.near(NearCurvature<D, false>{l, c(q), nullptr, real(rho), real(lam)}, grid, n, PQ);
    });
  }
  void residual(void *x, void *r, void *q, void *t, double rho, double lam) const {
    ranked([&](auto d) {
      constexpr int D = d;
      const auto l = laplacian<D>(x);
      if (t)
        v.near(NearResidual<D, true>{l, c(r), c(q), c(t), real(rho), real(lam)}, grid, n, SIZE);
      else
        v.near(NearResidual<D, false>{l, c(r), c(q), nullptr, real(rho), real(lam)}, grid, n, SIZE);
    });
  }
  void add(void *x, void *y, double f) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(NearAdd<D>{laplacian<D>(x), c(y), real(f)}, grid, n, -1);
    });
  }
  void curve(void *x, double f, void *out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(NearCurve<D>{laplacian<D>(x), c(out), real(f)}, grid, n, -1);
    });
  }
  /// `field`: v of a total generalized variation, or null
  template <class Z> void diverge(Z z, void *b, void *field, double f, void *out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if (field)
        v.near(Diverge<D, Z, true>{z, c(b), c(field), c(out), real(f)}, grid, n, -1);
      else
        v.near(Diverge<D, Z, false>{z, c(b), nullptr, c(out), real(f)}, grid, n, -1);
    });
  }
  /// The same with nothing beside it.
  template <class Z> void diverge(Z z, void *field, void *out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if (field)
        v.near(Diverge<D, Z, true, false>{z, nullptr, c(field), c(out), 1}, grid, n, -1);
      else
        v.near(Diverge<D, Z, false, false>{z, nullptr, nullptr, c(out), 1}, grid, n, -1);
    });
  }
  /// Every direction of the field once, from the last with `back`; q is free.
  template <class Z> void settle(Z z1, Z z2, void *x, void *field, void *q, bool back) const {
    ranked([&](auto d) {
      constexpr int D = d;
      each<D>(back, [&](auto l) {
        constexpr int L = l;
        v.near(Slope<D, L, Z>{z1, z2, c(x), c(field), c(q)}, grid, n, -1);
        v.combine(true, 1.0 / steepest(grid, L), q, c(field) + L * n, n);
      });
    });
  }
  /// See `Lift`.  Without x or v these are null; `terms` is 0 to 2.
  void lift(void *x, void *field, double a, double b, int terms, void *const *in, const double *by,
            void *out, bool gradient = false) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if (!terms)
        return lift<D>(x, field, a, b, Others<0>{}, Whole{c(out)}, gradient);
      Others<2> more;
      for (int m = 0; m < 2; ++m) { // one alone counts twice, half of it each time
        more.in[m] = c(in[terms == 1 ? 0 : m]);
        more.c[m] = real(terms == 1 ? by[0] / 2 : by[m]);
      }
      more.n = n;
      lift<D>(x, field, a, b, more, Whole{c(out)}, gradient);
    });
  }
  /// ... with a z + b w of the directions and of the strains.
  template <class Z>
  void lift(void *x, void *field, double a, double b, Z z1, Z z2, typename Z::Array out,
            bool gradient) const {
    ranked([&](auto d) {
      constexpr int D = d;
      lift<D>(x, field, a, b, Together<Z>{z1, z2}, out, gradient);
    });
  }
  template <int D, class More, class W>
  void lift(void *x, void *field, double a, double b, More more, W out, bool gradient) const {
    auto run = [&](auto has_x, auto has_v, auto second) {
      constexpr bool X = has_x, V = has_v, E = second;
      v.near(Lift<D, X, V, More, W, E>{c(x), c(field), real(a), real(b), more, out, n}, grid, n,
             -1);
    };
    const std::true_type yes;
    const std::false_type no;
    if (gradient)
      run(yes, no, no);
    else if (x && field)
      run(yes, yes, yes);
    else if (x)
      run(yes, no, yes);
    else
      run(no, yes, yes);
  }
  void drop(void *w, void *out, bool field) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if (field)
        v.near(Drop<D, true>{c(w), c(out), n}, grid, n, -1);
      else
        v.near(Drop<D, false>{c(w), c(out), n}, grid, n, -1);
    });
  }
  template <class Z> void pull(Z z1, Z z2, void *out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(PullField<D, Z>{z1, z2, c(out)}, grid, n, -1);
    });
  }
  void sweep(void *p, bool back) const {
    ranked([&](auto d) {
      constexpr int D = d;
      each<D>(back, [&](auto l) {
        constexpr int L = l;
        const real step = real(1.0 / steepest(grid, L));
        if (back)
          v.near(Sweep<D, L, true>{c(p), n, step}, grid, n, -1);
        else
          v.near(Sweep<D, L, false>{c(p), n, step}, grid, n, -1);
      });
    });
  }
  template <class Z>
  void advance(void *x, Z z1, Z z2, void *field, typename Z::Array w, double a) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(AdvanceField<D, Z>{z1, z2, c(x), c(field), w, real(a)}, grid, n, -1);
    });
  }
  template <class Z> void advance(void *x, Z z, typename Z::Array w, double a) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(Advance<D, Z>{c(x), z, w, real(a)}, grid, n, -1);
    });
  }
};

} // namespace mrlang_solvers

#endif
