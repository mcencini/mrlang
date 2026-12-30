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
#include <utility>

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

/// Whether a pass reads pairs: it says so by `Paired`.
template <class P, class = void> struct TakesPairs : std::false_type {};
template <class P> struct TakesPairs<P, std::enable_if_t<P::Paired>> : std::true_type {};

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

/// a and b number by number: what a pair of real numbers is shrunk by, one factor each.
MRLANG_HD cx each_by(cx a, cx b) { return {a.x * b.x, a.y * b.y}; }
MRLANG_HD cx each_by(real a, cx b) { return a * b; }
MRLANG_HD real less(real a, real b, real c) { return a - b * c; }
MRLANG_HD cx less(real a, real b, cx c) { return {a - b * c.x, a - b * c.y}; }

/// a z + b w for the shrinkage z = (1 - c) w, what an operation of a layer's list reads
/// of both (runtime/layers.h).  The direction k of w starts at k n, and its c at k each.
/// W: how w is held, see halves.h.  C: cx where an entry is a pair of real numbers, each
/// with its c.
template <class W, class C = real> struct Shared {
  static constexpr bool Paired = std::is_same_v<C, cx>;
  using Array = W;
  W w;
  const C *c;
  int64_t n, each;
  real both, of_z; // a + b and a
  MRLANG_HD cx operator()(int64_t i, int k) const { return of(w[i + k * n], c[i + k * each]); }
  MRLANG_HD cx of(cx a, C by) const { return each_by(less(both, of_z, by), a); }
};

/// c w, read as `Shared` is
template <class W> struct Alone {
  static constexpr bool Paired = false;
  W w;
  int64_t n;
  real c;
  MRLANG_HD cx operator()(int64_t i, int k) const { return of(w[i + k * n], 1); }
  MRLANG_HD cx of(cx a, real) const { return c * a; }
};

/// The same for the derivative z = m w + e p of a shrinkage at p, applied to w: see
/// `tangent` of the backends.  P: how p is read.
template <class W, class P> struct Leaning {
  static constexpr bool Paired = false;
  using Array = W;
  W w;
  const cx *c; // m and e
  int64_t n, each;
  real both, less;
  P p;
  MRLANG_HD cx operator()(int64_t i, int k) const {
    const cx f = c[i + k * each];
    return (both - less * (1 - f.x)) * w[i + k * n] + (less * f.y) * p[i + k * n];
  }
};

/// Where a pass writes its result: into an array, or into the two sums of it and other
/// arrays that would read it next, which then need not wait for it.
MRLANG_HD void put(cx *out, int64_t i, cx s) { out[i] = s; }
struct Into {
  struct Held {
    cx out, dual;
  };
  const cx *in[2];
  real c[2], d[2], of_c, of_d; // of the others and of the result, in either sum
  cx *out, *dual;
};
MRLANG_HD Into::Held held(const Into &to, int64_t i, cx s) {
  const cx a = to.in[0][i], b = to.in[1][i];
  return {to.of_c * s + to.c[0] * a + to.c[1] * b, to.of_d * s + to.d[0] * a + to.d[1] * b};
}
MRLANG_HD void keep(const Into &to, int64_t i, const Into::Held &a) {
  to.out[i] = a.out;
  to.dual[i] = a.dual;
}
MRLANG_HD void put(const Into &to, int64_t i, cx s) { keep(to, i, held(to, i, s)); }

// The same for `cx *` and for what is held as halves.h says.
MRLANG_HD cx held(cx *, int64_t, cx s) { return s; }
MRLANG_HD void keep(cx *out, int64_t i, cx a) { out[i] = a; }
template <class W> MRLANG_HD typename W::Held held(const W &out, int64_t, cx s) {
  return out.held(s);
}
template <class W> MRLANG_HD void keep(const W &out, int64_t i, typename W::Held a) {
  out.keep(i, a);
}

#if defined(__CUDACC__) || defined(MRLANG_CARD_ON_HOST) // the tests'
#define MRLANG_LATER
#endif
/// The N results of an entry, result k at i + k n.  A card stores them behind the last one:
/// its compiler moves no load over a store that may be to the same place, so each result
/// stored at once would make a thread wait for memory once more.  A processor stores them
/// at once, in vector code.
template <int N, class To> struct Results {
  const To &to;
  int64_t i, n;
#ifdef MRLANG_LATER
  decltype(held(std::declval<const To &>(), 0, cx())) kept[N];
#endif
  MRLANG_HD Results(const To &to, int64_t i, int64_t n) : to(to), i(i), n(n) {}
  MRLANG_HD void operator()(int k, cx s) {
#ifdef MRLANG_LATER
    kept[k] = held(to, i + k * n, s);
#else
    keep(to, i + k * n, held(to, i + k * n, s));
#endif
  }
  MRLANG_HD void done() const {
#ifdef MRLANG_LATER
    MRLANG_UNROLL
    for (int k = 0; k < N; ++k)
      keep(to, i + k * n, kept[k]);
#endif
  }
};
/// run(where to), in one kernel for both: a card's `Into` without a `dual` is an array.  Both
/// are written out, for a condition beside each store takes up to 85 registers more.
template <class Run> MRLANG_HD void written(cx *out, const Run &run) { run(out); }
template <class Run> MRLANG_HD void written(const Into &to, const Run &run) {
  if (to.dual)
    run(to);
  else
    run(to.out);
}

/// out = G^H z, or with a field v (below) G^H (z - v)
template <int D, class Z, bool Field, class To = cx *> struct Diverge {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = !Field;
  Z z;
  const cx *v;
  To out;
  template <class I> MRLANG_HD cx at(I i, int k) const {
    if constexpr (Field)
      return z(i, k) - v[i + k * z.n];
    else
      return z(i, k);
  }
  struct Direction {
    const Diverge &pass;
    int k;
    template <class I> MRLANG_HD cx operator[](I i) const { return pass.at(i, k); }
  };
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    written(out, [&](const auto &to) { put(to, i, made(i, near)); });
  }
  /// The entry `i`, a number or what else `near` and z take for one
  template <class I, class N> MRLANG_HD cx made(I i, const N &near) const {
    cx sum = {0, 0};
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k)
      sum = sum + near.scale[k] * (near.before(Direction{*this, k}, i, k) - at(i, k));
    return sum;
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
template <class V, class N>
MRLANG_HD cx strain(const V &v, int64_t n, int64_t i, const N &near, int k, int l) {
  const V a = v + k * n, b = v + l * n;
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
    cx sum = z1(i, L) - near.step(x, i, L) - here;
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      const int at = pair_at(D, k, L);
      const int64_t j = i + near.behind[k];
      const real s = near.scale[k], half = k == L ? real(1) : real(0.5);
      const real one = (k == L ? real(1) : HALF_ROOT) * s, two = half * s * s;
      const cx second = real(2) * here - (a[i + near.ahead[k]] + a[j]);
      const cx part = z2(j, at) - z2(i, at);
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
/// ... c w, however w is held
template <class W> struct Scaled {
  W w;
  real c;
  int64_t n;
  template <int Kind> MRLANG_HD cx add(cx s, int64_t i, int k, int D) const {
    return s + c * w[i + (Kind ? D + k : k) * n];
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
/// directions of G x.  A: how x and v are read, which only `near` has to know.
template <int D, bool X, bool V, class More, class W, bool Second = true, class A = const cx *>
struct Lift {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = !Second, Strains = Second;
  static constexpr int ALL = D + (Second ? D * (D + 1) / 2 : 0);
  A x, v;
  real a, b;
  More more;
  W out;
  int64_t n;
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    Results<ALL, W> results(out, i, n);
    made(i, near, [&](int k, cx s) { results(k, s); });
    results.done();
  }
  /// put(k, the entry of direction or strain k)
  template <class N, class F> MRLANG_HD void made(int64_t i, const N &near, F put) const {
    MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      cx s = {0, 0};
      if constexpr (X)
        s = s + a * near.step(x, i, k);
      if constexpr (V)
        s = s + b * (v + k * n)[i];
      put(k, more.template add<0>(s, i, k, D));
    }
    MRLANG_UNROLL
    for (int k = 0; Second && k < D; ++k)
      MRLANG_UNROLL
    for (int l = k; l < D; ++l) {
      cx s = {0, 0};
      if constexpr (V)
        s = b * strain(v, n, i, near, k, l);
      const int at = pair_at(D, k, l);
      put(D + at, more.template add<1>(s, i, at, D));
    }
  }
};

/// The derivative of a shrinkage of all directions, or all strains, of a place together, or
/// `apart` of each: as `tangent` of the backends, on numbers that are not in memory yet.
template <class P> struct Tangent {
  P point;
  Layout l;
  real t, lift;
  bool rest, apart;
  int64_t n;

  /// The point's N numbers of a place.
  template <int N> MRLANG_HD void read(int64_t i, cx *a) const {
    MRLANG_UNROLL
    for (int k = 0; k < N; ++k)
      a[k] = point[i + k * n];
  }
  /// b, where the point is a.
  template <int N> MRLANG_HD void group(int64_t i, const cx *a, cx *b) const {
    real m = 0, d = 0;
    MRLANG_UNROLL
    for (int k = 0; k < N; ++k) {
      m += a[k].x * a[k].x + a[k].y * a[k].y;
      d += a[k].x * b[k].x + a[k].y * b[k].y;
    }
    const real by = l.factor(i), length = std::sqrt(m);
    const Bend bend(m, d, length, length + by * lift, by * t, rest);
    MRLANG_UNROLL
    for (int k = 0; k < N; ++k)
      b[k] = bend(b[k], a[k]);
  }
  template <int N> MRLANG_HD void apply(int64_t i, const cx *a, cx *b) const {
    if (t <= 0) { // the derivative of nothing taken off is all of it
      MRLANG_UNROLL
      for (int k = 0; rest && k < N; ++k)
        b[k] = {0, 0};
      return;
    }
    if (!apart)
      return group<N>(i, a, b);
    MRLANG_UNROLL
    for (int k = 0; k < N; ++k)
      group<1>(i + k * n, a + k, b + k);
  }
  /// Whether it is one of `count` numbers a place, each `n` entries from the next.
  static bool fits(const Layout &l, int64_t n, int count) {
    const int64_t together = l.joint[0] * l.joint[1];
    if (l.pairs || l.kept[0] * l.kept[1] * together != n * count)
      return false;
    if (together == 1)
      return true;
    uint32_t there = 0;
    for (int64_t a = 0; together == count && a < l.joint[0]; ++a)
      for (int64_t b = 0; b < l.joint[1]; ++b) {
        const int64_t at = a * l.joint_stride[0] + b * l.joint_stride[1];
        if (at % n == 0 && at / n >= 0 && at / n < count)
          there |= 1u << (at / n);
      }
    return there == (1u << count) - 1;
  }
};

/// A Lift and the derivatives applied to it, in one pass: nobody else sees it before.
template <class L, class P> struct Derived {
  static constexpr int Rank = L::Rank, Out = 0;
  static constexpr int ALL = L::ALL, STRAINS = ALL - Rank;
  L lift;
  Tangent<P> one, two;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<Rank> &near, S *) const {
    cx a[ALL], b[ALL]; // the points beside the neighbours: one wait for both
    one.template read<Rank>(i, a);
    if constexpr (L::Strains)
      two.template read<STRAINS>(i, a + Rank);
    lift.made(i, near, [&](int k, cx s) { b[k] = s; });
    one.template apply<Rank>(i, a, b);
    if constexpr (L::Strains)
      two.template apply<STRAINS>(i, a + Rank, b + Rank);
    MRLANG_UNROLL
    for (int k = 0; k < ALL; ++k)
      lift.out.put(i + k * lift.n, b[k]);
  }
};

/// The transposes: out = G^H w, or a field w + E^H w
template <int D, bool Field, class W = Whole, class To = cx *> struct Drop {
  static constexpr int Rank = D, Out = 0;
  static constexpr bool Paired = !Field;
  W w;
  To out;
  int64_t n;
  template <bool Pairs>
  MRLANG_HD cx back(int64_t i, const Near<D, Pairs> &near, int at, int k) const {
    const W a = w + at * n;
    return near.scale[k] * (near.before(a, i, k) - a[i]);
  }
  template <class S, bool Pairs>
  MRLANG_HD void operator()(int64_t i, const Near<D, Pairs> &near, S *) const {
    written(out, [&](const auto &to) {
      if constexpr (Field) {
        Results<D, std::decay_t<decltype(to)>> results(to, i, n);
        MRLANG_UNROLL
        for (int l = 0; l < D; ++l) {
          cx s = w[i + l * n];
          MRLANG_UNROLL
          for (int k = 0; k < D; ++k)
            s = s + (k == l ? real(1) : HALF_ROOT) * back(i, near, D + pair_at(D, k, l), k);
          results(l, s);
        }
        results.done();
      } else {
        cx s = {0, 0};
        MRLANG_UNROLL
        for (int k = 0; k < D; ++k)
          s = s + back(i, near, k, k);
        put(to, i, s);
      }
    });
  }
};

/// The second of them for a split's z - u, of the directions and of the strains.
template <int D, class Z, class To = cx *> struct PullField {
  static constexpr int Rank = D, Out = 0;
  Z z1, z2;
  To out;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    written(out, [&](const auto &to) {
      Results<D, std::decay_t<decltype(to)>> results(to, i, z1.n);
      made(i, near, [&](int l, cx s) { results(l, s); });
      results.done();
    });
  }
  struct Strain {
    const Z &z;
    int at;
    template <class I> MRLANG_HD cx operator[](I i) const { return z(i, at); }
  };
  /// put(l, the entry `i` of direction l); `i` as in `Diverge::made`
  template <class I, class N, class F> MRLANG_HD void made(I i, const N &near, F put) const {
    MRLANG_UNROLL
    for (int l = 0; l < D; ++l) {
      cx s = z1(i, l);
      MRLANG_UNROLL
      for (int k = 0; k < D; ++k) {
        const Strain of{z2, pair_at(D, k, l)};
        s = s + (k == l ? real(1) : HALF_ROOT) * near.scale[k] * (near.before(of, i, k) - of[i]);
      }
      put(l, s);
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

// --- all passes of a turn in one sweep ----------------------------------------------
//
// The passes of a primal-dual turn read what the one before them wrote, at an entry and at
// its neighbours.  Sent through memory plane by plane, they can hand that on: the bodies
// above stay as they are, but read a plane that is at hand.

/// In place of an entry's number: the one of the plane at hand, and that a plane before.
struct Here {
  int64_t i;
};
struct Before {};

/// The neighbours of an entry that is not the first along any axis; 0 is that of the planes.
template <int D> struct Within {
  real scale[D];
  int64_t stride[D];
  template <class X> MRLANG_HD cx before(const X &x, Here at, int k) const {
    return k == 0 ? x[Before{}] : x[at.i - stride[k]];
  }
};

/// An entry's w and c of `Shared`, read already, for its directions or its strains
template <class Z> struct Hand {
  Z z;
  const cx *w;
  real c;
  MRLANG_HD cx entry(int k) const { return z.of(w[k], c); }
  MRLANG_HD cx operator()(int64_t, int k) const { return entry(k); }
};
/// ... and its neighbours: a plane before from `under`, the others from memory
template <class Z> struct Beside {
  static constexpr bool Paired = false;
  Hand<Z> here, under;
  MRLANG_HD cx operator()(int64_t i, int k) const { return here.z(i, k); }
  MRLANG_HD cx operator()(Here, int k) const { return here.entry(k); }
  MRLANG_HD cx operator()(Before, int k) const { return under.entry(k); }
};

/// Two planes of an array, of which entry i is one of the first, and its neighbours
struct Planes {
  const cx *now, *next;
  MRLANG_HD cx operator[](int64_t i) const { return now[i]; }
  MRLANG_HD Planes operator+(int64_t n) const { return {now + n, next + n}; }
};
template <int D> struct Between {
  real scale[D];
  int64_t ahead[D];
  MRLANG_HD cx raw(const Planes &x, int64_t i, int k) const {
    return (k == 0 ? x.next[i] : x.now[i + ahead[k]]) - x.now[i];
  }
  MRLANG_HD cx step(const Planes &x, int64_t i, int k) const { return scale[k] * raw(x, i, k); }
};

/// How many directions and strains there are of an image, with a field or without.
MRLANG_HD constexpr int lifted(int D, bool field) { return D + (field ? D * (D + 1) / 2 : 0); }

/// What a turn's passes beside its product do at an entry: two updates, of an image by G^H of
/// what `End` makes of the duals w, and with `Field` of a field, in two sums each; and G of one
/// sum of either, lifted into w as `End` says.
///
/// That sum is `Into::dual`.  Between the blocks of a sweep it is read from its array; further
/// in it is written only if `Kept`, for whoever reads the image's after the lift.
template <int D, class End, bool Field, bool Kept> struct Swept {
  static constexpr int Rank = D, DUALS = lifted(D, Field), GROUPS = Field ? 2 : 1;
  static constexpr int MADE = Field ? 1 + D : 1; // the image and the field's directions
  using W = typename End::Array;
  using Z = typename End::Z;
  /// What an entry has before the turn.
  struct Duals {
    cx w[DUALS];
    real c[GROUPS];
  };

  End end;
  real a, b; // of the image's and the field's part in the lift
  Into image, field;

  MRLANG_HD Beside<Z> beside(int which, int g, const Duals &here, const Duals &under) const {
    const Z z = end.z(which, g);
    return {{z, here.w + g * D, here.c[g]}, {z, under.w + g * D, under.c[g]}};
  }
  MRLANG_HD void read(int64_t i, Duals &to) const {
    MRLANG_UNROLL
    for (int k = 0; k < DUALS; ++k)
      to.w[k] = end.w[i + k * end.n];
    MRLANG_UNROLL
    for (int g = 0; g < GROUPS; ++g)
      to.c[g] = end.factor(i, g);
  }
  /// The two updates from memory alone, as passes of their own
  template <bool Pairs> MRLANG_HD void edge(int64_t i, const Near<D, Pairs> &near) const {
    const cx x = Diverge<D, Z, false, Into>{end.z(DOWN, 0), nullptr, image}.made(i, near);
    store(i, x, [&](auto put) {
      PullField<D, Z, Into>{end.z(PULL, 0), end.z(PULL, Field), field}.made(i, near, put);
    });
  }
  /// ... and between planes, with what the lift reads of them
  MRLANG_HD void update(int64_t i, const Within<D> &near, const Duals &here, const Duals &under,
                        cx *made) const {
    using B = Beside<Z>;
    const Diverge<D, B, false, Into> down{beside(DOWN, 0, here, under), nullptr, image};
    const cx x = down.made(Here{i}, near);
    store(i, x,
          [&](auto put) {
            const PullField<D, B, Into> pull{beside(PULL, 0, here, under),
                                             beside(PULL, Field, here, under), field};
            pull.made(Here{i}, near, put);
          },
          made);
  }
  /// What `edge` left for the lift
  MRLANG_HD void again(int64_t i, cx *made) const {
    made[0] = image.dual[i];
    MRLANG_UNROLL
    for (int k = 1; k < MADE; ++k)
      made[k] = field.dual[i + (k - 1) * end.n];
  }
  /// The lift from `planes`, whose arrays are `pitch` entries apart, at their entry `at`
  MRLANG_HD void lift(int64_t i, const Between<D> &near, const Planes &planes, int64_t at,
                      int64_t pitch, const Duals &here) const {
    using H = Hand<Z>;
    const Together<H> both{{end.z(UP, 0), here.w, here.c[0]},
                           {end.z(UP, Field), here.w + Field * D, here.c[Field]}};
    const Lift<D, true, Field, Together<H>, W, Field, Planes> up{
        planes, planes + pitch, a, b, both, end.w, pitch};
    end.template finish<Field>(i, [&](auto put) { up.made(at, near, put); });
  }
  enum { DOWN, PULL, UP };

private:
  /// Stores behind the last load.
  template <class F> MRLANG_HD void store(int64_t i, cx x, F pull, cx *made = nullptr) const {
    const Into::Held first = held(image, i, x);
    Into::Held rest[D];
    if constexpr (Field)
      pull([&](int k, cx s) { rest[k] = held(field, i + k * end.n, s); });
    image.out[i] = first.out;
    if (Kept || !made)
      image.dual[i] = first.dual;
    if (made)
      made[0] = first.dual;
    if constexpr (Field)
      MRLANG_UNROLL
    for (int k = 0; k < D; ++k) {
      field.out[i + k * end.n] = rest[k].out;
      if (made)
        made[1 + k] = rest[k].dual;
      else
        field.dual[i + k * end.n] = rest[k].dual;
    }
  }
};

/// The `End` of a turn that shrinks w: with the factors for it (`Shared`), and those of the next
/// turn made of the w that it leaves.
template <int D, class W> struct Shrinking {
  using Array = W;
  using Z = Shared<W>;
  W w;
  int64_t n;
  real *c;
  int64_t second; // where the strains' factors begin
  real both[3], of_z[3];
  Layout layout[2];
  real t[2];

  MRLANG_HD Z z(int which, int g) const {
    return {w + g * D * n, c + g * second, n, 0, both[which], of_z[which]};
  }
  MRLANG_HD real factor(int64_t i, int g) const { return c[i + g * second]; }
  template <bool Field, class Made> MRLANG_HD void finish(int64_t i, Made made) const {
    constexpr int DUALS = lifted(D, Field), GROUPS = Field ? 2 : 1;
    typename W::Held held[DUALS];
    made([&](int k, cx s) { held[k] = w.held(s); });
    real by[GROUPS];
    MRLANG_UNROLL
    for (int g = 0; g < GROUPS; ++g) {
      real m = 0;
      MRLANG_UNROLL
      for (int k = g * D; k < (g ? DUALS : D); ++k)
        m += square<real>(w.read(held[k])); // as whoever reads w
      const real most = t[g] * layout[g].factor(i), size = std::sqrt(m);
      by[g] = most > 0 ? most / (size > most ? size : most) : real(0);
    }
    MRLANG_UNROLL
    for (int k = 0; k < DUALS; ++k)
      w.keep(i + k * n, held[k]);
    MRLANG_UNROLL
    for (int g = 0; g < GROUPS; ++g)
      c[i + g * second] = by[g];
  }
};

/// That of a turn of its transpose, which applies the derivatives of shrinkages to what is
/// lifted, as `Derived` does.
template <int D, class W, class P> struct Bending {
  using Array = W;
  using Z = Alone<W>;
  W w;
  int64_t n;
  real by[3];
  Tangent<P> one, two;

  MRLANG_HD Z z(int which, int g) const { return {w + g * D * n, n, by[which]}; }
  MRLANG_HD real factor(int64_t, int) const { return 1; }
  template <bool Field, class Made> MRLANG_HD void finish(int64_t i, Made made) const {
    constexpr int DUALS = lifted(D, Field);
    cx a[DUALS], s[DUALS];
    one.template read<D>(i, a);
    if constexpr (Field)
      two.template read<DUALS - D>(i, a + D);
    made([&](int k, cx b) { s[k] = b; });
    one.template apply<D>(i, a, s);
    if constexpr (Field)
      two.template apply<DUALS - D>(i, a + D, s + D);
    MRLANG_UNROLL
    for (int k = 0; k < DUALS; ++k)
      w.put(i + k * n, s[k]);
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
  /// `out`: an array, or `Into`, here and below.
  template <class Z, class To> void diverge(Z z, void *field, To out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if constexpr (!Z::Paired)
        if (field)
          return v.near(Diverge<D, Z, true, To>{z, c(field), out}, grid, n, -1);
      v.near(Diverge<D, Z, false, To>{z, nullptr, out}, grid, n, -1);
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
  Others<2> others(int terms, void *const *in, const double *by) const {
    Others<2> more;
    for (int m = 0; m < 2; ++m) { // one alone counts twice, half of it each time
      more.in[m] = c(in[terms == 1 ? 0 : m]);
      more.c[m] = real(terms == 1 ? by[0] / 2 : by[m]);
    }
    more.n = n;
    return more;
  }
  /// See `Lift`.  Without x or v these are null; `terms` is 0 to 2.
  void lift(void *x, void *field, double a, double b, int terms, void *const *in, const double *by,
            void *out, bool gradient = false) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if (!terms)
        return lift<D>(x, field, a, b, Others<0>{}, Whole{c(out)}, gradient);
      lift<D>(x, field, a, b, others(terms, in, by), Whole{c(out)}, gradient);
    });
  }
  /// ... with a z + b w of the directions and of the strains.
  template <class Z>
  void lift(void *x, void *field, double a, double b, Z z1, Z z2, typename Z::Array out,
            bool gradient) const {
    ranked([&](auto d) {
      constexpr int D = d;
      const Together<Z> both{z1, z2};
      if constexpr (Z::Paired)
        v.near(Lift<D, true, false, Together<Z>, typename Z::Array, false>{c(x), nullptr, real(a),
                                                                           0, both, out, n},
               grid, n, -1);
      else
        lift<D>(x, field, a, b, both, out, gradient);
    });
  }
  /// See `Derived`: of an image and other terms, or of an image with its field.
  template <class More, class W, class P>
  void derived(void *x, void *field, double a, double b, const More &more, W out,
               const Tangent<P> &one, const Tangent<P> &two) const {
    ranked([&](auto d) {
      constexpr int D = d;
      auto run = [&](auto second) {
        constexpr bool E = second;
        using L = Lift<D, true, E, More, W, E>;
        const L made{c(x), c(field), real(a), real(b), more, out, n};
        v.near(Derived<L, P>{made, one, two}, grid, n, -1);
      };
      if (field)
        run(std::true_type{});
      else
        run(std::false_type{});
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
  template <class W, class To> void drop(W w, To out, bool field) const {
    ranked([&](auto d) {
      constexpr int D = d;
      if (field)
        v.near(Drop<D, true, W, To>{w, out, n}, grid, n, -1);
      else
        v.near(Drop<D, false, W, To>{w, out, n}, grid, n, -1);
    });
  }
  template <class Z, class To> void pull(Z z1, Z z2, To out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(PullField<D, Z, To>{z1, z2, out}, grid, n, -1);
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
};

} // namespace mrlang_solvers

#endif
