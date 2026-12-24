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

#include "passes.h"

namespace mrlang_solvers {

constexpr int MAX_DIFFERENCES = 4;

/// The axes of the differences, the one with the largest stride first, in an
/// array without gaps.
struct Grid {
  int64_t rank;
  int64_t size[MAX_DIFFERENCES], stride[MAX_DIFFERENCES];
  double times[MAX_DIFFERENCES]; // of G^H G: how many of the transforms have it
};

/// Where the neighbours of an entry are, along each axis.
template <int D> struct Near {
  int64_t ahead[D], behind[D];

  MRLANG_HD void set(int k, int64_t at, int64_t size, int64_t stride) {
    ahead[k] = at + 1 < size ? stride : -at * stride;
    behind[k] = at ? -stride : (size - 1) * stride;
  }
};

/// G^H G x, each axis as many times as Grid::times says
template <int D> struct Laplacian {
  const cx *x;
  real times[D];
  MRLANG_HD cx operator()(int64_t i, const Near<D> &near) const {
    const cx a = real(2) * x[i];
    cx sum = times[0] * (a - (x[i + near.ahead[0]] + x[i + near.behind[0]]));
    for (int k = 1; k < D; ++k)
      sum = sum + times[k] * (a - (x[i + near.ahead[k]] + x[i + near.behind[k]]));
    return sum;
  }
};

/// q += rho G^H G p + lam p + rho t;  <p, q>
template <int D, bool Rest> struct NearCurvature {
  static constexpr int Rank = D, Out = 1;
  Laplacian<D> laplacian;
  cx *q;
  const cx *t;
  real rho, lam;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *s) const {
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
  Laplacian<D> laplacian;
  cx *r;
  const cx *q, *t;
  real rho, lam;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *s) const {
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
  Laplacian<D> laplacian;
  cx *y;
  real f;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    y[i] = y[i] + f * laplacian(i, near);
  }
};

/// z = (1 - c) w, the shrinkage of a split's w = z + u.  The direction k of w
/// starts at k n, and its c at k each.
struct Shorter {
  using Factor = real;
  const cx *w;
  const real *c;
  int64_t n, each;
  MRLANG_HD cx operator()(int64_t i, int k) const { return (1 - c[i + k * each]) * w[i + k * n]; }
};

/// z = m w + e p, the derivative of a shrinkage at p, applied to w: see
/// `tangent` of the backends.
struct Leaning {
  using Factor = cx; // m and e
  const cx *w;
  const cx *c;
  int64_t n, each;
  const cx *p;
  MRLANG_HD cx operator()(int64_t i, int k) const {
    const cx f = c[i + k * each];
    return f.x * w[i + k * n] + f.y * p[i + k * n];
  }
};

/// out = b + f G^H (z - u), that is of 2 z - w
template <int D, class Z> struct Diverge {
  static constexpr int Rank = D, Out = 0;
  Z z;
  const cx *b;
  cx *out;
  real f;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    cx sum = {0, 0};
    for (int k = 0; k < D; ++k) {
      const int64_t j = i + near.behind[k];
      const cx here = real(2) * z(i, k) - z.w[i + k * z.n];
      sum = sum + (real(2) * z(j, k) - z.w[j + k * z.n] - here);
    }
    out[i] = b[i] + f * sum;
  }
};

/// w += a (G x - z): the dual added to the relaxed G x.
template <int D, class Z> struct Advance {
  static constexpr int Rank = D, Out = 0;
  const cx *x;
  Z z;
  cx *w;
  real a;
  template <class S> MRLANG_HD void operator()(int64_t i, const Near<D> &near, S *) const {
    const cx here = x[i];
    for (int k = 0; k < D; ++k) {
      const int64_t j = i + k * z.n;
      w[j] = w[j] + a * ((x[i + near.ahead[k]] - here) - z(i, k));
    }
  }
};

/// out = of_g g + of_z z + of_w w for a split's w = z + u, where z, its proximal
/// step, is (1 - c) w.  g may be null; out may be w or g.
struct Blend {
  const cx *w, *g;
  cx *out;
  real of_g, of_z, of_w;
  MRLANG_HD void put(int64_t i, cx z) const {
    const cx a = of_z * z + of_w * w[i];
    out[i] = g ? of_g * g[i] + a : a;
  }
};

/// The proximal steps that take each entry alone: a factor, or the parts kept
/// at zero or above.
template <bool Clamped> struct Blended {
  static constexpr int In = 0, Out = 0;
  Blend b;
  real f;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const {
    const cx a = b.w[i];
    b.put(i, Clamped ? cx{a.x < 0 ? real(0) : a.x, a.y < 0 ? real(0) : a.y} : f * a);
  }
};

/// What a shrinkage does with an entry and its c (`shrunk` of a backend).
struct Shrunk {
  Blend b;
  MRLANG_HD void operator()(int64_t i, real c) const { b.put(i, (1 - c) * b.w[i]); }
};

/// Likewise with the m and e of the derivative of one at p (`leaning`).
struct Leaned {
  Blend b;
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

/// The passes above on a backend with `near(pass, grid, n, out slot)`, called with the number of axes known to the compiler.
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
  template <int D> Laplacian<D> laplacian(void *x) const {
    Laplacian<D> out;
    out.x = static_cast<cx *>(x);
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
        v.near(NearResidual<D, false>{l, c(r), c(q), nullptr, real(rho), real(lam)}, grid, n,
               SIZE);
    });
  }
  void add(void *x, void *y, double f) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(NearAdd<D>{laplacian<D>(x), c(y), real(f)}, grid, n, -1);
    });
  }
  template <class Z> void diverge(Z z, void *b, double f, void *out) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(Diverge<D, Z>{z, c(b), c(out), real(f)}, grid, n, -1);
    });
  }
  template <class Z> void advance(void *x, Z z, void *w, double a) const {
    ranked([&](auto d) {
      constexpr int D = d;
      v.near(Advance<D, Z>{c(x), z, c(w), real(a)}, grid, n, -1);
    });
  }
};

} // namespace mrlang_solvers

#endif
