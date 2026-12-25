// A signal model fitted voxel by voxel: min |a s(p) - y|^2 + lam |y|^2 |p - p0|^2 by
// p, real, and the amplitude a, complex, which is solved for in closed form
// (variable projection, with Kaufman's approximation of the derivative).
//
// The steps are Levenberg's and Marquardt's, as those of `_fit` in
// src/mrlang/_model.py: every voxel has a damping of its own, and one that has no
// better misfit after a step stays where it was.  The model is the host's, by one call
// for all voxels: it gives the signal and its derivatives, or only their inner
// products.  Everything between two calls is one pass over the voxels: the best
// amplitude, the misfit, its gradient and Gauss-Newton matrix, whether the step is
// taken, and the next one, from a small linear system.
//
// At the solution the same normal equations give the derivatives, `Pull` and `Push`,
// again in one pass.
//
// A pass is written for one voxel, `At`, whose numbers may be vectors: as many voxels
// as a register has lanes (common/lanes.h).

#ifndef MRLANG_VARPRO_H
#define MRLANG_VARPRO_H

#include <cfloat>
#include <cstdint>
#include <type_traits>

#include "common/complex.h"
#include "common/lanes.h"

namespace mrlang_varpro {

using mrlang::all;
using mrlang::Complex;
using mrlang::conj;
using mrlang::cx;
using mrlang::root;
using mrlang::select;

constexpr int UNKNOWNS = 16;

/// One voxel, for a thread of a card.
struct One {
  using T = float;
  int64_t i;
  MRLANG_HD float get(const float *p) const { return p[i]; }
  MRLANG_HD cx get(const cx *p) const { return p[i]; }
  MRLANG_HD void put(float *p, float v) const { p[i] = v; }
  MRLANG_HD void put(cx *p, cx v) const { p[i] = v; }
};

/// What a model says of the voxels at one point: the images s and their derivatives,
/// or the inner products of those.
struct Signal {
  // s[r row + v], and J[r row + j column + v] by unknown j
  const cx *s, *J;
  int64_t s_row, J_row, J_column;
  // Or conj(v_i) v_j summed over the rows, i <= j, for the columns v = (the signal and
  // its derivatives in some order, last a s - y with the last amplitude a), packed:
  // [j (j + 1) / 2 + i].  `at`: which column the derivative by an unknown is, then the
  // signal and the misfit;  `slopes`: what the former are to be multiplied by, a real
  // number each;  `turn`: the phase the signals lack, or null.
  const cx *packed;
  const float *slopes;
  const cx *turn;
  int32_t at[UNKNOWNS + 2];
};

struct Fit {
  int64_t voxels, rows, iters;
  const cx *y; // y[r y_row + v]
  int64_t y_row;
  const float *p0; // [j apart + v]
  float *p;
  int64_t apart;
  // To work in: `voxels` numbers, of the first two times the unknowns, of H that
  // times their number and one half.
  float *trial, *g, *H, *cost, *mu, *size;
  cx *a; // the amplitude, in units of `size` till the end
  Signal now;
  /// Fills in `now` for the unknowns in `trial`, or as if there were none: the
  /// products of the signal and the misfit alone.  1: an error.
  int (*evaluate)(void *context, int32_t derivatives);
  void *context;
  int32_t unknowns;
  int32_t sums; // the model gives products
  float lam;
};

/// Where entry (i, j) of a symmetric matrix is, i <= j.
MRLANG_HD int packed(int i, int j) { return j * (j + 1) / 2 + i; }

/// b <- A^-1 b.  A pivot that rounding made too small is not one: the step stays
/// finite, and if it is a bad one it is refused.
template <int N, class T> MRLANG_HD void solve(const T *A, T *b, int n) {
  T L[N * (N + 1) / 2], D[N];
  for (int j = 0; j < n; ++j) {
    const T whole = A[packed(j, j)];
    T d = whole;
    for (int m = 0; m < j; ++m)
      d = d - L[packed(m, j)] * L[packed(m, j)] * D[m];
    const T least = 1e-7f * whole + 1e-30f;
    D[j] = d = select(d > least, d, least);
    for (int i = j + 1; i < n; ++i) {
      T e = A[packed(j, i)];
      for (int m = 0; m < j; ++m)
        e = e - L[packed(m, i)] * L[packed(m, j)] * D[m];
      L[packed(j, i)] = e / d;
    }
  }
  for (int i = 0; i < n; ++i)
    for (int m = 0; m < i; ++m)
      b[i] = b[i] - L[packed(m, i)] * b[m];
  for (int i = n - 1; i >= 0; --i) {
    b[i] = b[i] / D[i];
    for (int m = i + 1; m < n; ++m)
      b[i] = b[i] - L[packed(i, m)] * b[m];
  }
}

template <class T> MRLANG_HD T larger(T a, T b) { return select(a > b, a, b); }
template <class T> MRLANG_HD T smaller(T a, T b) { return select(a < b, a, b); }
template <class T> MRLANG_HD T real_dot(Complex<T> a, Complex<T> b) {
  return a.x * b.x + a.y * b.y;
}

/// The amplitude, relative to `size`, the misfit, relative to its square, and with
/// the amplitude eliminated the gradient, with its sign turned, and the matrix.
template <int N, class T> struct Measured {
  Complex<T> a;
  T cost, g[N], H[N * (N + 1) / 2];

  /// Out of the products with r = last s - y, small near the solution, and not with y,
  /// whose difference from a s would be round-off.
  template <class At>
  MRLANG_HD void summed(const At &at, const Fit &f, int n, T size, Complex<T> last) {
    const Signal &m = f.now;
    const auto entry = [&](int i, int j) {
      const int u = m.at[i], v = m.at[j];
      const Complex<T> e = at.get(m.packed + (u < v ? packed(u, v) : packed(v, u)) * f.voxels);
      return u <= v ? e : conj(e);
    };
    T by[N];
    Complex<T> to_signal[N], to_misfit[N];
    for (int i = 0; i < n; ++i)
      by[i] = at.get(m.slopes + i * f.voxels);
    const T energy = larger(entry(n, n).x, all<T>(FLT_MIN));
    const Complex<T> misfit = entry(n + 1, n + 1);
    Complex<T> step = entry(n, n + 1);
    const Complex<T> back = m.turn ? conj(at.get(m.turn)) : Complex<T>{all<T>(1), T{}};
    step = (-1 / (size * energy)) * (back * step);
    a = last + step;
    cost = larger(misfit.x / (size * size) - real_dot(step, step) * energy, T{});
    const T whole = real_dot(a, a);
    for (int i = 0; i < n; ++i) {
      to_signal[i] = by[i] * entry(i, n);
      to_misfit[i] = by[i] * (back * entry(i, n + 1));
      const Complex<T> e = (1 / size) * to_misfit[i] + step * to_signal[i];
      g[i] = -real_dot(a, e);
      for (int j = 0; j <= i; ++j)
        H[packed(j, i)] =
            whole * (by[i] * by[j] * entry(j, i).x - real_dot(to_signal[i], to_signal[j]) / energy);
    }
  }

  template <class At> MRLANG_HD void direct(const At &at, const Fit &f, int n, T size) {
    const Signal &m = f.now;
    T energy{};
    Complex<T> with{}, along[N] = {};
    for (int64_t r = 0; r < f.rows; ++r) {
      const Complex<T> s = at.get(m.s + r * m.s_row), y = at.get(f.y + r * f.y_row);
      energy = energy + real_dot(s, s);
      with = with + conj(s) * y;
      for (int i = 0; i < n; ++i)
        along[i] = along[i] + conj(s) * at.get(m.J + r * m.J_row + i * m.J_column);
    }
    energy = larger(energy, all<T>(FLT_MIN));
    a = (1 / (size * energy)) * with;
    for (int i = 0; i < n; ++i)
      along[i] = (1 / energy) * along[i];
    cost = T{};
    for (int i = 0; i < n; ++i)
      g[i] = T{};
    for (int i = 0; i < n * (n + 1) / 2; ++i)
      H[i] = T{};
    for (int64_t r = 0; r < f.rows; ++r) {
      const Complex<T> s = at.get(m.s + r * m.s_row), y = at.get(f.y + r * f.y_row);
      const Complex<T> left = (1 / size) * y - a * s;
      cost = cost + real_dot(left, left);
      Complex<T> G[N];
      for (int i = 0; i < n; ++i) {
        G[i] = a * (at.get(m.J + r * m.J_row + i * m.J_column) - s * along[i]);
        g[i] = g[i] + real_dot(G[i], left);
        for (int j = 0; j <= i; ++j)
          H[packed(j, i)] = H[packed(j, i)] + real_dot(G[i], G[j]);
      }
    }
  }
};

/// The passes for K unknowns, or for f.unknowns if K = 0.
template <int K> constexpr int MOST = K ? K : UNKNOWNS;

/// `size`, and where the fit starts.
struct Begin {
  Fit f;
  template <class At> MRLANG_HD void operator()(const At &at) const {
    using T = typename At::T;
    T sum{};
    for (int64_t r = 0; r < f.rows; ++r) {
      const Complex<T> y = at.get(f.y + r * f.y_row);
      sum = sum + real_dot(y, y);
    }
    at.put(f.size, larger(root(sum), all<T>(FLT_MIN)));
    at.put(f.a, Complex<T>{});
    for (int i = 0; i < f.unknowns; ++i)
      at.put(f.trial + i * f.voxels, at.get(f.p0 + i * f.apart));
  }
};

/// Measured against y itself a small misfit is all round-off: the first amplitude has
/// to be known before it can be.
struct Amplitude {
  Fit f;
  template <class At> MRLANG_HD void operator()(const At &at) const {
    using T = typename At::T;
    Measured<1, T> m;
    m.summed(at, f, 0, at.get(f.size), Complex<T>{});
    at.put(f.a, m.a);
  }
};

/// Takes the step to `trial`, if the misfit there is no larger, and makes the next.
template <int K> struct Judge {
  Fit f;
  bool first, last;
  template <class At> MRLANG_HD void operator()(const At &at) const {
    using T = typename At::T;
    constexpr int N = MOST<K>;
    const int n = K ? K : f.unknowns, pairs = n * (n + 1) / 2;
    const T size = at.get(f.size);
    Complex<T> a = at.get(f.a);
    Measured<N, T> m;
    if (f.sums)
      m.summed(at, f, n, size, a);
    else
      m.direct(at, f, n, size);
    T p[N], from[N], mu = all<T>(1e-3f);
    for (int i = 0; i < n; ++i)
      p[i] = at.get(f.trial + i * f.voxels), from[i] = at.get(f.p0 + i * f.apart);
    if (first) {
      a = m.a;
    } else {
      T old[N], cost = at.get(f.cost), now = m.cost, before = cost;
      for (int i = 0; i < n; ++i) {
        old[i] = at.get(f.p + i * f.apart);
        now = now + f.lam * (p[i] - from[i]) * (p[i] - from[i]);
        before = before + f.lam * (old[i] - from[i]) * (old[i] - from[i]);
      }
      const auto better = now <= before;
      for (int i = 0; i < n; ++i)
        p[i] = select(better, p[i], old[i]);
      a = {select(better, m.a.x, a.x), select(better, m.a.y, a.y)};
      if (!last) {
        m.cost = select(better, m.cost, cost);
        for (int i = 0; i < n; ++i)
          m.g[i] = select(better, m.g[i], at.get(f.g + i * f.voxels));
        for (int i = 0; i < pairs; ++i)
          m.H[i] = select(better, m.H[i], at.get(f.H + i * f.voxels));
        mu = at.get(f.mu);
        mu = select(better, mu * 0.2f, mu * 5.f);
        mu = smaller(larger(mu, all<T>(1e-7f)), all<T>(1e4f));
      }
    }
    for (int i = 0; i < n; ++i)
      at.put(f.p + i * f.apart, p[i]);
    if (last) {
      at.put(f.a, size * a);
      return;
    }
    at.put(f.a, a);
    at.put(f.cost, m.cost);
    at.put(f.mu, mu);
    for (int i = 0; i < n; ++i)
      at.put(f.g + i * f.voxels, m.g[i]);
    for (int i = 0; i < pairs; ++i)
      at.put(f.H + i * f.voxels, m.H[i]);
    for (int i = 0; i < n; ++i) {
      T &on = m.H[packed(i, i)];
      on = on + on * mu + f.lam + 1e-12f;
      m.g[i] = m.g[i] - f.lam * (p[i] - from[i]);
    }
    solve<N>(m.H, m.g, n);
    for (int i = 0; i < n; ++i)
      at.put(f.trial + i * f.voxels, p[i] + m.g[i]);
  }
};

/// The derivatives of a fit at its solution, p and a, where `now` has s and J.
struct Implicit {
  int64_t voxels, rows;
  const cx *y;
  int64_t y_row, apart; // from one unknown to the next in every array of them
  const float *p0, *p;
  const cx *a;
  Signal now;
  // Backward, from gp and ga to gy, by rows as y, and g0;  forward, from dy, by rows
  // as y, and d0, each or null, to dp and da.
  const float *gp;
  const cx *ga;
  cx *gy;
  float *g0;
  const cx *dy;
  const float *d0;
  float *dp;
  cx *da;
  int32_t unknowns;
  float lam;
};

/// The columns G of the derivative of a s(p) by p, Re a and Im a, and G^H G with the
/// weight that pulls to p0.
template <int N, class T> struct Columns {
  Complex<T> G[N + 2];
  template <class At>
  MRLANG_HD Complex<T> row(const At &at, const Signal &m, int64_t r, int n, Complex<T> a) {
    const Complex<T> s = at.get(m.s + r * m.s_row);
    for (int i = 0; i < n; ++i)
      G[i] = a * at.get(m.J + r * m.J_row + i * m.J_column);
    G[n] = s;
    G[n + 1] = {-s.y, s.x};
    return s;
  }
};

template <int N, class T> MRLANG_HD void equations(T *H, T *w, T weight, int n) {
  T scale[N + 2];
  for (int i = 0; i < n; ++i)
    H[packed(i, i)] = H[packed(i, i)] + weight;
  for (int i = 0; i < n + 2; ++i) { // one where a voxel has no signal
    const T on = H[packed(i, i)];
    scale[i] = select(on > 0, 1 / root(larger(on, all<T>(FLT_MIN))), all<T>(1));
  }
  for (int i = 0; i < n + 2; ++i) {
    for (int j = 0; j <= i; ++j)
      H[packed(j, i)] = scale[i] * scale[j] * H[packed(j, i)];
    H[packed(i, i)] = H[packed(i, i)] + 1e-7f;
    w[i] = scale[i] * w[i];
  }
  solve<N + 2>(H, w, n + 2);
  for (int i = 0; i < n + 2; ++i)
    w[i] = scale[i] * w[i];
}

template <int K, bool BACK> struct Along {
  Implicit f;
  template <class At> MRLANG_HD void operator()(const At &at) const {
    using T = typename At::T;
    constexpr int N = MOST<K>;
    const int n = K ? K : f.unknowns;
    const Complex<T> a = at.get(f.a);
    Columns<N, T> c;
    T H[(N + 2) * (N + 3) / 2] = {}, w[N + 2] = {}, away[N], energy{}, grown{};
    for (int64_t r = 0; r < f.rows; ++r) {
      const Complex<T> y = at.get(f.y + r * f.y_row);
      energy = energy + real_dot(y, y);
      c.row(at, f.now, r, n, a);
      for (int i = 0; i < n + 2; ++i)
        for (int j = 0; j <= i; ++j)
          H[packed(j, i)] = H[packed(j, i)] + real_dot(c.G[i], c.G[j]);
      if (!BACK && f.dy) {
        const Complex<T> d = at.get(f.dy + r * f.y_row);
        grown = grown + real_dot(y, d);
        for (int i = 0; i < n + 2; ++i)
          w[i] = w[i] + real_dot(c.G[i], d);
      }
    }
    const T weight = f.lam * energy;
    for (int i = 0; i < n; ++i) {
      away[i] = at.get(f.p + i * f.apart) - at.get(f.p0 + i * f.apart);
      if (BACK)
        w[i] = at.get(f.gp + i * f.apart);
      else
        w[i] = w[i] - 2 * f.lam * grown * away[i];
      if (!BACK && f.d0)
        w[i] = w[i] + weight * at.get(f.d0 + i * f.apart);
    }
    if (BACK) {
      const Complex<T> g = at.get(f.ga);
      w[n] = g.x, w[n + 1] = g.y;
    }
    equations<N>(H, w, weight, n);
    if (!BACK) {
      for (int i = 0; i < n; ++i)
        at.put(f.dp + i * f.apart, w[i]);
      at.put(f.da, Complex<T>{w[n], w[n + 1]});
      return;
    }
    T pull{};
    for (int i = 0; i < n; ++i) {
      pull = pull + w[i] * away[i];
      at.put(f.g0 + i * f.apart, weight * w[i]);
    }
    pull = 2 * f.lam * pull;
    for (int64_t r = 0; r < f.rows; ++r) {
      c.row(at, f.now, r, n, a);
      Complex<T> sum = (-pull) * at.get(f.y + r * f.y_row);
      for (int i = 0; i < n + 2; ++i)
        sum = sum + w[i] * c.G[i];
      at.put(f.gy + r * f.y_row, sum);
    }
  }
};

/// act(the number of unknowns, for the compiler, or 0)
template <class F> void with_unknowns(int n, F act) {
  switch (n) {
  case 1:
    return act(std::integral_constant<int, 1>{});
  case 2:
    return act(std::integral_constant<int, 2>{});
  case 3:
    return act(std::integral_constant<int, 3>{});
  default:
    return act(std::integral_constant<int, 0>{});
  }
}

/// V::voxels(pass, n) runs a pass over n voxels.  1: the model failed.
template <class V> int fit(V &v, Fit &f) {
  if (f.unknowns > UNKNOWNS)
    return 1;
  v.voxels(Begin{f}, f.voxels);
  if (f.sums) {
    if (f.evaluate(f.context, false))
      return 1;
    v.voxels(Amplitude{f}, f.voxels);
  }
  for (int64_t i = 0; i <= f.iters; ++i) {
    if (f.evaluate(f.context, true))
      return 1;
    with_unknowns(f.unknowns,
                  [&](auto k) { v.voxels(Judge<k>{f, i == 0, i == f.iters}, f.voxels); });
  }
  return 0;
}

template <class V> int along(V &v, const Implicit &f, bool back) {
  if (f.unknowns > UNKNOWNS)
    return 1;
  with_unknowns(f.unknowns, [&](auto k) {
    if (back)
      v.voxels(Along<k, true>{f}, f.voxels);
    else
      v.voxels(Along<k, false>{f}, f.voxels);
  });
  return 0;
}

} // namespace mrlang_varpro

#endif
