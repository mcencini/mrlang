// Minimization of a smooth energy g with a gradient, beside the data's term
// q(x) = 1/2 <x, N x> - <x, b>, or c/2 |x - b|^2 less c/2 |b|^2.
//
// `nmapg` is Li and Lin's nonmonotone accelerated proximal gradient (NeurIPS
// 2015, supplement, algorithm 4) as written in evaluation/nmAPG3d.py of
// github.com/Shamachrist7/wcrr-noncartesian-3d-mri (MIT).  Different here: the
// data enter through N, applied once per iteration, since that of a combination
// of images is the combination of theirs.  `downhill` takes gradient steps of
// Barzilai and Borwein's lengths where the curvature of g is known.
//
// The energy and its gradient come from the host.  The passes between them make
// arrays and sums in one go; the sums decide here, so each one is read.

#ifndef MRLANG_SMOOTH_H
#define MRLANG_SMOOTH_H

#include <algorithm>
#include <limits>

#include "solvers.h"

namespace mrlang_solvers {

/// The energy of buffer x; with `into` >= 0 its gradient too, added to that buffer.
using Energy = int (*)(void *context, int32_t x, int32_t into, double *value);

struct Smooth {
  const Program *normal; // N, or null for the number c
  Energy energy;
  Monitor monitor; // or null
  void *context;
  int64_t n, iters;
  double c, tol;
  double step;       // the first one tried, or 0
  double low, high;  // `downhill`: bounds of the curvature of the sum
  int32_t b, result; // on return, the buffer of the image
  int32_t rooms;     // buffers 0 .. rooms - 1 are free; the start is in 0
};

/// y = a[0] x[0] + ..., and g = N y - b from the products of the same images, or
/// c (y - b).  Sums: <y, N y> or |y|^2, and <y, b>.  Without Mixes, y is x[0].
template <bool Mixes, bool Products> struct Uphill {
  static constexpr int In = 0, Out = 2;
  const cx *x[3], *Nx[3], *b;
  cx *y, *g;
  real a[3], c;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    cx v = x[0][i], N = v;
    if constexpr (Mixes)
      y[i] = v = a[0] * v + a[1] * x[1][i] + a[2] * x[2][i];
    if constexpr (Products) {
      N = Nx[0][i];
      if constexpr (Mixes)
        N = a[0] * N + a[1] * Nx[1][i] + a[2] * Nx[2][i];
    } else {
      N = v;
    }
    const cx w = b[i];
    s[0] += dot<S>(v, N);
    s[1] += dot<S>(v, w);
    g[i] = Products ? N - w : c * (N - w);
  }
};

/// <x, y> and <x, b>
struct Two {
  static constexpr int In = 0, Out = 2;
  const cx *x, *y, *b;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    s[0] += dot<S>(x[i], y[i]);
    s[1] += dot<S>(x[i], b[i]);
  }
};

/// |g|^2, |g - g'|^2 and <g - g', y - y'>
struct Bent {
  static constexpr int In = 0, Out = 3;
  const cx *g, *g_old, *y, *y_old;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx d = g[i] - g_old[i];
    s[0] += square<S>(g[i]);
    s[1] += square<S>(d);
    s[2] += dot<S>(d, y[i] - y_old[i]);
  }
};

/// |x - y|^2 and |x|^2
struct Stepped {
  static constexpr int In = 0, Out = 2;
  const cx *x, *y;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    s[0] += square<S>(x[i] - y[i]);
    s[1] += square<S>(x[i]);
  }
};

/// z = x + f g
struct Away {
  static constexpr int In = 0, Out = 0;
  const cx *x, *g;
  cx *z;
  real f;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { z[i] = x[i] + f * g[i]; }
};

template <class V> struct Minimizer {
  V &v;
  Smooth &f;
  void **buffers;
  std::vector<int32_t> free;
  bool failed = false;

  /// An image and its product, by the numbers of their buffers.
  struct Pair {
    int32_t x = -1, N = -1;
    bool operator==(const Pair &o) const { return x == o.x; }
  };

  Minimizer(V &v, Smooth &f, void **buffers) : v(v), f(f), buffers(buffers) {
    for (int32_t k = f.rooms; k-- > 1;)
      free.push_back(k);
  }

  cx *at(int32_t k) const { return k < 0 ? nullptr : static_cast<cx *>(buffers[k]); }
  int32_t take() {
    const int32_t k = free.back();
    free.pop_back();
    return k;
  }
  Pair pair() {
    const int32_t x = take();
    return {x, f.normal ? take() : -1};
  }
  void give(int32_t k) {
    if (k >= 0)
      free.push_back(k);
  }
  void give(const Pair &p) { give(p.x), give(p.N); }

  double term(const double *s) const {
    return f.normal ? 0.5 * s[0] - s[1] : f.c * (0.5 * s[0] - s[1]);
  }
  double energy(int32_t x, int32_t into) {
    double value = 0;
    if (f.energy(f.context, x, into, &value))
      failed = true;
    return value;
  }
  void product(const Pair &p) {
    if (f.normal && apply(v, *f.normal, p.x, p.N))
      failed = true;
  }
  double whole(const Pair &p) {
    double s[2];
    v.run(Two{at(p.x), at(f.normal ? p.N : p.x), at(f.b)}, f.n, {}, {S0, S1}, false);
    v.read(S0, 2, s);
    return failed ? 0 : term(s) + energy(p.x, -1);
  }

  /// The energy at a combination of images, which goes to y, and its gradient.
  template <bool Mixes>
  double slope(const std::array<Pair, 3> &p, const std::array<double, 3> &a, int32_t y, int32_t g) {
    auto run = [&](auto pass) {
      for (int k = 0; k < 3; ++k)
        pass.x[k] = at(p[k].x), pass.Nx[k] = at(p[k].N), pass.a[k] = real(a[k]);
      pass.b = at(f.b), pass.y = at(y), pass.g = at(g), pass.c = real(f.c);
      v.run(pass, f.n, {}, {S0, S1}, false);
    };
    if (f.normal)
      run(Uphill<Mixes, true>{});
    else
      run(Uphill<Mixes, false>{});
    double s[2];
    v.read(S0, 2, s);
    return term(s) + energy(y, g);
  }

  /// |g|^2, and with a point before Barzilai and Borwein's curvature.
  double square_of(int32_t g, int32_t y, int32_t g_old, int32_t y_old, double least, double &L) {
    double s[3];
    if (g_old < 0) {
      v.norm(at(g), S0, f.n);
      v.read(S0, 1, s);
      return s[0];
    }
    v.run(Bent{at(g), at(g_old), at(y), at(y_old)}, f.n, {}, {S0, S1, S2}, false);
    v.read(S0, 3, s);
    L = std::max(s[1] / std::max(std::fabs(s[2]), 1e-300), least);
    return s[0];
  }

  /// The first z = x - g / L low enough, L rising.
  double descend(int32_t x, int32_t g, double size, const Pair &z, double bound, double &L,
                 double &moved) {
    double value = 0;
    for (int k = 0; k < 150 && !failed; ++k) {
      v.run(Away{at(x), at(g), at(z.x), real(-1.0 / L)}, f.n, {}, {}, false);
      product(z);
      value = whole(z), moved = size / (L * L);
      if (value <= bound - 0.1 * moved)
        break;
      L /= 0.9;
    }
    return value;
  }
};

/// The start is in buffer 0.  Returns the iterations done, or -1 when a host
/// step failed.
template <class V> int64_t nmapg(V &v, Smooth &f, void **buffers) {
  Minimizer<V> m(v, f, buffers);
  using Pair = typename Minimizer<V>::Pair;
  Pair x{0, f.normal ? m.take() : -1};
  m.product(x);
  if (m.failed)
    return -1;
  double step = f.normal ? f.step : 1.0 / f.c;
  if (step == 0) { // no more than one over the largest eigenvalue would allow
    double s[2];
    v.norm(m.at(x.x), S0, f.n);
    v.norm(m.at(x.N), S1, f.n);
    v.read(S0, 2, s);
    step = std::sqrt(s[0] / std::max(s[1], 1e-300));
  }
  const double least = 1e-3 / step;
  double L = 1.0 / step, t = 1, t_old = 0, q = 1, c = m.whole(x), moved = 0;
  Pair old = x, z = x;
  int32_t y_old = -1, g_old = -1;
  f.result = x.x;
  for (int64_t i = 0; i < f.iters && !m.failed; ++i) {
    const double a = t_old / t, w = (t_old - 1) / t;
    const int32_t y = m.take(), g = m.take();
    double value = m.template slope<true>({x, z, old}, {1 - a + w, a, -w}, y, g);
    if (!(old == x) && !(old == z))
      m.give(old);
    if (!(z == x))
      m.give(z);
    old = x, z = m.pair();
    double size = m.square_of(g, y, g_old, y_old, least, L);
    const double low = m.descend(y, g, size, z, std::max(value, c), L, moved);
    double reached = low;
    if (low >= c - 0.1 * moved && !m.failed) { // not good enough: also from x itself
      const int32_t gx = m.take();
      m.template slope<false>({old, old, old}, {1, 0, 0}, old.x, gx);
      size = m.square_of(gx, old.x, g_old, y_old, least, L);
      m.give(y_old), m.give(g_old);
      y_old = g_old = -1;
      const Pair other = m.pair();
      value = m.descend(old.x, gx, size, other, c + 1e-4 * std::fabs(c), L, moved);
      m.give(gx);
      if (value <= low) {
        x = other, reached = value;
      } else {
        x = z;
        m.give(other);
      }
    } else {
      x = z;
    }
    m.give(y_old), m.give(g_old);
    y_old = y, g_old = g;
    t_old = t, t = (std::sqrt(4 * t * t + 1) + 1) / 2;
    const double q_old = q;
    q = 0.8 * q + 1;
    c = (0.8 * q_old * c + reached) / q;
    f.result = x.x;
    if (m.failed || (f.monitor && f.monitor(f.context, i, x.x)))
      return -1;
    if (i > 0 && f.tol > 0) {
      double s[2];
      v.run(Stepped{m.at(x.x), m.at(old.x)}, f.n, {}, {S0, S1}, false);
      v.read(S0, 2, s);
      if (s[0] < f.tol * f.tol * s[1])
        return smooth.add(i + 1, true);
    }
  }
  return m.failed ? -1 : smooth.add(f.iters, !(f.tol > 0));
}

/// g = g + c (z - b);  |g|^2, |z|^2 and <r, g>
template <bool Before> struct Steepest {
  static constexpr int In = 0, Out = 3;
  cx *g;
  const cx *z, *b, *r;
  real c;
  template <class S> MRLANG_HD void operator()(int64_t i, S *s) const {
    const cx p = z[i];
    g[i] = g[i] + c * (p - b[i]);
    s[0] += square<S>(g[i]);
    s[1] += square<S>(p);
    if constexpr (Before)
      s[2] += dot<S>(r[i], g[i]);
  }
};

/// g(z) + c/2 |z - b|^2 for a g whose curvature is known: that of the sum lies
/// in low .. high.  A gradient an iteration and no energy.  The start is in
/// buffer 0; three buffers.  The gradient over `low` is no less than the distance
/// to the minimizer: that ends it, or that the last five steps were all short.
template <class V> int64_t downhill(V &v, Smooth &f, void **buffers) {
  Minimizer<V> m(v, f, buffers);
  const int32_t z = f.result = 0;
  int32_t r = -1, g = 1;
  double step = 1.0 / f.c, size = std::numeric_limits<double>::infinity();
  int close = 0;
  for (int64_t i = 0; i < f.iters; ++i) {
    v.combine(false, 0, m.at(g), m.at(g), f.n);
    m.energy(z, g);
    if (m.failed)
      return -1;
    double s[3] = {};
    if (r < 0)
      v.run(Steepest<false>{m.at(g), m.at(z), m.at(f.b), nullptr, real(f.c)}, f.n, {}, {S0, S1, S2},
            false);
    else
      v.run(Steepest<true>{m.at(g), m.at(z), m.at(f.b), m.at(r), real(f.c)}, f.n, {}, {S0, S1, S2},
            false);
    v.read(S0, 3, s);
    const double last = size;
    size = std::sqrt(s[0]);
    const double enough = f.tol * std::sqrt(s[1]);
    if (size <= f.low * enough || close == 5)
      return smooth.add(i, true);
    if (r >= 0 && size > 2 * last && step > 1 / f.high) { // too far: part of the way back
      const double shorter = std::max(step / 4, 1 / f.high);
      v.combine(true, step - shorter, m.at(r), m.at(z), f.n);
      size = last, step = shorter;
      continue;
    }
    if (r >= 0) {
      const double along = last * last - s[2]; // of r and r - g
      const double change = size * size + 2 * along - last * last;
      step *= along > 0 && change > 0 ? along / change : 0.0;
      step = std::min(std::max(step, 1 / f.high), 1 / f.low);
    }
    const int32_t next = r < 0 ? 2 : r;
    r = g, g = next;
    v.combine(true, -step, m.at(r), m.at(z), f.n);
    close = step * size <= enough ? close + 1 : 0;
  }
  return smooth.add(f.iters, !(f.tol > 0));
}

} // namespace mrlang_solvers

#endif
