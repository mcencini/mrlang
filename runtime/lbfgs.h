// L-BFGS: BART's `lbfgs` (src/iter/italgos.c) for one or several unknowns, with the
// two loops over the history done on numbers (common/lbfgs.h) and the trials of
// common/search.h.
//
// The value and the gradient are the host's, by a call a trial, or those of
// 1/2 <x, N x> - <x, b> + lam/2 |x|^2 + g(x) for a program N.  Along a direction d all
// but g is a parabola then, known from N d alone: a trial costs one value of g, and an
// iteration one product.
//
// Memory: x, the direction, the gradient and the history.  The gradient of the last
// point waits in the place of the y that will be made of it, and the last point is
// x less the step, so that BART's `xprev`, `gprev`, `r` and `q` do not exist.

#ifndef MRLANG_LBFGS_H
#define MRLANG_LBFGS_H

#include <algorithm>
#include <limits>
#include <vector>

#include "adam.h"
#include "common/lbfgs.h"
#include "common/search.h"

namespace mrlang_solvers {

using mrlang::Backtrack;
using mrlang::Wolfe;

/// One of the unknowns, as real numbers.  Mirrors _native.Curved in Python.
struct Curved {
  void *x, *d;
  void *pairs;   // s and y of every pair remembered, n numbers each
  const void *g; // at the last trial
  int64_t n;
  int32_t wide;   // in double precision
  int32_t halves; // the pairs are in half precision
};

struct Lbfgs {
  Curved *of;
  int64_t count, iters, memory;
  double step;       // the length to try first, times the steepest descent direction
  double ftol, gtol; // done: the value fell by less than ftol of itself, |g| by gtol
  /// The value at x and its gradients.  Not 0: an error.
  int (*slope)(void *context, double *value);
  /// The value at x_i.  1: enough;  -1: an error.  Or null.
  int (*monitor)(void *context, int64_t i, double value);
  Energy energy; // g, or null
  void *context;
  // Or null; x is then its buffer 0, 1 is for a product, 2 is the direction, and b
  // becomes the gradient of the parabola.
  const Program *normal;
  void *b;
  double lam, base; // base is added to the value
  int64_t taken;    // on return
  double value;
};

/// The products of the pairs with one another and with the gradient, and the two loops.
class History {
  const int most;
  int held = 0, last = -1;          // the slot of the newest
  std::vector<double> sy, yy, s, y; // <s_i, y_j> and <y_i, y_j>;  with the gradient
  double &at(std::vector<double> &m, int i, int j) { return m[i * most + j]; }

public:
  std::vector<double> a, b; // the direction is c g + sum a_i s_i + b_i y_i
  double c = -1;

  explicit History(int count)
      : most(count), sy(count * count), yy(count * count), s(count), y(count), a(count), b(count) {}
  /// Where the next pair goes, and with it the gradient of the last point.
  int next() const { return (last + 1) % most; }
  int count() const { return held; }
  /// The slot of the k-th newest.
  int slot(int k) const { return (last - k + most) % most; }
  /// Only the `count` newest are there still.
  void lose(int count) { held = count; }

  /// The pair in slot `next()` is there: `with` has the products of all slots in use
  /// with the new gradient.  The products of the new y with the older pairs are the
  /// change of theirs with the gradient.
  void remember(double own, double size, const std::vector<double> &with) {
    const int i = next();
    held = std::min(held + 1, most), last = i;
    for (int k = 1; k < held; ++k) {
      const int j = slot(k);
      at(sy, j, i) = with[2 * j] - s[j];
      at(yy, i, j) = at(yy, j, i) = with[2 * j + 1] - y[j];
    }
    at(sy, i, i) = own, at(yy, i, i) = size;
    meet(with);
  }
  void meet(const std::vector<double> &with) {
    for (int k = 0; k < held; ++k)
      s[slot(k)] = with[2 * slot(k)], y[slot(k)] = with[2 * slot(k) + 1];
  }

  void loops() {
    c = -1;
    if (!held)
      return;
    // q = g - sum alpha_j y_j, from the newest to the oldest
    std::vector<double> alpha(most);
    for (int k = 0; k < held; ++k) {
      const int i = slot(k);
      double q = s[i];
      for (int l = 0; l < k; ++l)
        q -= alpha[slot(l)] * at(sy, i, slot(l));
      alpha[i] = q / at(sy, i, i);
    }
    const double gamma = at(sy, last, last) / at(yy, last, last);
    // r = gamma q + sum (alpha_j - beta_j) s_j, from the oldest to the newest
    for (int k = held - 1; k >= 0; --k) {
      const int i = slot(k);
      double r = y[i];
      for (int l = 0; l < held; ++l)
        r -= alpha[slot(l)] * at(yy, i, slot(l));
      r *= gamma;
      for (int l = held - 1; l > k; --l)
        r -= a[slot(l)] * at(sy, slot(l), i); // a is minus alpha - beta
      a[i] = r / at(sy, i, i) - alpha[i];
      b[i] = gamma * alpha[i];
    }
    c = -gamma;
  }
};

template <class V> class Quasi {
  V &v;
  Lbfgs &f;
  History numbers;
  struct Units {
    std::vector<double> s, y; // the most a number of each may be
  } units;

  template <class T, class H> static H kept(const Curved &u, int slot, double most) {
    if constexpr (std::is_same<H, Rough>::value)
      return Rough::of(static_cast<uint16_t *>(u.pairs) + slot * u.n, most);
    else
      return H{static_cast<T *>(u.pairs) + slot * u.n};
  }
  template <class T, class H> H s_of(const Curved &u, int i) const {
    return kept<T, H>(u, 2 * i, units.s[i]);
  }
  template <class T, class H> H y_of(const Curved &u, int i) const {
    return kept<T, H>(u, 2 * i + 1, units.y[i]);
  }

  /// call(u, a number of its precision, one of what its history is in)
  template <class F> void each(F call) {
    for (int64_t k = 0; k < f.count; ++k) {
      const Curved &u = f.of[k];
      if (u.wide)
        call(u, double(0), Kept<double>{});
      else if (u.halves)
        call(u, float(0), Rough{});
      else
        call(u, float(0), Kept<float>{});
    }
  }
  /// call(from, K) for groups of pairs that fit one pass
  template <class F> static void groups(int count, F call) {
    int k = 0;
    for (; k + 4 <= count; k += 4)
      call(k, std::integral_constant<int, 4>());
    if (k + 2 <= count)
      call(k, std::integral_constant<int, 2>()), k += 2;
    if (k < count)
      call(k, std::integral_constant<int, 1>());
  }
  template <class P> void sums(P pass, int64_t n, std::array<int, P::Out> out) {
    v.run(pass, n, {}, out, true); // each unknown adds, the slots were cleared
  }

  /// Where the point to search from is, or null.
  template <class T, class H> T *start(const Curved &u) const {
    const int i = numbers.next();
    if constexpr (std::is_same<H, Rough>::value) {
      // The y of this pair has the gradient; one after it has the room of two halves.
      const bool room = !numbers.count() && f.memory > 1;
      const int64_t other = (i + 1) % f.memory;
      return room ? reinterpret_cast<T *>(static_cast<uint16_t *>(u.pairs) + 2 * other * u.n)
                  : nullptr;
    }
    return static_cast<T *>(u.pairs) + 2 * i * u.n;
  }

public:
  Quasi(V &backend, Lbfgs &given) : v(backend), f(given), numbers(int(given.memory)) {
    units.s.resize(f.memory), units.y.resize(f.memory);
  }

  /// The point to search from.
  void set_out() {
    each([&](const Curved &u, auto one, auto h) {
      using T = decltype(one);
      if (T *from = start<T, decltype(h)>(u))
        v.run(Put<T, Kept<T>>{static_cast<const T *>(u.x), {from}}, u.n, {}, {}, false);
    });
  }
  /// x is at `was` along the direction, and goes to `to`.
  void move(double was, double to) {
    each([&](const Curved &u, auto one, auto h) {
      using T = decltype(one);
      if (const T *from = start<T, decltype(h)>(u))
        return v.run(Reach<T>{static_cast<T *>(u.x), from, static_cast<const T *>(u.d), T(to)}, u.n,
                     {}, {}, false);
      const double by = to - was;
      v.run(Along<T>{static_cast<T *>(u.x), static_cast<const T *>(u.d), T(by)}, u.n, {}, {},
            false);
    });
  }

  /// |x|
  double far() {
    v.clear(S0, 2);
    each([&](const Curved &u, auto one, auto) {
      using T = decltype(one);
      const T *x = static_cast<const T *>(u.x);
      sums(Slopes<T>{x, x}, u.n, {S0, S1});
    });
    double out[2];
    v.read(S0, 2, out);
    return std::sqrt(out[0]);
  }

  /// <g, d> and |g|^2
  void slopes(double *out) {
    v.clear(S0, 2);
    each([&](const Curved &u, auto one, auto) {
      using T = decltype(one);
      sums(Slopes<T>{static_cast<const T *>(u.g), static_cast<const T *>(u.d)}, u.n, {S0, S1});
    });
    v.read(S0, 2, out);
  }

  /// The gradient waits for the next one.
  void keep_gradient(double size) {
    const int i = numbers.next();
    units.y[i] = size;
    each([&](const Curved &u, auto one, auto h) {
      using T = decltype(one);
      using H = decltype(h);
      v.run(Put<T, H>{static_cast<const T *>(u.g), y_of<T, H>(u, i)}, u.n, {}, {}, false);
    });
  }

  /// After a step t d, of size `far`, to a gradient of size `size`.
  void learn(double t, double far, double size) {
    const int i = numbers.next();
    const double was = units.y[i];
    v.clear(S0, 2);
    units.s[i] = far;
    each([&](const Curved &u, auto one, auto h) {
      using T = decltype(one);
      using H = decltype(h);
      sums(Remember<T, H>{static_cast<const T *>(u.g), static_cast<const T *>(u.d),
                          s_of<T, H>(u, i), kept<T, H>(u, 2 * i + 1, was),
                          kept<T, H>(u, 2 * i + 1, was + size), T(t)},
           u.n, {S0, S1});
    });
    units.y[i] = was + size;
    double own[2];
    v.read(S0, 2, own);
    // BART's rho would be infinite or of the wrong sign without this.
    const bool good = own[0] > 1e-10 * far * std::sqrt(own[1]);
    std::vector<double> with(2 * f.memory);
    const int held = numbers.count(), older = std::min<int>(held, int(f.memory) - 1);
    auto meet = [&](auto slot, int count) {
      groups(count, [&](int from, auto k) {
        constexpr int K = decltype(k)::value;
        std::array<int, 2 * K> out;
        for (int o = 0; o < 2 * K; ++o)
          out[o] = S0 + o;
        v.clear(S0, 2 * K);
        each([&](const Curved &u, auto one, auto h) {
          using T = decltype(one);
          using H = decltype(h);
          Against<T, H, K> pass{static_cast<const T *>(u.g), {}, {}};
          for (int q = 0; q < K; ++q)
            pass.s[q] = s_of<T, H>(u, slot(from + q)), pass.y[q] = y_of<T, H>(u, slot(from + q));
          sums(pass, u.n, out);
        });
        double said[2 * K];
        v.read(S0, 2 * K, said);
        for (int q = 0; q < K; ++q)
          with[2 * slot(from + q)] = said[2 * q], with[2 * slot(from + q) + 1] = said[2 * q + 1];
      });
    };
    if (good) {
      meet([&](int k) { return k ? numbers.slot(k - 1) : i; }, older + 1);
      numbers.remember(own[0], own[1], with);
    } else {
      // The oldest pair, if this slot was its, is gone.
      meet([&](int k) { return numbers.slot(k); }, older);
      numbers.lose(older);
      numbers.meet(with);
    }
  }

  /// The next direction; <g, d> and |d|^2
  void direct(double *out) {
    numbers.loops();
    const int held = numbers.count();
    v.clear(S0, 2);
    each([&](const Curved &u, auto one, auto h) {
      using T = decltype(one);
      using H = decltype(h);
      const T *g = static_cast<const T *>(u.g);
      T *d = static_cast<T *>(u.d);
      auto blend = [&](int from, auto k, auto last) {
        constexpr int K = decltype(k)::value;
        constexpr bool Last = decltype(last)::value;
        Aim<T, H, K, Last> pass{from ? d : g, g, d, from ? T(1) : T(numbers.c), {}, {}, {}, {}};
        for (int q = 0; q < K; ++q) {
          const int i = numbers.slot(from + q);
          pass.s[q] = s_of<T, H>(u, i), pass.y[q] = y_of<T, H>(u, i);
          pass.a[q] = T(numbers.a[i]), pass.b[q] = T(numbers.b[i]);
        }
        if constexpr (Last)
          sums(pass, u.n, {S0, S1});
        else
          v.run(pass, u.n, {}, {}, false);
      };
      if (!held)
        return blend(0, std::integral_constant<int, 0>(), std::true_type());
      groups(held, [&](int from, auto k) {
        if (from + decltype(k)::value == held)
          blend(from, k, std::true_type());
        else
          blend(from, k, std::false_type());
      });
    });
    v.read(S0, 2, out);
  }
  int count() const { return numbers.count(); }
  void forget() { numbers.lose(0); }
};

/// Returns 0, or -1 when a host step failed.  x is the best point found.
template <class V> int64_t lbfgs(V &v, Lbfgs &f) {
  Quasi<V> to(v, f);
  Curved &first = f.of[0];
  bool wide = true;
  for (int64_t k = 0; k < f.count; ++k)
    wide = wide && f.of[k].wide;
  const double eps =
      wide ? std::numeric_limits<double>::epsilon() : std::numeric_limits<float>::epsilon();
  void **buffers = f.normal ? f.normal->buffers : nullptr;
  const int64_t n = first.n / 2; // of a program: complex numbers
  double flat = 0;               // the value of the parabola
  double rounding = 0;           // a gradient of this size is that of the products
  auto c = [](void *p) { return static_cast<cx *>(p); };

  // With g, its gradient is added to that of the parabola, in the product's place.
  auto whole = [&](double *value) {
    *value = 0;
    if (!f.energy)
      return 0;
    v.combine(false, 1, f.b, buffers[1], n);
    first.g = buffers[1];
    return f.energy(f.context, 0, 1, value);
  };

  if (f.normal) {
    if (apply(v, *f.normal, 0, 1))
      return -1;
    double s[3];
    v.run(Worth{c(buffers[0]), c(buffers[1]), c(f.b)}, n, {}, {S0, S1, S2}, false);
    v.read(S0, 3, s);
    flat = f.base + 0.5 * s[0] - s[1] + 0.5 * f.lam * s[2];
    if (f.lam == 0 && !f.energy) { // a system that may be singular, as in `cg`
      v.norm(f.b, S0, n);
      v.read(S0, 1, s);
      rounding = 4 * eps * std::sqrt(s[0]);
    }
    v.mix(f.b, buffers[1], -1, 1, n);
    if (f.lam != 0)
      v.combine(true, f.lam, buffers[0], f.b, n);
    first.g = f.b;
    if (whole(&f.value))
      return -1;
    f.value += flat;
  } else if (f.slope(f.context, &f.value)) {
    return -1;
  }

  double begun = 0, size = 0; // |g| at the start and now
  double alone = f.step;      // the length to try without a history
  for (f.taken = 0; f.taken < f.iters; ++f.taken) {
    if (f.monitor)
      if (const int said = f.monitor(f.context, f.taken, f.value))
        return said < 0 ? -1 : 0;
    double now[2]; // <g, d>, |d|^2
    to.direct(now);
    if (!(now[0] < 0) && to.count()) { // rounding
      to.forget();
      to.direct(now);
    }
    if (!(now[0] < 0) || !std::isfinite(f.value)) // nothing is left to do
      return 0;
    const double slope = -now[0], far = std::sqrt(now[1]), before = f.value;
    const double noise = eps * std::max(std::fabs(before), std::fabs(f.base));
    if (f.taken == 0) {
      begun = size = far; // d = -g
      const double length = to.far();
      if (length > 0) // not far beyond x, which has the scale of the unknowns
        alone = std::min(alone, length / far);
    }
    to.keep_gradient(size);
    to.set_out();
    const bool learned = to.count() > 0;
    double at = 0; // how far along d x is
    auto go = [&](double length) {
      to.move(at, length);
      at = length;
    };
    double s[2];

    if (f.normal) {
      if (apply(v, *f.normal, 2, 1))
        return -1;
      if (f.lam != 0)
        v.combine(true, f.lam, buffers[2], buffers[1], n);
      v.clear(S0, 2); // other sums here are over twice the entries, in more parts
      v.overlap(buffers[2], buffers[1], S0, n);
      v.overlap(buffers[2], f.b, S1, n);
      v.read(S0, 2, s);
      const double bend = s[0], tilt = s[1]; // the parabola along d
      auto parabola = [&] { return flat + at * (tilt + 0.5 * at * bend); };
      const double lowest = bend > 0 ? slope / bend : alone;
      Backtrack search{before, slope, noise};
      if (f.energy) {
        search.length = learned ? 1.0 : lowest;
        while (true) {
          double g = 0;
          go(search.length);
          if (f.energy(f.context, 0, -1, &g))
            return -1;
          f.value = parabola() + g;
          if (search.enough(f.value))
            break;
          if (!search.shorter(f.value)) {
            go(0);
            f.value = before;
            return 0;
          }
        }
      } else if (bend > 0) {
        go(lowest);
      } else {
        return 0;
      }
      v.combine(true, at, buffers[1], f.b, n);
      flat = parabola();
      if (whole(&f.value))
        return -1;
      f.value += flat;
      to.slopes(s);
    } else {
      Wolfe search{before, slope, noise, learned ? 1.0 : alone};
      if (!learned)
        search.reach = 1000; // nothing is known of the scale
      while (true) {
        go(search.length);
        if (f.slope(f.context, &f.value))
          return -1;
        to.slopes(s);
        const auto said = search.said(f.value, -s[0]);
        if (said == Wolfe::TAKE)
          break;
        if (said == Wolfe::STOP) {
          go(0);
          f.value = before;
          return 0;
        }
      }
    }
    if (v.failed)
      return -1;
    alone = at;
    size = std::sqrt(s[1]);
    if (before - f.value <= f.ftol * std::fabs(f.value) ||
        size <= std::max(f.gtol * begun, rounding)) {
      ++f.taken;
      break;
    }
    if (f.taken + 1 < f.iters)
      to.learn(at, at * far, size);
  }
  if (f.monitor)
    return f.monitor(f.context, f.taken, f.value) < 0 ? -1 : 0;
  return 0;
}

} // namespace mrlang_solvers

#endif
