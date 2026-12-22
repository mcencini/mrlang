// A sampled RF pulse played with a gradient, on spins at a list of places:
// what it does to each (its Cayley-Klein pair) or to a magnetization, and the
// way back to the samples of both.
//
// Ported from BlochSim's src/blochsim/_spinor_cpu.cpp (step, compose_block):
// each sample is one rotation about the whole field, right-handed by its length.
//
// Its coefficients are functions of the squared angle with no root in them.
// BlochSim takes their series near zero (1e-18, and 1e-3 for the slopes); the
// series here is longer and serves up to one radian squared, which is nearly
// every sample there is, and needs no sine.  The way back is not in BlochSim.
// It walks the samples in segments, from states kept at the start of each, so
// that a card holds one state in SEGMENT and a CPU stays in its cache.

#ifndef MRLANG_PULSE_H
#define MRLANG_PULSE_H

#include "common/multi.h"

namespace mrlang_pulse {

using namespace mrlang;

constexpr int SEGMENT = 32;

/// T is float or double.  Pairs are complex, real part first.  Anything but
/// `drive`, `start` and `out` may be null.
template <class T> struct Problem {
  const T *drive;    // (channels, samples) pairs, rad per sample
  const T *maps;     // (channels, points) pairs
  const T *gradient; // (samples, 3), rad per sample and metre
  const T *places;   // (3, points), m
  const T *offset;   // (points), rad per sample, or per unit of `dwell`
  const T *dwell;    // (samples)
  const T *keep;     // (2, points): what half a sample leaves of T1's and T2's
  const T *start;    // (states, points)
  T *out;            // (states, points)
  // Backward: the gradient by `out`, and those by the rest.
  const T *by_out;
  double *totals;                               // (groups, samples, 2 channels + 4)
  T *kept;                                      // (segments, states, points)
  T *by_maps, *by_places, *by_offset, *by_keep; // as what they are of
  T *by_start;
  int64_t samples, points, first, count; // the points of this launch
  int32_t channels, magnetization, backward, padding;
};

/// cos(angle / 2) and sin(angle / 2) / angle by the squared angle, with slopes.
template <class N> struct Turn {
  using F = typename Innermost<N>::type;
  N cosine, scale, cosine_slope, scale_slope;

  MRLANG_HD explicit Turn(const N &square) {
    const auto near = square < F(1);
    if (!all_(near)) {
      const N safe = where_(near, square * F(0) + F(1), square);
      const N angle = exact_sqrt(safe), half = angle * F(0.5);
      cosine = exact_cos(half);
      scale = exact_sin(half) / angle;
      scale_slope = (cosine * F(0.5) - scale) / (safe * F(2));
      if (!mixed_(near)) {
        cosine_slope = scale * F(-0.25);
        return;
      }
    }
    // Of (-square / 4)^k / (2 k)! and half of the same over (2 k + 1)!
    const N x = square * F(-0.25);
    N c = x * F(1.0 / 132) + F(1), s = x * F(1.0 / 156) + F(1), d = x * F(6.0 / 5 / 156) + F(1);
    const F even[] = {F(1.0 / 90), F(1.0 / 56), F(1.0 / 30), F(1.0 / 12), F(1.0 / 2)};
    const F odd[] = {F(1.0 / 110), F(1.0 / 72), F(1.0 / 42), F(1.0 / 20), F(1.0 / 6)};
    for (int i = 0; i < 5; ++i) {
      c = x * c * even[i] + F(1);
      s = x * s * odd[i] + F(1);
      if (i < 4) // the slope's term k is (k + 1) / k times as large
        d = x * d * (odd[i] * F(5 - i) / F(4 - i)) + F(1);
    }
    s = s * F(0.5), d = d * F(-1.0 / 48);
    if (all_(near)) {
      cosine = c, scale = s, scale_slope = d;
    } else {
      cosine = where_(near, c, cosine), scale = where_(near, s, scale);
      scale_slope = where_(near, d, scale_slope);
    }
    cosine_slope = scale * F(-0.25);
  }
};

template <class N> struct Vec {
  N x, y, z;
};
template <class N> MRLANG_HD Vec<N> operator+(const Vec<N> &a, const Vec<N> &b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <class N> MRLANG_HD Vec<N> operator*(const N &a, const Vec<N> &b) {
  return {a * b.x, a * b.y, a * b.z};
}
template <class N> MRLANG_HD Vec<N> cross(const Vec<N> &a, const Vec<N> &b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class N> MRLANG_HD N dot(const Vec<N> &a, const Vec<N> &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/// The pair (a, b), Mxy = -2 conj(a b) and Mz = |a|^2 - |b|^2 from +z.
template <class N> struct Spinor {
  static constexpr int STATES = 4;
  using F = typename Innermost<N>::type;
  N at[4];

  MRLANG_HD void relax(const N &, const N &) {}
  MRLANG_HD void unrelax(const Spinor &, const N &, const N &, N &, N &) {}
  // A = (c, -z k), B = (-y k, -x k): a' = A a - B conj(b), b' = B conj(a) + A b
  MRLANG_HD void rotate(const Vec<N> &u, const Turn<N> &t) {
    const Complex<N> step_a{t.cosine, -u.z * t.scale}, step_b{-u.y * t.scale, -u.x * t.scale};
    const Complex<N> a{at[0], at[1]}, b{at[2], at[3]};
    const Complex<N> next_a = step_a * a - step_b * conj(b);
    const Complex<N> next_b = step_b * conj(a) + step_a * b;
    at[0] = next_a.re, at[1] = next_a.im, at[2] = next_b.re, at[3] = next_b.im;
  }
  /// This, the gradient by the state after a rotation of `before`, becomes that
  /// by `before`; adds to that by the angles.
  MRLANG_HD void unrotate(const Spinor &before, const Vec<N> &u, const Turn<N> &t, Vec<N> &by) {
    const Complex<N> step_a{t.cosine, -u.z * t.scale}, step_b{-u.y * t.scale, -u.x * t.scale};
    const Complex<N> a{before.at[0], before.at[1]}, b{before.at[2], before.at[3]};
    const Complex<N> ga{at[0], at[1]}, gb{at[2], at[3]};
    const Complex<N> by_a = conj(step_a) * ga + step_b * conj(gb);
    const Complex<N> by_b = conj(step_a) * gb - step_b * conj(ga);
    const Complex<N> of_a = ga * conj(a) + gb * conj(b), of_b = gb * a - ga * b;
    const N by_scale = -(u.z * of_a.im) - u.y * of_b.re - u.x * of_b.im;
    const N by_square = (of_a.re * t.cosine_slope + by_scale * t.scale_slope) * F(2);
    by.x = by.x + u.x * by_square - t.scale * of_b.im;
    by.y = by.y + u.y * by_square - t.scale * of_b.re;
    by.z = by.z + u.z * by_square - t.scale * of_a.im;
    at[0] = by_a.re, at[1] = by_a.im, at[2] = by_b.re, at[3] = by_b.im;
  }
};

/// A magnetization, whose size at rest is one.
template <class N> struct Magnetization {
  static constexpr int STATES = 3;
  using F = typename Innermost<N>::type;
  N at[3];

  MRLANG_HD Vec<N> vec() const { return {at[0], at[1], at[2]}; }
  MRLANG_HD void set(const Vec<N> &v) { at[0] = v.x, at[1] = v.y, at[2] = v.z; }
  MRLANG_HD void relax(const N &e1, const N &e2) {
    at[0] = at[0] * e2, at[1] = at[1] * e2;
    at[2] = (at[2] - F(1)) * e1 + F(1);
  }
  MRLANG_HD void unrelax(const Magnetization &before, const N &e1, const N &e2, N &by1, N &by2) {
    by1 = by1 + at[2] * (before.at[2] - F(1));
    by2 = by2 + at[0] * before.at[0] + at[1] * before.at[1];
    at[0] = at[0] * e2, at[1] = at[1] * e2, at[2] = at[2] * e1;
  }
  // M + 2 c k (u x M) + 2 k^2 u x (u x M)
  MRLANG_HD void rotate(const Vec<N> &u, const Turn<N> &t) {
    const Vec<N> m = vec(), v = cross(u, m), w = cross(u, v);
    const N twice = t.scale * F(2);
    set(m + (twice * t.cosine) * v + (twice * t.scale) * w);
  }
  MRLANG_HD void unrotate(const Magnetization &before, const Vec<N> &u, const Turn<N> &t,
                          Vec<N> &by) {
    const Vec<N> m = before.vec(), v = cross(u, m), w = cross(u, v), g = vec();
    const N twice = t.scale * F(2), once = twice * t.cosine, again = twice * t.scale;
    const Vec<N> by_w = again * g, by_v = once * g + cross(by_w, u);
    const N of_v = dot(g, v) * F(2), of_w = dot(g, w) * F(2);
    const N by_cosine = of_v * t.scale, by_scale = of_v * t.cosine + of_w * twice;
    const N by_square = (by_cosine * t.cosine_slope + by_scale * t.scale_slope) * F(2);
    by = by + cross(v, by_w) + cross(m, by_v) + by_square * u;
    set(g + cross(by_v, u));
  }
};

/// What a sample does at the points of one Env.
template <class N, class T, class Env> struct Field {
  const Problem<T> &p;
  const Env &env;
  N place[3], offset;

  MRLANG_HD Field(const Problem<T> &p, const Env &env) : p(p), env(env) {
    for (int i = 0; i < 3; ++i)
      place[i] = p.places ? env.read(p.places + i * p.points) : N{};
    offset = p.offset ? env.read(p.offset) : N{};
  }
  MRLANG_HD Complex<N> map(int channel) const {
    return env.pair(p.maps + 2 * channel * p.points);
  }
  MRLANG_HD Vec<N> operator()(int64_t sample) const {
    Vec<N> u{N{}, N{}, p.dwell ? offset * p.dwell[sample] : offset};
    for (int c = 0; c < p.channels; ++c) {
      const T *b = p.drive + 2 * (c * p.samples + sample);
      if (p.maps) {
        const Complex<N> m = map(c);
        u.x = u.x + m.re * b[0] - m.im * b[1], u.y = u.y + m.re * b[1] + m.im * b[0];
      } else {
        u.x = u.x + b[0], u.y = u.y + b[1];
      }
    }
    if (p.gradient)
      for (int i = 0; i < 3; ++i)
        u.z = u.z + place[i] * p.gradient[3 * sample + i];
    return u;
  }
};

template <class N> MRLANG_HD Turn<N> turn_of(const Vec<N> &u) { return Turn<N>(dot(u, u)); }

template <class S, class N, class T, class Env>
MRLANG_HD void forward(const Problem<T> &p, const Env &env) {
  const Field<N, T, Env> field(p, env);
  S state;
  for (int i = 0; i < S::STATES; ++i)
    state.at[i] = env.read(p.start + i * p.points);
  N e1{}, e2{};
  if (p.keep)
    e1 = env.read(p.keep), e2 = env.read(p.keep + p.points);
  for (int64_t t = 0; t < p.samples; ++t) {
    if (p.kept && t % SEGMENT == 0)
      for (int i = 0; i < S::STATES; ++i)
        env.keep(p.kept, t / SEGMENT * S::STATES + i, state.at[i]);
    const Vec<N> u = field(t);
    if (p.keep)
      state.relax(e1, e2);
    state.rotate(u, turn_of(u));
    if (p.keep)
      state.relax(e1, e2);
  }
  if (p.out)
    for (int i = 0; i < S::STATES; ++i)
      env.write(p.out + i * p.points, state.at[i]);
}

template <class S, class N, class T, class Env>
MRLANG_HD void backward(const Problem<T> &p, Env &env) {
  const Field<N, T, Env> field(p, env);
  S grad;
  for (int i = 0; i < S::STATES; ++i)
    grad.at[i] = env.read(p.by_out + i * p.points);
  N e1{}, e2{}, by1{}, by2{}, by_place[3]{}, by_offset{};
  if (p.keep)
    e1 = env.read(p.keep), e2 = env.read(p.keep + p.points);
  const int64_t each = 2 * p.channels + 4;
  for (int64_t segment = (p.samples + SEGMENT - 1) / SEGMENT - 1; segment >= 0; --segment) {
    const int64_t begin = segment * SEGMENT;
    const int held = int(p.samples - begin < SEGMENT ? p.samples - begin : SEGMENT);
    S states[SEGMENT];
    S state;
    for (int i = 0; i < S::STATES; ++i)
      state.at[i] = env.kept(p.kept, segment * S::STATES + i);
    for (int k = 0; k < held; ++k) {
      states[k] = state;
      if (k + 1 == held)
        break;
      const Vec<N> u = field(begin + k);
      if (p.keep)
        state.relax(e1, e2);
      state.rotate(u, turn_of(u));
      if (p.keep)
        state.relax(e1, e2);
    }
    for (int k = held - 1; k >= 0; --k) {
      const int64_t t = begin + k;
      const Vec<N> u = field(t);
      const Turn<N> turn = turn_of(u);
      Vec<N> by{N{}, N{}, N{}};
      S before = states[k];
      if (p.keep) {
        before.relax(e1, e2);
        S after = before;
        after.rotate(u, turn);
        grad.unrelax(after, e1, e2, by1, by2);
      }
      grad.unrotate(before, u, turn, by);
      if (p.keep)
        grad.unrelax(states[k], e1, e2, by1, by2);
      for (int c = 0; c < p.channels; ++c) {
        const Complex<N> g{by.x, by.y};
        const Complex<N> of = p.maps ? conj(field.map(c)) * g : g;
        env.total(t * each + 2 * c, of.re), env.total(t * each + 2 * c + 1, of.im);
        if (p.by_maps) {
          const T *b = p.drive + 2 * (c * p.samples + t);
          env.addPair(p.by_maps + 2 * c * p.points,
                      {by.x * b[0] + by.y * b[1], by.y * b[0] - by.x * b[1]});
        }
      }
      if (p.gradient)
        for (int i = 0; i < 3; ++i) {
          env.total(t * each + 2 * p.channels + i, by.z * field.place[i]);
          by_place[i] = by_place[i] + by.z * p.gradient[3 * t + i];
        }
      if (p.dwell) {
        env.total(t * each + 2 * p.channels + 3, by.z * field.offset);
        by.z = by.z * p.dwell[t];
      }
      by_offset = by_offset + by.z;
    }
  }
  if (p.by_places)
    for (int i = 0; i < 3; ++i)
      env.write(p.by_places + i * p.points, by_place[i]);
  if (p.by_offset)
    env.write(p.by_offset, by_offset);
  if (p.by_keep)
    env.write(p.by_keep, by1), env.write(p.by_keep + p.points, by2);
  if (p.by_start)
    for (int i = 0; i < S::STATES; ++i)
      env.write(p.by_start + i * p.points, grad.at[i]);
}

} // namespace mrlang_pulse

#endif
