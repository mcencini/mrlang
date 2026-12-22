// The adjoint of epg_adjoint.h for pools that exchange magnetization: POOLS of
// them precess, and with BOUND one more, semisolid, has a longitudinal state
// only, which pulses saturate.
//
// After BlochSim's src/blochsim/_layout_complex_vjp.hpp, but for the intervals'
// operators.  These are made outside (src/mrlang/_pools.py), as for mri.epg:
// Z -> E Z + g and F+ -> C F+, one of each per distinct interval and voxel.  The
// sweep gives the gradient by them, and PyTorch takes it on to the tissue.  By
// the length of a row it is <A E, dE> + <A (g - rest), dg> + <R C, dC>, with
// A and R the rates that E and C are the exponentials of.

#ifndef MRLANG_EPG_ADJOINT_POOLS_H
#define MRLANG_EPG_ADJOINT_POOLS_H

#include "epg_adjoint.h"

namespace mrlang_epg {

template <class N, int POOLS, bool BOUND, class Env>
struct PooledSweep : Sweep<N, 2, true, Env> {
  using Base = Sweep<N, 2, true, Env>;
  using C = Complex<N>;
  using Base::at, Base::x, Base::y, Base::p, Base::r, Base::env, Base::by, Base::ints, Base::values;
  using Base::number, Base::join, Base::split, Base::b1, Base::b0, Base::efficiency;
  using Base::Base;
  static constexpr int BANKS = 2 * POOLS, ALONG = POOLS + BOUND;
  static constexpr int ENTRIES = ALONG * (ALONG + 1) + 2 * POOLS * POOLS;

  /// An interval's operators, or a cotangent or derivative of them.
  struct Mix {
    N e[ALONG][ALONG], g[ALONG];
    C c[POOLS][POOLS];

    template <class F> MRLANG_HD void each(F f) {
      int64_t entry = 0;
      for (auto &row : e)
        for (N &v : row)
          f(entry++, v);
      for (N &v : g)
        f(entry++, v);
      for (auto &row : c)
        for (C &v : row)
          f(entry++, v.re), f(entry++, v.im);
    }
  };
  Mix mix, rates;
  int64_t mixed; // the interval in `mix`
  N line, kept;  // the semisolid pool's absorption; what a pulse leaves of it

  /// One order of all pools: (set, pool) along, and F+ and F-.
  struct Order {
    N z[2][ALONG];
    C f[POOLS], m[POOLS];
  };

  MRLANG_HD N &bound(N *s, int set, int64_t k) {
    return s[(BANKS * WHICH + set) * p.states + k];
  }
  MRLANG_HD void get(int64_t interval, Mix &to) {
    to.each([&](int64_t entry, N &v) {
      v = env.template exchange<N>(p, interval * ENTRIES + entry);
    });
  }
  MRLANG_HD void need(int64_t interval) {
    if (interval != mixed)
      get(interval, mix), mixed = interval;
  }
  /// Adds to the gradient by an interval; returns that by its length.
  MRLANG_HD N give(int64_t interval, Mix &d) {
    d.each([&](int64_t entry, N &v) { env.give(p, interval * ENTRIES + entry, v); });
    N time = number(0.0f);
    for (int a = 0; a < ALONG; ++a)
      for (int o = 0; o < ALONG; ++o) {
        N sum = mix.e[0][0] - mix.e[0][0], short_ = sum;
        for (int b = 0; b < ALONG; ++b)
          sum = sum + rates.e[a][b] * mix.e[b][o];
        time = time + sum * d.e[a][o];
        if (o == 0) {
          for (int b = 0; b < ALONG; ++b)
            short_ = short_ + rates.e[a][b] * (mix.g[b] - rates.g[b]);
          time = time + short_ * d.g[a];
        }
      }
    for (int a = 0; a < POOLS; ++a)
      for (int o = 0; o < POOLS; ++o)
        for (int b = 0; b < POOLS; ++b)
          time = time + dot(rates.c[a][b] * mix.c[b][o], d.c[a][o]);
    return time;
  }

  MRLANG_HD void start() {
    Base::start();
    line = p.tissue[LINE] ? env.template read<N>(p.tissue[LINE], p.direction[LINE]) : number(0.0f);
    get(p.intervals - 1, rates);
    get(0, mix), mixed = 0; // at rest, every pool holds its share
    for (int a = 0; a < ALONG; ++a) {
      rates.g[a] = mix.g[a];
      (a < POOLS ? at(x, 2 * a, Z, 0) : bound(x, 0, 0)) = mix.g[a];
    }
  }

  template <Pass PASS> MRLANG_HD void begin(int64_t i) {
    this->template read<PASS>(i);
    need(ints(i)[6]);
    this->template shift<BANKS>(i);
    if constexpr (BOUND) {
      for (int set = 0; set < 2; ++set)
        for (int64_t k = this->before(i); k < ints(i)[3]; ++k)
          bound(x, set, k) = number(0.0f);
      const N angle = b1 * r.flip;
      kept = exp_(-(angle * angle * line * values(i)[9]));
    }
  }

  /// Order k in the frame of the row's pulse.
  MRLANG_HD void turned(int64_t k, Order &v) {
    for (int pool = 0; pool < POOLS; ++pool) {
      N one[2][WHICH];
      this->turn(k, one, 2 * pool);
      v.f[pool] = {one[1][P], one[0][P]}, v.m[pool] = {one[1][M], one[0][M]};
      v.z[0][pool] = one[0][Z], v.z[1][pool] = one[1][Z];
    }
    if constexpr (BOUND)
      v.z[0][POOLS] = bound(x, 0, k), v.z[1][POOLS] = bound(x, 1, k);
  }

  MRLANG_HD void exchanged(int64_t k, const Order &v, Order &q) {
    for (int set = 0; set < 2; ++set)
      for (int a = 0; a < ALONG; ++a) {
        N sum = mix.e[a][0] * v.z[set][0];
        for (int b = 1; b < ALONG; ++b)
          sum = sum + mix.e[a][b] * v.z[set][b];
        q.z[set][a] = k == 0 && set == 0 ? sum + mix.g[a] : sum;
      }
    for (int a = 0; a < POOLS; ++a) {
      q.f[a] = mix.c[a][0] * v.f[0], q.m[a] = conj(mix.c[a][0]) * v.m[0];
      for (int b = 1; b < POOLS; ++b)
        q.f[a] = q.f[a] + mix.c[a][b] * v.f[b], q.m[a] = q.m[a] + conj(mix.c[a][b]) * v.m[b];
    }
  }

  template <Pass PASS> MRLANG_HD void forward(int64_t i) {
    begin<PASS>(i);
    const bool shaped = !(ints(i)[0] & FIXED);
    for (int64_t k = 0; k < ints(i)[3]; ++k) {
      Order v, q;
      turned(k, v);
      exchanged(k, v, q);
      for (int pool = 0; pool < POOLS; ++pool) {
        const C z{q.z[0][pool], -q.z[1][pool]};
        C f = q.f[pool], m = q.m[pool], along = z;
        if (shaped) {
          this->shape.apply(q.f[pool], q.m[pool], z, f, m, along);
        } else { // rows that rotate nothing: an inversion, or none
          along = r.c * z;
        }
        at(x, 2 * pool, P, k) = f.im, at(x, 2 * pool + 1, P, k) = f.re;
        at(x, 2 * pool, M, k) = m.im, at(x, 2 * pool + 1, M, k) = m.re;
        at(x, 2 * pool, Z, k) = along.re, at(x, 2 * pool + 1, Z, k) = -along.im;
      }
      if constexpr (BOUND)
        bound(x, 0, k) = q.z[0][POOLS] * kept, bound(x, 1, k) = q.z[1][POOLS] * kept;
    }
  }

  MRLANG_HD void backward(int64_t i) {
    begin<BACK>(i);
    const int32_t flags = ints(i)[0];
    const bool shaped = !(flags & FIXED);
    const N zero = number(0.0f);
    N angle = zero, phase = zero, inverted = zero, precessed = zero, saturated = zero;
    Mix d;
    d.each([&](int64_t, N &v) { v = zero; });
    for (int64_t k = 0; k < ints(i)[3]; ++k) {
      Order v, q, w;
      turned(k, v);
      exchanged(k, v, q);
      // Back through the pulse.
      for (int pool = 0; pool < POOLS; ++pool) {
        const C z{q.z[0][pool], -q.z[1][pool]};
        const C f{at(y, 2 * pool + 1, P, k), at(y, 2 * pool, P, k)};
        const C m{at(y, 2 * pool + 1, M, k), at(y, 2 * pool, M, k)};
        const C along{at(y, 2 * pool, Z, k), -at(y, 2 * pool + 1, Z, k)};
        C a, b, c;
        if (shaped) {
          this->byAngle.apply(q.f[pool], q.m[pool], z, a, b, c);
          angle = angle + dot(f, a) + dot(m, b) + dot(along, c);
          this->byPhase.apply(q.f[pool], q.m[pool], z, a, b, c);
          phase = phase + dot(f, a) + dot(m, b) + dot(along, c);
          this->shape.back(f, m, along, a, b, c);
        } else {
          inverted = inverted + dot(along, z);
          a = f, b = m, c = r.c * along;
        }
        w.f[pool] = a, w.m[pool] = b, w.z[0][pool] = c.re, w.z[1][pool] = -c.im;
      }
      if constexpr (BOUND)
        for (int set = 0; set < 2; ++set) {
          w.z[set][POOLS] = bound(y, set, k) * kept;
          saturated = saturated - w.z[set][POOLS] * q.z[set][POOLS];
        }
      // Back through the interval.
      for (int a = 0; a < ALONG; ++a) {
        for (int b = 0; b < ALONG; ++b)
          d.e[a][b] = d.e[a][b] + w.z[0][a] * v.z[0][b] + w.z[1][a] * v.z[1][b];
        if (k == 0)
          d.g[a] = d.g[a] + w.z[0][a];
      }
      for (int a = 0; a < POOLS; ++a)
        for (int b = 0; b < POOLS; ++b)
          d.c[a][b] = d.c[a][b] + w.f[a] * conj(v.f[b]) + v.m[b] * conj(w.m[a]);
      for (int b = 0; b < ALONG; ++b)
        for (int set = 0; set < 2; ++set) {
          N sum = mix.e[0][b] * w.z[set][0];
          for (int a = 1; a < ALONG; ++a)
            sum = sum + mix.e[a][b] * w.z[set][a];
          (b < POOLS ? at(y, 2 * b + set, Z, k) : bound(y, set, k)) = sum;
        }
      for (int b = 0; b < POOLS; ++b) {
        C f = conj(mix.c[0][b]) * w.f[0], m = mix.c[0][b] * w.m[0];
        for (int a = 1; a < POOLS; ++a)
          f = f + conj(mix.c[a][b]) * w.f[a], m = m + mix.c[a][b] * w.m[a];
        precessed = precessed + f.re * v.f[b].im - f.im * v.f[b].re;
        precessed = precessed - m.re * v.m[b].im + m.im * v.m[b].re;
        at(y, 2 * b, P, k) = f.im * r.frameC + f.re * r.frameS;
        at(y, 2 * b + 1, P, k) = f.re * r.frameC - f.im * r.frameS;
        at(y, 2 * b, M, k) = m.im * r.frameC - m.re * r.frameS;
        at(y, 2 * b + 1, M, k) = m.re * r.frameC + m.im * r.frameS;
      }
    }
    this->template shiftBack<BANKS>(i);
    if constexpr (BOUND)
      for (int set = 0; set < 2; ++set)
        for (int64_t k = ints(i)[3]; k < this->before(i); ++k)
          bound(y, set, k) = zero;

    N time = give(ints(i)[6], d);
    if (this->field) {
      time = time + precessed * b0 * TWO_PI;
      by[B0] = by[B0] + precessed * (TWO_PI * values(i)[7]);
    }
    env.total(i * PER_ROW + BY_TIME, time);
    env.total(i * PER_ROW + BY_PHASE, phase);
    if (shaped) {
      if constexpr (BOUND) { // the exponent is -deposit (b1 flip)^2 line
        const N turn = b1 * r.flip, deposited = saturated * values(i)[9];
        by[LINE] = by[LINE] + deposited * turn * turn;
        angle = angle + deposited * line * turn * 2.0f;
      }
      env.total(i * PER_ROW + BY_FLIP, angle * b1);
      by[B1] = by[B1] + angle * r.flip;
    } else if (flags & INVERT) { // the table holds minus the event's own
      env.total(i * PER_ROW + BY_EFFICIENCY, -(inverted * efficiency));
      by[EFFICIENCY] = by[EFFICIENCY] + inverted * values(i)[2];
    }
  }

  /// Sample j sees the state after row i: its part of the cotangent.
  MRLANG_HD void sample(int64_t j, int64_t i) {
    const int64_t s = p.sample_ints[p.sample_width * j + 1];
    const float t = p.sample_times[2 * j];
    if (s >= ints(i)[3]) // an order that is not held: zero
      return;
    C cot;
    this->recorded(j, cot.re, cot.im);
    if (this->field) {
      N sn, cs;
      sincos_(env.wrap(b0 * t) * TWO_PI, sn, cs);
      cot = C{cs, sn} * cot;
    }
    const int64_t interval = p.sample_ints[p.sample_width * j + 3];
    need(interval);
    Mix d;
    d.each([&](int64_t, N &v) { v = number(0.0f); });
    C value{number(0.0f), number(0.0f)};
    for (int b = 0; b < POOLS; ++b) {
      C sum = mix.c[0][b];
      for (int a = 1; a < POOLS; ++a)
        sum = sum + mix.c[a][b];
      const C held = s ? C{at(x, 2 * b + 1, M, s), -at(x, 2 * b, M, s)}
                       : C{at(x, 2 * b + 1, P, 0), at(x, 2 * b, P, 0)};
      value = value + sum * held;
      for (int a = 0; a < POOLS; ++a)
        d.c[a][b] = cot * conj(held);
      const C back = conj(sum) * cot;
      if (s) {
        at(y, 2 * b, M, s) = at(y, 2 * b, M, s) - back.im;
        at(y, 2 * b + 1, M, s) = at(y, 2 * b + 1, M, s) + back.re;
      } else {
        at(y, 2 * b, P, 0) = at(y, 2 * b, P, 0) + back.im;
        at(y, 2 * b + 1, P, 0) = at(y, 2 * b + 1, P, 0) + back.re;
      }
    }
    N time = give(interval, d);
    const N imag = cot.re * value.im - cot.im * value.re;
    if (this->field) {
      time = time + imag * b0 * TWO_PI;
      by[B0] = by[B0] + imag * (TWO_PI * t);
    }
    env.total(p.rows * PER_ROW + j * PER_SAMPLE + BY_DELAY, time);
    env.total(p.rows * PER_ROW + j * PER_SAMPLE + BY_TURN, imag);
  }

  MRLANG_HD void finish() {
    Mix d; // the state at rest is where the train starts
    d.each([&](int64_t, N &v) { v = number(0.0f); });
    for (int a = 0; a < ALONG; ++a)
      d.g[a] = a < POOLS ? at(y, 2 * a, Z, 0) : bound(y, 0, 0);
    d.each([&](int64_t entry, N &v) { env.give(p, entry, v); });
    Base::finish();
  }
};

} // namespace mrlang_epg

#endif
