// A balanced train whose pulses repeat: the magnetization at each position across
// the slice, with one matrix for a whole period of the train.
//
// With one order a period takes the magnetization M to A M + c, whatever pulses,
// parts of pulses and waits it is made of, and its samples are linear in M as
// well.  A and c are made once per voxel and position, and applied as often as
// the period repeats.  BART does so with `--sim STM` (src/simu/simulation.c,
// create_sim_matrix and apply_sim_matrix), there by a matrix exponential; here
// they are the simulation itself, run on the axes.  With them go their
// derivatives by the tissue:  (A M)' = A M' + A' M.
//
// The tables are those of mri.epg (src/mrlang/_epg.py) for shaped pulses, read as
// epg_adjoint.h does.

#ifndef MRLANG_REPEATS_H
#define MRLANG_REPEATS_H

#include "common/numbers.h"

#include <type_traits>

#ifdef __CUDACC__
#define MRLANG_UNROLL _Pragma("unroll")
#else
#define MRLANG_UNROLL
#endif

namespace mrlang_repeats {

using cx = mrlang::Complex<float>;
#ifndef __CUDACC__
using mrlang::Lanes;
#endif

enum : int32_t { FIXED = 4, SPOIL = 16, INVERT = 32 };
enum { X, Y, Z, AXES };
enum { T1, T2, B1, B0, EFFICIENCY, TISSUES };

/// Mirrors _repeats._Problem in Python.
struct Problem {
  const int32_t *row_ints;       // (rows, row_width): flags, shifts, end, keep, first, shape
  const float *row_values;       // (rows, value_width): dt, flip, c, ...
  const int32_t *sample_ints;    // (samples, 3): flags, shifts, output, which never goes back
  const float *sample_times;     // (samples, time_width)
  const float *factors;          // (samples, columns, 2)
  const float *rotations;        // (positions, rows, 9): of M; read without a map of B1
  const float *profile;          // (positions, shapes, knots, 8): with one, see _transition.py
  const float *tissue[TISSUES];  // (voxels) each, the times in ms; from B1 on, or null
  const cx *amplitude;           // (voxels), or null
  const float *chain;            // (derivatives, voxels)
  cx *signal, *jacobian;         // (outputs, voxels), (outputs, derivatives, voxels)
  int64_t signal_row, jacobian_row, jacobian_column; // strides
  int64_t rows, samples, columns, outputs, positions, shapes, knots, voxels;
  int64_t start, period, repeats; // rows [start, start + period) come `repeats` times
  int32_t row_width, value_width, time_width;
  int32_t projected;           // outputs are columns, not samples
  int32_t lapses;              // the field acts on samples alone, by the time of its own
  int32_t sampled;             // samples in a period, 1 to 4
  int32_t derivatives, wrt[3]; // of the tissue's numbers
};

/// The magnetization, or what a unit of it becomes, with its derivatives.
template <class F, int D> struct State {
  F m[1 + D][AXES];
};

#ifdef __CUDACC__
__device__ __forceinline__ float nearest(float x) { return rintf(x); }
#elif defined(MRLANG_CARD_ON_HOST)
inline float nearest(float x) { return std::rint(x); }
#else
inline Lanes nearest(Lanes x) {
  const Lanes half = x - x + 0.5f;
  return __builtin_convertvector(
      __builtin_convertvector(x + (x < 0.0f ? -half : half), mrlang::Ints), Lanes);
}
#endif

/// One voxel, or one in each lane.  MAPPED: B1 is a map, so that pulses are
/// looked up at the voxel's own.  `Env::gather` reads a table of them.
template <class F, int D, bool MAPPED, class Env> struct Voxel {
  static constexpr float TURN = 6.283185307179586f;
  using Number = std::conditional_t<MAPPED, F, float>;

  const Problem &p;
  F rate[2], by[2]; // 1 / T in 1/s, and its derivative by T
  F b1, b0, efficiency;

  /// What a wait and a pulse do, the same for every state.
  struct Step {
    F e1, e2, c, s;       // decay, and the turn by the field
    F by_t1, by_t2;       // derivatives of the logarithms of e1 and e2
    float by_b0;          // and of the angle
    bool spoils, waits, turns, fixed;
    F z, by_efficiency;   // fixed: what Mz is multiplied by
    Number r[9], by_b1[9]; // otherwise: the rotation
  };

  MRLANG_HD explicit Voxel(const Problem &p) : p(p) {}
  MRLANG_HD void set(const F (&t)[TISSUES]) {
    rate[0] = 1000.0f / t[T1], rate[1] = 1000.0f / t[T2];
    by[0] = -rate[0] / t[T1], by[1] = -rate[1] / t[T2];
    b1 = t[B1], b0 = t[B0], efficiency = t[EFFICIENCY];
  }

  /// exp(-2 pi i b0 t).
  MRLANG_HD void turned(float t, F &c, F &s) const {
    F turns = b0 * t;
    turns = turns - nearest(turns);
    mrlang::sincos_(turns * -TURN, s, c);
  }

  /// `at`: the rotations of a position, or the tables of its pulses.
  MRLANG_HD void read(int64_t i, const float *at, Step &to) const {
    const int32_t *ints = p.row_ints + i * p.row_width;
    const float *values = p.row_values + i * p.value_width;
    const float dt = values[0], wound = values[7];
    to.spoils = (ints[0] & SPOIL) || ints[1];
    to.waits = dt > 0, to.turns = p.tissue[B0] && !p.lapses && wound != 0;
    to.fixed = ints[0] & FIXED;
    if (to.waits) {
      to.e1 = mrlang::exp_(-(rate[0] * dt)), to.e2 = mrlang::exp_(-(rate[1] * dt));
      to.by_t1 = -(by[0] * dt), to.by_t2 = -(by[1] * dt);
    }
    if (to.turns)
      turned(wound, to.c, to.s), to.by_b0 = -TURN * wound;
    if (to.fixed) {
      to.by_efficiency = F{} + ((ints[0] & INVERT) ? values[2] : 0.0f);
      to.z = (ints[0] & INVERT) ? efficiency * values[2] : F{} + values[2];
    } else if constexpr (MAPPED) {
      rotation(values, at + ints[5] * p.knots * 8, to);
    } else {
      MRLANG_UNROLL
      for (int k = 0; k < 9; ++k)
        to.r[k] = at[9 * i + k];
    }
  }

  /// The rotation of M by the pair of a pulse at the voxel's flip, by cubic
  /// Hermite between the knots of its table, as epg_adjoint.h.
  MRLANG_HD void rotation(const float *values, const float *table, Step &to) const {
    using C = mrlang::Complex<F>;
    const float per_radian = values[8], step = 1.0f / per_radian;
    F u = b1 * (values[1] * per_radian), near[4], slope0[4], far[4], slope1[4];
    const F inside = Env::gather(table, p.knots, u, near, slope0, far, slope1);
    const F h01 = u * u * (3.0f - 2.0f * u), h11 = u * u * (u - 1.0f) * step;
    const F h10 = u * (u - 1.0f) * (u - 1.0f) * step;
    F w[4], d[4];
    MRLANG_UNROLL
    for (int k = 0; k < 4; ++k)
      w[k] = near[k] + h01 * (far[k] - near[k]) + h10 * slope0[k] + h11 * slope1[k];
    const C phase{F{} + values[5], F{} - values[6]};
    const C a{w[0], w[1]}, b = C{w[2], w[3]} * phase;
    onto(a * a, b * b, a * b, conj(a) * b, a.re * a.re + a.im * a.im - b.re * b.re - b.im * b.im,
         to.r);
    if constexpr (D > 0) {
      // By B1: past the table's end it is held, and has no slope.
      const F by_angle = inside * values[1];
      const F d01 = by_angle * (6.0f * per_radian) * u * (1.0f - u);
      const F d10 = by_angle * (u * (3.0f * u - 4.0f) + 1.0f);
      const F d11 = by_angle * (u * (3.0f * u - 2.0f));
      MRLANG_UNROLL
      for (int k = 0; k < 4; ++k)
        d[k] = d01 * (far[k] - near[k]) + d10 * slope0[k] + d11 * slope1[k];
      const C da{d[0], d[1]}, db = C{d[2], d[3]} * phase;
      const C ada = a * da, bdb = b * db;
      onto(ada + ada, bdb + bdb, da * b + a * db, conj(da) * b + conj(a) * db,
           2.0f * (a.re * da.re + a.im * da.im - b.re * db.re - b.im * db.im), to.by_b1);
    }
  }
  MRLANG_HD static void onto(mrlang::Complex<F> aa, mrlang::Complex<F> bb, mrlang::Complex<F> ab,
                             mrlang::Complex<F> cross, F keep, Number *r) {
    r[0] = aa.re - bb.re, r[1] = aa.im + bb.im, r[2] = -2.0f * ab.re;
    r[3] = bb.im - aa.im, r[4] = aa.re + bb.re, r[5] = 2.0f * ab.im;
    r[6] = 2.0f * cross.re, r[7] = -2.0f * cross.im, r[8] = keep;
  }

  /// `held` is the part of the magnetization at rest that recovers: one, or
  /// zero for a part of M that only decays.
  MRLANG_HD void advance(const Step &by, float held, State<F, D> &s) const {
    if (by.spoils) {
      MRLANG_UNROLL
      for (int d = 0; d <= D; ++d)
        s.m[d][X] = s.m[d][Y] = F{};
    }
    if (by.waits) {
      MRLANG_UNROLL
      for (int d = D; d >= 0; --d) {
        F x = s.m[d][X], y = s.m[d][Y], z = s.m[d][Z] - (d ? 0.0f : held);
        if (d && p.wrt[d - 1] == T1)
          z = z + by.by_t1 * (s.m[0][Z] - held);
        if (d && p.wrt[d - 1] == T2)
          x = x + by.by_t2 * s.m[0][X], y = y + by.by_t2 * s.m[0][Y];
        s.m[d][X] = by.e2 * x, s.m[d][Y] = by.e2 * y, s.m[d][Z] = by.e1 * z + (d ? 0.0f : held);
      }
    }
    if (by.turns) {
      MRLANG_UNROLL
      for (int d = 0; d <= D; ++d) {
        const F x = s.m[d][X], y = s.m[d][Y];
        s.m[d][X] = by.c * x - by.s * y, s.m[d][Y] = by.c * y + by.s * x;
        if (d && p.wrt[d - 1] == B0) // i times the magnetization, that has turned
          s.m[d][X] = s.m[d][X] - by.by_b0 * s.m[0][Y], s.m[d][Y] = s.m[d][Y] + by.by_b0 * s.m[0][X];
      }
    }
    MRLANG_UNROLL
    for (int d = D; d >= 0; --d) {
      if (by.fixed) {
        s.m[d][Z] = by.z * s.m[d][Z];
        if (d && p.wrt[d - 1] == EFFICIENCY)
          s.m[d][Z] = s.m[d][Z] + by.by_efficiency * s.m[0][Z];
        continue;
      }
      const F x = s.m[d][X], y = s.m[d][Y], z = s.m[d][Z];
      MRLANG_UNROLL
      for (int a = 0; a < AXES; ++a)
        s.m[d][a] = by.r[3 * a] * x + by.r[3 * a + 1] * y + by.r[3 * a + 2] * z;
      if constexpr (MAPPED)
        if (d && p.wrt[d - 1] == B1) {
          MRLANG_UNROLL
          for (int a = 0; a < AXES; ++a)
            s.m[d][a] = s.m[d][a] + by.by_b1[3 * a] * s.m[0][X] + by.by_b1[3 * a + 1] * s.m[0][Y] +
                        by.by_b1[3 * a + 2] * s.m[0][Z];
        }
    }
  }

  /// The samples after row i of each of N states: put(j, state, x and y).
  template <int N, class Put>
  MRLANG_HD void samples(const State<F, D> (&of)[N], int64_t i, Put put) const {
    for (int64_t j = p.row_ints[i * p.row_width + 4]; j < p.row_ints[i * p.row_width + 2]; ++j) {
      const float t = p.sample_times[j * p.time_width];
      const float wound = p.lapses ? p.sample_times[j * p.time_width + 1] : t;
      F c = mrlang::exp_(-(rate[1] * t)), s = F{};
      if (p.tissue[B0]) {
        const F e = c;
        turned(wound, c, s);
        c = e * c, s = e * s;
      }
      MRLANG_UNROLL
      for (int n = 0; n < N; ++n) {
        F to[1 + D][2];
        MRLANG_UNROLL
        for (int d = 0; d <= D; ++d) {
          F x = of[n].m[d][X], y = of[n].m[d][Y];
          if (d && p.wrt[d - 1] == T2)
            x = x - by[1] * t * of[n].m[0][X], y = y - by[1] * t * of[n].m[0][Y];
          if (d && p.wrt[d - 1] == B0) // -2 pi i t
            x = x + TURN * wound * of[n].m[0][Y], y = y - TURN * wound * of[n].m[0][X];
          to[d][0] = c * x - s * y, to[d][1] = c * y + s * x;
        }
        put(j, n, to);
      }
    }
  }

  /// One position, of a train with up to SAMPLES samples in a period.  The
  /// matrices are indexed by constants only, so that a card keeps them in
  /// registers.
  template <int SAMPLES, class Put> MRLANG_HD void run(const float *at, Put put) const {
    State<F, D> s[1] = {};
    s[0].m[0][Z] = F{} + 1.0f;
    Step step;
    const auto singly = [&](int64_t j, int, const F(&read)[1 + D][2]) { put(j, read); };
    for (int64_t i = 0; i < p.start; ++i) {
      read(i, at, step), advance(step, 1.0f, s[0]);
      samples(s, i, singly);
    }
    // What the axes, and what recovers from none, become in a period.
    F map[AXES + 1][1 + D][AXES], seen[SAMPLES][AXES + 1][1 + D][2] = {};
    {
      const int64_t first = p.row_ints[p.start * p.row_width + 4];
      State<F, D> unit[AXES + 1] = {};
      MRLANG_UNROLL
      for (int axis = 0; axis < AXES; ++axis)
        unit[axis].m[0][axis] = F{} + 1.0f;
      for (int64_t i = p.start; i < p.start + p.period; ++i) {
        read(i, at, step);
        MRLANG_UNROLL
        for (int axis = 0; axis <= AXES; ++axis)
          advance(step, axis < AXES ? 0.0f : 1.0f, unit[axis]);
        samples(unit, i, [&](int64_t j, int axis, const F(&read)[1 + D][2]) {
          MRLANG_UNROLL
          for (int k = 0; k < SAMPLES; ++k)
            if (k == j - first)
              copy(read, seen[k][axis]);
        });
      }
      MRLANG_UNROLL
      for (int axis = 0; axis <= AXES; ++axis)
        copy(unit[axis].m, map[axis]);
    }
    int64_t j = p.row_ints[p.start * p.row_width + 4];
    for (int64_t n = 0; n < p.repeats; ++n, j += p.sampled) {
      MRLANG_UNROLL
      for (int k = 0; k < SAMPLES; ++k)
        if (k < p.sampled) {
          F read[1 + D][2];
          apply(seen[k], s[0], read);
          put(j + k, read);
        }
      F next[1 + D][AXES];
      apply(map, s[0], next);
      copy(next, s[0].m);
    }
    for (int64_t i = p.start + p.period * p.repeats; i < p.rows; ++i) {
      read(i, at, step), advance(step, 1.0f, s[0]);
      samples(s, i, singly);
    }
  }

  template <int A> MRLANG_HD static void copy(const F (&from)[1 + D][A], F (&to)[1 + D][A]) {
    MRLANG_UNROLL
    for (int d = 0; d <= D; ++d)
      MRLANG_UNROLL
    for (int a = 0; a < A; ++a)
      to[d][a] = from[d][a];
  }

  template <int A>
  MRLANG_HD static void apply(const F (&map)[AXES + 1][1 + D][A], const State<F, D> &s, F (&to)[1 + D][A]) {
    MRLANG_UNROLL
    for (int d = 0; d <= D; ++d)
      MRLANG_UNROLL
    for (int a = 0; a < A; ++a) {
      F sum = map[AXES][d][a];
      MRLANG_UNROLL
      for (int b = 0; b < AXES; ++b) {
        sum = sum + map[b][0][a] * s.m[d][b];
        if (d)
          sum = sum + map[b][d][a] * s.m[0][b];
      }
      to[d][a] = sum;
    }
  }
};

/// body.run<D, SAMPLES, MAPPED>() for the numbers of a problem, or false.
template <int D = 0, class Body> bool dispatch(const Problem &p, Body body) {
  if constexpr (D > 3) {
    return false;
  } else {
    if (p.derivatives != D)
      return dispatch<D + 1>(p, body);
    if (p.sampled < 1 || p.sampled > 4)
      return false;
    if (p.tissue[B1])
      p.sampled > 2 ? body.template run<D, 4, true>() : body.template run<D, 2, true>();
    else
      p.sampled > 2 ? body.template run<D, 4, false>() : body.template run<D, 2, false>();
    return true;
  }
}

/// Where a position's rotations are, or its tables.
MRLANG_HD const float *of_position(const Problem &p, int64_t position) {
  return p.tissue[B1] ? p.profile + position * p.shapes * p.knots * 8
                      : p.rotations + position * p.rows * 9;
}

} // namespace mrlang_repeats

#endif
