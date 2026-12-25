// A balanced train whose pulses repeat: the magnetization at each position across
// the slice, with one matrix for a whole period of the train.
//
// With one order a period takes the magnetization M to A M + c, whatever pulses,
// parts of pulses and waits it is made of, and its samples are linear in M as
// well.  A and c are made once per voxel and position, and applied as often as
// the period repeats.  BART does so with `--sim STM` (src/simu/simulation.c,
// create_sim_matrix and apply_sim_matrix), there by a matrix exponential; here
// they are the simulation itself, run on the axes.  With them go their
// derivatives by T1 and T2:  (A M)' = A M' + A' M.
//
// The tables are those of mri.epg (src/mrlang/_epg.py) for shaped pulses, read as
// epg_adjoint.h does.

#ifndef MRLANG_REPEATS_H
#define MRLANG_REPEATS_H

#include "common/numbers.h"

#ifdef __CUDACC__
#define MRLANG_UNROLL _Pragma("unroll")
#else
#define MRLANG_UNROLL
#endif

namespace mrlang_repeats {

using cx = mrlang::Complex<float>;

enum : int32_t { FIXED = 4, SPOIL = 16 };
enum { X, Y, Z, AXES };

/// Mirrors _repeats._Problem in Python.
struct Problem {
  const int32_t *row_ints;     // (rows, row_width): flags, shifts, end, keep, first, shape
  const float *row_values;     // (rows, value_width): dt, flip, c, ...
  const int32_t *sample_ints;  // (samples, 3): flags, shifts, output
  const float *sample_times;   // (samples, time_width)
  const float *factors;        // (samples, columns, 2)
  const float *rotations;      // (positions, rows, 9): of M, for the rows before `resumes`
  const float *T1, *T2;        // (voxels), in ms
  const cx *amplitude;         // (voxels), or null
  const float *chain;          // (derivatives, voxels)
  cx *signal, *jacobian;       // (outputs, voxels), (outputs, derivatives, voxels)
  int64_t signal_row, jacobian_row, jacobian_column; // strides
  int64_t rows, samples, columns, outputs, positions, voxels;
  int64_t start, period, repeats; // rows [start, start + period) come `repeats` times
  int32_t row_width, value_width, time_width;
  int32_t projected;           // outputs are columns, not samples
  int32_t wrt[2], derivatives; // 0 is T1, 1 is T2
  int32_t sampled;             // samples in a period, 1 to 4
};

/// The magnetization, or what a unit of it becomes, with its derivatives.
template <class F, int D> struct State {
  F m[1 + D][AXES];
};

template <class F, int D> struct Voxel {
  const Problem &p;
  F rate[2], by[2]; // 1 / T in 1/s, and its derivative by T

  MRLANG_HD Voxel(const Problem &p, F t1, F t2) : p(p) {
    rate[0] = 1000.0f / t1, rate[1] = 1000.0f / t2;
    by[0] = -rate[0] / t1, by[1] = -rate[1] / t2;
  }

  /// `held` is the part of the magnetization at rest that recovers: one, or
  /// zero for a part of M that only decays.
  MRLANG_HD void row(State<F, D> &s, int64_t i, const float *turn, float held) const {
    const int32_t *ints = p.row_ints + i * p.row_width;
    const float *values = p.row_values + i * p.value_width;
    if ((ints[0] & SPOIL) || ints[1])
      for (int d = 0; d <= D; ++d)
        s.m[d][X] = s.m[d][Y] = F{};
    const float dt = values[0];
    if (dt > 0) {
      const F e1 = mrlang::exp_(-(rate[0] * dt)), e2 = mrlang::exp_(-(rate[1] * dt));
      for (int d = 1; d <= D; ++d) {
        const int by_t2 = p.wrt[d - 1];
        const F slope = -(by[by_t2] * dt);
        for (int a = X; a <= Y; ++a)
          s.m[d][a] = e2 * (by_t2 ? s.m[d][a] + slope * s.m[0][a] : s.m[d][a]);
        s.m[d][Z] = e1 * (by_t2 ? s.m[d][Z] : s.m[d][Z] + slope * (s.m[0][Z] - held));
      }
      s.m[0][X] = e2 * s.m[0][X], s.m[0][Y] = e2 * s.m[0][Y];
      s.m[0][Z] = held + e1 * (s.m[0][Z] - held);
    }
    for (int d = 0; d <= D; ++d) {
      if (ints[0] & FIXED) {
        s.m[d][Z] = values[2] * s.m[d][Z];
        continue;
      }
      const F x = s.m[d][X], y = s.m[d][Y], z = s.m[d][Z];
      for (int a = 0; a < AXES; ++a)
        s.m[d][a] = turn[3 * a] * x + turn[3 * a + 1] * y + turn[3 * a + 2] * z;
    }
  }

  /// What sample j reads of the state after its row: x and y, decayed.
  MRLANG_HD void sample(const State<F, D> &s, int64_t j, F (&to)[1 + D][2]) const {
    const float t = p.sample_times[j * p.time_width];
    const F e = mrlang::exp_(-(rate[1] * t));
    for (int d = 0; d <= D; ++d)
      for (int a = X; a <= Y; ++a) {
        F v = s.m[d][a];
        if (d && p.wrt[d - 1])
          v = v - by[1] * t * s.m[0][a];
        to[d][a] = e * v;
      }
  }

  /// The samples after row i, each given to put(j, values).
  template <class Put> MRLANG_HD void samples(const State<F, D> &s, int64_t i, Put put) const {
    F read[1 + D][2];
    for (int64_t j = p.row_ints[i * p.row_width + 4]; j < p.row_ints[i * p.row_width + 2]; ++j) {
      sample(s, j, read);
      put(j, read);
    }
  }

  /// One position, of a train with SAMPLES samples in a period.  The matrices
  /// are indexed by constants only, so that a card keeps them in registers.
  template <int SAMPLES, class Put> MRLANG_HD void run(const float *turns, Put put) const {
    State<F, D> s{};
    s.m[0][Z] = F{} + 1.0f;
    for (int64_t i = 0; i < p.start; ++i) {
      row(s, i, turns + 9 * i, 1.0f);
      samples(s, i, put);
    }
    // What the axes, and what recovers from none, become in a period.
    F map[AXES + 1][1 + D][AXES], seen[SAMPLES][AXES + 1][1 + D][2];
    const int64_t first = p.row_ints[p.start * p.row_width + 4];
    MRLANG_UNROLL
    for (int axis = 0; axis <= AXES; ++axis) {
      State<F, D> unit{};
      if (axis < AXES)
        unit.m[0][axis] = F{} + 1.0f;
      for (int64_t i = p.start; i < p.start + p.period; ++i) {
        row(unit, i, turns + 9 * i, axis < AXES ? 0.0f : 1.0f);
        samples(unit, i, [&](int64_t j, const F(&read)[1 + D][2]) {
          MRLANG_UNROLL
          for (int k = 0; k < SAMPLES; ++k)
            if (k == j - first)
              copy(read, seen[k][axis]);
        });
      }
      copy(unit.m, map[axis]);
    }
    for (int64_t n = 0; n < p.repeats; ++n) {
      MRLANG_UNROLL
      for (int k = 0; k < SAMPLES; ++k) {
        F read[1 + D][2];
        apply(seen[k], s, read);
        put(first + n * SAMPLES + k, read);
      }
      F next[1 + D][AXES];
      apply(map, s, next);
      copy(next, s.m);
    }
    for (int64_t i = p.start + p.period * p.repeats; i < p.rows; ++i) {
      row(s, i, turns + 9 * i, 1.0f);
      samples(s, i, put);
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

/// body.run<D, SAMPLES>() for the numbers of a problem, or false.
template <int SAMPLES = 1, class Body> bool dispatch(const Problem &p, Body body) {
  if constexpr (SAMPLES > 4) {
    return false;
  } else {
    if (p.sampled != SAMPLES)
      return dispatch<SAMPLES + 1>(p, body);
    p.derivatives == 0   ? body.template run<0, SAMPLES>()
    : p.derivatives == 1 ? body.template run<1, SAMPLES>()
                         : body.template run<2, SAMPLES>();
    return true;
  }
}

} // namespace mrlang_repeats

#endif
