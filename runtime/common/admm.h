// ADMM for small real problems on one CPU thread, without PyTorch: what a
// waveform design solves thousands of times in a row.  For images, use the
// solver of ../solvers.h.
//
//   minimize f(x)  subject to  A_k x in C_k
//
// by the alternating direction method of multipliers with projections (Boyd
// et al. 2011; the steps and their order are those of BART's src/iter/admm.c,
// with the relaxation of its section 3.4.3).  The caller has the parts that
// depend on the problem:
//
//   solve()     the step in x: least squares for f and all |A_k x - z_k + u_k|^2,
//               equalities included if there are any
//   split k     size, the arrays z and u, and
//     at(i)         entry i of A_k x
//     over(i, a)    by how much `a` lies outside of C_k, in the caller's measure
//     project(i, v) the nearest entry inside
//   stop(it, worst)  true to end, given the largest over() of iteration `it`

#ifndef MRLANG_COMMON_ADMM_H
#define MRLANG_COMMON_ADMM_H

#include <algorithm>
#include <cstdint>

namespace mrlang {

/// Each split's step: z = project(relaxed + u);  u += relaxed - z.
template <class Real, class Split> void admm_split(Split &s, Real relaxation, Real *worst) {
  for (int64_t i = 0; i < s.size; ++i) {
    const Real a = s.at(i);
    *worst = std::max(*worst, s.over(i, a));
    const Real relaxed = relaxation * a + (Real(1) - relaxation) * s.z[i];
    s.z[i] = s.project(i, relaxed + s.u[i]);
    s.u[i] += relaxed - s.z[i];
  }
}

/// Returns the number of iterations done.  A later call with the same arrays goes on from where this one ended.
template <class Real, class Solve, class Stop, class... Splits>
int64_t admm(Solve solve, Stop stop, Real relaxation, int64_t iterations, Splits &&...splits) {
  for (int64_t it = 1; it <= iterations; ++it) {
    solve();
    Real worst = 0;
    (admm_split(splits, relaxation, &worst), ...);
    if (stop(it, worst))
      return it;
  }
  return iterations;
}

} // namespace mrlang

#endif
