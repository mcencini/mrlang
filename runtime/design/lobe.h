// The shortest gradient lobe with given moments, under limits on its
// amplitude, its slew and a nerve model.
//
// The problem is the one of GrOpt (Loecher, Middione, Ennis, "A gradient
// optimization toolbox for general purpose time-optimal MRI gradient waveform
// design", Magn Reson Med 84:3234, 2020): for a number of samples, find any
// waveform that meets every constraint, each a bound on a linear map of the
// waveform, by the alternating direction method of multipliers with
// projections; the shortest lobe is the smallest number of samples for which
// one is found.  This is written from the paper.  GrOpt's code is GPL and was
// not read.
//
// What is ours: the moments are met exactly at every step (they are an
// equality inside the least-squares step, not a constraint with a tolerance),
// which leaves a tridiagonal system and a correction of rank three; the
// nerve model is held as the sweep holds it (sweep.h, from pypulseqpp's
// shaped_mag.cpp), by lowering the slew limit before every sample whose
// response is over the target.

#ifndef MRLANG_DESIGN_LOBE_H
#define MRLANG_DESIGN_LOBE_H

#include "../common/admm.h"
#include "pns.h"
#include "sweep.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mrlang_design {

/// What a lobe is asked to be.
struct Lobe {
  double dt = 10e-6;     ///< raster, s
  double max_grad = 0.0; ///< T/m
  double max_slew = 0.0; ///< T/m/s
  double start = 0.0;    ///< amplitude before the lobe, T/m
  double end = 0.0;      ///< amplitude after it, T/m
  bool has[3] = {};      ///< which of the moments of order 0, 1, 2 are set
  double moment[3] = {}; ///< their values, T/m s^(order + 1)
  bool from_end = false; ///< time counted from the lobe's end, not its start
  const NerveModel *model = nullptr;
  int axis = -1;           ///< the scanner axis the lobe is played on; -1: any
  double pns_target = 0.9; ///< nerve response to stay under, as a fraction
  double slew_floor = 0.25;
  double slew_window = 1e-3; ///< s before a sample over target that are slowed
  double slew_ease = 0.2e-3;
  int rounds = 8;           ///< solves per duration while the nerve model is held
  int iterations = 4000;    ///< steps before a duration is given up
  int64_t longest = 200000; ///< samples
};

namespace lobe {

/// How far inside its limits a waveform is asked to be, so that one that is
/// within TOLERANCE of them is within the limits themselves.
constexpr double TOLERANCE = 1e-6;
constexpr double RELAXATION = 1.7;

/// Whether a waveform of `n` samples exists; its samples in units of the
/// gradient limit are left in `x`.  The unknowns are the samples; z1 is the
/// waveform and z2 its steps, each kept in its box, and u1, u2 the scaled
/// multipliers.  The slew limit may differ from step to step.
class Feasibility {
public:
  Feasibility(const Lobe &lobe, int64_t n)
      : x(static_cast<size_t>(n), 0.0), lobe_(lobe), n_(static_cast<size_t>(n)), reach_(n_ + 1),
        fixed_(n_ + 1, 0.0), z1_(n_, 0.0), u1_(n_, 0.0), z2_(n_ + 1, 0.0), u2_(n_ + 1, 0.0),
        rhs_(n_), upper_(n_), pivot_(n_) {
    const double shrink = 1.0 - 2.0 * TOLERANCE;
    grad_ = lobe.max_grad * shrink;
    step_ = lobe.max_slew * shrink * lobe.dt / grad_;
    std::fill(reach_.begin(), reach_.end(), step_);
    fixed_[0] = -lobe.start / grad_;
    fixed_[n_] = lobe.end / grad_;
    // Steps and samples weigh alike when a step is measured by its limit.
    weight_ = 1.0 / (step_ * step_);
    // I + weight D^T D is tridiagonal with a constant diagonal: factor once.
    const double diagonal = 1.0 + 2.0 * weight_, off = -weight_;
    pivot_[0] = diagonal;
    for (size_t i = 1; i < n_; ++i) {
      upper_[i - 1] = off / pivot_[i - 1];
      pivot_[i] = diagonal - off * upper_[i - 1];
    }
    for (int order = 0; order < 3; ++order) {
      if (!lobe.has[order])
        continue;
      std::vector<double> row(n_);
      double norm = 0.0;
      for (size_t i = 0; i < n_; ++i) {
        const double t =
            (static_cast<double>(i) + 0.5 - (lobe.from_end ? static_cast<double>(n_) : 0.0)) *
            lobe.dt;
        row[i] = std::pow(t, order) * lobe.dt * grad_;
        norm += row[i] * row[i];
      }
      norm = std::sqrt(norm);
      for (double &v : row)
        v /= norm;
      rows_.push_back(row);
      wanted_.push_back(lobe.moment[order] / norm);
    }
    // The moments as an equality of the least-squares step: H^-1 M^T and the
    // inverse of M H^-1 M^T.
    const size_t k = rows_.size();
    solved_rows_ = rows_;
    for (auto &row : solved_rows_)
      solve(row.data());
    double s[3][3] = {};
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b)
        for (size_t i = 0; i < n_; ++i)
          s[a][b] += rows_[a][i] * solved_rows_[b][i];
    independent_ = invert(s, k);
  }

  /// False where the moments asked for cannot be told apart at this length.
  bool independent() const { return independent_; }

  /// Limits the step into sample `i` (and out of the last, `i` = n).
  std::vector<double> &reach() { return reach_; }
  double step() const { return step_; }
  double grad() const { return grad_; }

  /// Runs until a waveform within every limit is found (true), or until the
  /// distance to one stops shrinking or `iterations` steps are done (false).
  /// A later call goes on from where the last one stopped.
  bool run(int64_t *iterations) {
    if (!independent_)
      return false;
    double best = 1e300, before = 1e300;
    bool found = false;
    // x: the least-squares step, with the moments exact.
    const auto least_squares = [&] {
      ++*iterations;
      for (size_t i = 0; i < n_; ++i)
        rhs_[i] =
            z1_[i] - u1_[i] +
            weight_ * ((z2_[i] - u2_[i] - fixed_[i]) - (z2_[i + 1] - u2_[i + 1] - fixed_[i + 1]));
      solve(rhs_.data());
      const size_t k = rows_.size();
      double miss[3] = {}, lambda[3] = {};
      for (size_t a = 0; a < k; ++a) {
        for (size_t i = 0; i < n_; ++i)
          miss[a] += rows_[a][i] * rhs_[i];
        miss[a] -= wanted_[a];
      }
      for (size_t a = 0; a < k; ++a)
        for (size_t b = 0; b < k; ++b)
          lambda[a] += inverse_[a][b] * miss[b];
      for (size_t a = 0; a < k; ++a)
        for (size_t i = 0; i < n_; ++i)
          rhs_[i] -= solved_rows_[a][i] * lambda[a];
      x.swap(rhs_);
    };
    const auto settled = [&](int64_t it, double worst) {
      if (worst < TOLERANCE)
        return found = true;
      // Where no waveform exists the distance settles above zero.
      best = std::min(best, worst);
      if (it % 200 == 0) {
        if (it >= 600 && best > 0.98 * before)
          return true;
        before = best;
      }
      return false;
    };
    mrlang::admm(least_squares, settled, RELAXATION, lobe_.iterations, Steps{*this},
                 Samples{*this});
    return found;
  }

  std::vector<double> x;

private:
  /// The waveform's steps, each within the slew limit.
  struct Steps {
    const Feasibility &p;
    double *z, *u;
    int64_t size;
    explicit Steps(Feasibility &f)
        : p(f), z(f.z2_.data()), u(f.u2_.data()), size(static_cast<int64_t>(f.n_) + 1) {}
    double at(int64_t i) const {
      return (i + 1 < size ? p.x[i] : 0.0) - (i ? p.x[i - 1] : 0.0) + p.fixed_[i];
    }
    double over(int64_t i, double a) const { return (std::fabs(a) - p.reach_[i]) / p.reach_[i]; }
    double project(int64_t i, double v) const {
      return std::min(std::max(v, -p.reach_[i]), p.reach_[i]);
    }
  };
  /// Its samples, each within the gradient limit.
  struct Samples {
    const Feasibility &p;
    double *z, *u;
    int64_t size;
    explicit Samples(Feasibility &f)
        : p(f), z(f.z1_.data()), u(f.u1_.data()), size(static_cast<int64_t>(f.n_)) {}
    double at(int64_t i) const { return p.x[i]; }
    double over(int64_t, double a) const { return std::fabs(a) - 1.0; }
    double project(int64_t, double v) const { return std::min(std::max(v, -1.0), 1.0); }
  };

  /// Solves (I + weight D^T D) y = b in place.
  void solve(double *b) const {
    const double off = -weight_;
    b[0] /= pivot_[0];
    for (size_t i = 1; i < n_; ++i)
      b[i] = (b[i] - off * b[i - 1]) / pivot_[i];
    for (size_t i = n_ - 1; i-- > 0;)
      b[i] -= upper_[i] * b[i + 1];
  }

  /// Inverts the leading k x k part of a symmetric positive matrix into
  /// inverse_; false where it is singular to working precision.
  bool invert(double s[3][3], size_t k) {
    double a[3][6] = {};
    for (size_t i = 0; i < k; ++i) {
      for (size_t j = 0; j < k; ++j)
        a[i][j] = s[i][j];
      a[i][k + i] = 1.0;
    }
    for (size_t c = 0; c < k; ++c) {
      size_t p = c;
      for (size_t r = c + 1; r < k; ++r)
        if (std::fabs(a[r][c]) > std::fabs(a[p][c]))
          p = r;
      if (!(std::fabs(a[p][c]) > 1e-13 * std::fabs(s[c][c])))
        return false;
      for (size_t j = 0; j < 2 * k; ++j)
        std::swap(a[c][j], a[p][j]);
      for (size_t r = 0; r < k; ++r) {
        if (r == c)
          continue;
        const double f = a[r][c] / a[c][c];
        for (size_t j = 0; j < 2 * k; ++j)
          a[r][j] -= f * a[c][j];
      }
    }
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j)
        inverse_[i][j] = a[i][k + j] / a[i][i];
    return true;
  }

  const Lobe &lobe_;
  size_t n_;
  double grad_ = 0.0, step_ = 0.0, weight_ = 0.0;
  std::vector<double> reach_, fixed_, z1_, u1_, z2_, u2_, rhs_, upper_, pivot_;
  std::vector<std::vector<double>> rows_, solved_rows_;
  std::vector<double> wanted_;
  double inverse_[3][3] = {};
  bool independent_ = true;
};

/// The largest nerve response of a waveform on one axis that is at `start`
/// and at rest before its first sample, per sample into `r`.
template <class Model>
void respond_into(const Model &m, const std::vector<double> &g, double start, double dt,
                  std::vector<double> *r) {
  double state[Model::STATES] = {}, nodes[Chronaxie::STATES] = {};
  double previous = start;
  for (size_t i = 0; i < g.size(); ++i) {
    const double slew = (g[i] - previous) / dt;
    previous = g[i];
    (*r)[i] = std::max((*r)[i], respond(m, state, slew, nodes));
  }
}

/// Nerve response per sample: on the lobe's axis, or the largest of the three
/// where it may be played on any.
inline std::vector<double> nerve_response(const Lobe &lobe, const std::vector<double> &g) {
  std::vector<double> r(g.size(), 0.0);
  lobe.model->axes(lobe.dt, [&](int axis, const auto &m) {
    if (lobe.axis < 0 || lobe.axis == axis)
      respond_into(m, g, lobe.start, lobe.dt, &r);
  });
  return r;
}

/// A waveform of `n` samples that meets the lobe, in T/m, or false.  With a
/// nerve model the slew limit is lowered over the window before every sample
/// whose response is over the target, by the ratio it is over by, and eased
/// (sweep.h, lower_slew_for_nerve and ease), and the waveform found again.
inline bool at_length(const Lobe &lobe, int64_t n, std::vector<double> *g, int64_t *iterations) {
  Feasibility problem(lobe, n);
  const size_t count = static_cast<size_t>(n);
  const long window = std::max(1L, std::lround(lobe.slew_window / lobe.dt));
  const long width = std::max(1L, std::lround(lobe.slew_ease / lobe.dt));
  const double floor = lobe.slew_floor * problem.step();
  for (int round = 0; round < std::max(1, lobe.rounds); ++round) {
    if (!problem.run(iterations))
      return false;
    g->resize(count);
    for (size_t i = 0; i < count; ++i)
      (*g)[i] = problem.x[i] * problem.grad();
    if (!lobe.model)
      return true;
    const std::vector<double> r = nerve_response(lobe, *g);
    std::vector<double> factor(count, 1.0);
    bool over = false;
    for (size_t i = 0; i < count; ++i)
      if (r[i] > sweep::PNS_SLACK * lobe.pns_target) {
        over = true;
        const size_t from = i > static_cast<size_t>(window) ? i - window : 0;
        for (size_t j = from; j <= i; ++j)
          factor[j] = std::min(factor[j], lobe.pns_target / r[i]);
      }
    if (!over)
      return true;
    std::vector<double> &reach = problem.reach();
    std::vector<double> target(reach.begin(), reach.begin() + static_cast<std::ptrdiff_t>(count));
    for (size_t j = 0; j < count; ++j) {
      if (factor[j] >= 1.0)
        continue;
      const double played =
          std::fabs(problem.x[j] - (j ? problem.x[j - 1] : lobe.start / problem.grad()));
      target[j] = std::max(floor, std::min(target[j], std::max(played, floor)) * factor[j]);
    }
    const std::vector<double> eased = sweep::ease(target, width);
    for (size_t j = 0; j < count; ++j)
      reach[j] = std::min(reach[j], std::max(floor, eased[j]));
    reach[count] = std::min(reach[count], reach[count - 1]);
  }
  return false;
}

} // namespace lobe

/// The shortest waveform that meets `lobe`, in T/m: the smallest number of
/// samples for which one is found, by doubling and then halving the interval.
/// False where none is found up to the longest allowed.  `iterations` counts
/// the steps of all the durations tried.
///
/// "Found" is the solver's word.  A duration is given up when the solver
/// stops approaching a waveform, so the result can be a raster step or two
/// longer than the shortest there is; it is never over a limit.
inline bool shortest_lobe(const Lobe &lobe, std::vector<double> *g, int64_t *iterations) {
  *iterations = 0;
  g->clear();
  bool anything = lobe.start != 0.0 || lobe.end != 0.0;
  for (int order = 0; order < 3; ++order)
    anything = anything || (lobe.has[order] && lobe.moment[order] != 0.0);
  if (!anything)
    return true; // nothing to play
  std::vector<double> tried;
  int64_t short_of = 0, enough = 4;
  for (;;) {
    if (lobe::at_length(lobe, enough, &tried, iterations))
      break;
    short_of = enough;
    enough *= 2;
    if (enough > lobe.longest)
      return false;
  }
  *g = tried;
  while (enough - short_of > 1) {
    const int64_t middle = short_of + (enough - short_of) / 2;
    if (lobe::at_length(lobe, middle, &tried, iterations)) {
      enough = middle;
      *g = tried;
    } else {
      short_of = middle;
    }
  }
  return true;
}

} // namespace mrlang_design

#endif
