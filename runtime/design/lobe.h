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
// nerve model is held by cuts (cut_over_target: its response is convex, so
// its tangent where it is over the target is a bound every waveform under
// the target meets), or as the sweep holds it (sweep.h, from pypulseqpp's
// shaped_mag.cpp), by lowering the slew limit before every sample whose
// response is over the target; and lobes on several axes that end together
// are one problem, with the response of all axes together under the target
// (cut_block).
//
// Diffusion encoding (Lobe::b_value above zero) is the problem of CODE
// (Aliotta, Wu, Ennis, "Convex optimized diffusion encoding (CODE) gradient
// waveforms for minimum echo time and bulk motion-compensated
// diffusion-weighted MRI", Magn Reson Med 77:717, 2017): between the
// excitation and the readout of a spin echo, silent during the refocusing
// pulse and counted as inverted after it, with nulled moments, the waveform
// of the largest b-value is found for an echo time, and the shortest echo
// time that reaches the b-value asked for by halving.  Written from the
// paper.  What is ours is how the b-value is climbed.  It is a convex
// function, so its maximum is not a convex problem; CODE maximizes the
// integral of F instead, which is zero for any waveform whose first moment
// is nulled.  Here the solver is pulled along the slope of the b-value at
// its current waveform, renewed at every step (each pull is a linear
// objective, as in the convex-concave procedure).  Every limit is a box
// about zero and the moments are zero, so any iterate divided by how far it
// is outside is a waveform within every limit: a duration is accepted on a
// waveform that exists, not on the solver having converged.

#ifndef MRLANG_DESIGN_LOBE_H
#define MRLANG_DESIGN_LOBE_H

#include "../common/admm.h"
#include "pns.h"
#include "sweep.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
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
  /// Hold the nerve model by cuts (cut_over_target) and not by lowering the
  /// slew: shorter lobes, and more time to find them.
  bool cuts = false;
  int iterations = 4000;    ///< steps before a duration is given up
  int64_t longest = 200000; ///< samples
  /// Diffusion encoding, where `b_value` is above zero: the lobe starts
  /// `before` seconds after the centre of the excitation and ends `after`
  /// seconds before the echo; the refocusing pulse, of duration `refocus`,
  /// is centred half way to the echo.  The moments asked for must be zero.
  double b_value = 0.0; ///< s/m^2
  double before = 0.0, refocus = 0.0, after = 0.0;
  double gamma = 2.0 * 3.14159265358979323846 * 42.576e6; ///< rad/s/T
  /// Eddy currents nulled at the lobe's end: for each of these time
  /// constants (s), the lobe's steps weighted by exp(-(time left) / constant)
  /// sum to zero, the steps from `start` and to `end` included.  The
  /// constraint of EN-CODE (Aliotta, Moulin, Ennis, Magn Reson Med 79:663,
  /// 2018), which GrOpt's paper has too; from the papers.
  int eddies = 0;
  double eddy[3] = {};
  /// Moments over part of the lobe, which GrOpt's paper has: of the samples
  /// whose centres lie from `from` to `to` (s, on the lobe's time axis: from
  /// its start, or from its end and then negative where `from_end`), with
  /// time counted from `zero` on that axis.
  struct Part {
    double from = 0.0, to = 0.0, zero = 0.0;
    bool has[3] = {};
    double moment[3] = {};
  };
  int parts = 0;
  Part part[4];
};

namespace lobe {

/// How far inside its limits a waveform is asked to be, so that one that is
/// within TOLERANCE of them is within the limits themselves.
constexpr double TOLERANCE = 1e-6;
constexpr double RELAXATION = 1.7;
/// The most equalities of the least-squares step: three moments and three
/// eddy-current time constants, for each of three lobes solved together.
constexpr size_t ROWS = 18;
/// Cuts for a nerve model aim this far under the target, so that a waveform
/// that meets them to the solver's tolerance is under the target itself.
constexpr double CUT_AIM = 0.995;
/// How near its limits a waveform is brought while cuts are still added.
constexpr double COARSE = 1e-3;
/// Steps a waveform is given to come near its limits after cuts were added,
/// before the length is given up.
constexpr int64_t CUT_STEPS = 400;
/// Diffusion: the pull along the slope of the b-value, as a fraction of the
/// gradient limit per step, and the gain over 200 steps under which the
/// b-value counts as having stopped growing.
constexpr double PULL = 0.05;
constexpr double GROWTH = 1.002;

/// A dot product in four partial sums, which a compiler may take four at a
/// time without changing the result (the module is built without
/// reassociation, so that every instruction level gives the same lobe).
inline double dot(const double *a, const double *b, size_t n) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i)
    s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

/// Whether a waveform of `n` samples exists; its samples in units of the
/// gradient limit are left in `x`.  The unknowns are the samples; z1 is the
/// waveform and z2 its steps, each kept in its box, and u1, u2 the scaled
/// multipliers.  The slew limit may differ from step to step.
///
/// Several lobes of `n` samples each, on different axes, are one problem:
/// their samples follow one another in `x` with one silent sample between
/// two lobes, which keeps their steps apart, and each has its own moments.
/// Only cuts tie them together.  They share the raster and the limits of the
/// first.
class Feasibility {
public:
  Feasibility(const Lobe &lobe, int64_t n) : Feasibility(&lobe, 1, n) {}
  Feasibility(const Lobe *lobes, size_t count, int64_t n)
      : x(count * (static_cast<size_t>(n) + 1) - 1, 0.0), lobe_(lobes[0]),
        each_(static_cast<size_t>(n)), n_(x.size()), reach_(n_ + 1), fixed_(n_ + 1, 0.0),
        z1_(n_, 0.0), u1_(n_, 0.0), z2_(n_ + 1, 0.0), u2_(n_ + 1, 0.0), rhs_(n_), upper_(n_),
        pivot_(n_), link_(n_, 0.0), sign_(n_, 1.0), free_(n_, 1) {
    const Lobe &lobe = lobe_;
    if (lobe.b_value > 0.0)
      refocused();
    for (size_t a = 0; a + 1 < count; ++a)
      free_[at(a) + each_] = 0;
    masked_ = count > 1;
    const double shrink = 1.0 - 2.0 * TOLERANCE;
    grad_ = lobe.max_grad * shrink;
    step_ = lobe.max_slew * shrink * lobe.dt / grad_;
    std::fill(reach_.begin(), reach_.end(), step_);
    // (The step into a silent sample between two lobes is the last step of
    // the lobe before it, and the step out of it the first of the next.)
    for (size_t a = 0; a < count; ++a) {
      fixed_[at(a)] = -lobes[a].start / grad_;
      fixed_[at(a) + each_] = lobes[a].end / grad_;
    }
    // Steps and samples weigh alike when a step is measured by its limit.
    weight_ = 1.0 / (step_ * step_);
    // I + weight D^T D is tridiagonal: factor once.  A silent sample is
    // taken out of it, which leaves the stretches between them on their own.
    const double diagonal = 1.0 + 2.0 * weight_;
    for (size_t i = 1; i < n_; ++i)
      link_[i] = free_[i] && free_[i - 1] ? -weight_ : 0.0;
    pivot_[0] = free_[0] ? diagonal : 1.0;
    for (size_t i = 1; i < n_; ++i) {
      upper_[i - 1] = link_[i] / pivot_[i - 1];
      pivot_[i] = (free_[i] ? diagonal : 1.0) - link_[i] * upper_[i - 1];
    }
    for (size_t a = 0; a < count; ++a)
      rows_of(lobes[a], at(a));
    equalities();
    if (lobe.b_value > 0.0 && independent_)
      start_climb();
  }

  /// False where the moments asked for cannot be told apart at this length.
  bool independent() const { return independent_; }
  /// Where lobe `a` starts in `x`, and how many unknowns there are.
  size_t at(size_t a) const { return a * (each_ + 1); }
  size_t size() const { return n_; }

  /// Adds a cut: from now on the waveform also has row . x <= bound, with x
  /// in units of the gradient limit.  The solver goes on from where it is.
  void cut(std::vector<double> row, double bound) {
    double norm = 0.0;
    for (size_t i = 0; i < n_; ++i) {
      if (!free_[i])
        row[i] = 0.0;
      norm += row[i] * row[i];
    }
    norm = std::sqrt(norm);
    if (!(norm > 0.0))
      return;
    for (size_t i = 0; i < n_; ++i)
      row[i] /= norm;
    const double now = dot(row.data(), x.data(), n_);
    bound /= norm;
    // I + C H^-1 C^T grows by a row and a column, and so does its Cholesky
    // factor (lower, row after row): the new row is a forward substitution.
    std::vector<double> solved = row;
    tridiagonal(solved.data());
    const size_t k = cut_rows_.size();
    std::vector<double> last(k + 1);
    for (size_t a = 0; a < k; ++a) {
      double v = dot(cut_rows_[a].data(), solved.data(), n_);
      for (size_t j = 0; j < a; ++j)
        v -= cut_factor_[a][j] * last[j];
      last[a] = v / cut_factor_[a][a];
    }
    double own = 1.0 + dot(row.data(), solved.data(), n_);
    for (size_t j = 0; j < k; ++j)
      own -= last[j] * last[j];
    last[k] = std::sqrt(own);
    cut_factor_.push_back(std::move(last));
    cut_rows_.push_back(std::move(row));
    cut_solved_.push_back(std::move(solved));
    cut_bound_.push_back(bound);
    cut_z_.push_back(std::min(now, bound));
    cut_u_.push_back(0.0);
    cut_scratch_.assign(k + 1, 0.0);
  }
  /// After cuts were added: the equalities are solved for again.
  void cut_done() { equalities(); }
  size_t cuts() const { return cut_rows_.size(); }
  /// How close to its limits a waveform has to be for run() to end.
  void tolerance(double t) { tolerance_ = t; }

  /// Limits the step into sample `i` (and out of the last, `i` = n).
  std::vector<double> &reach() { return reach_; }
  double step() const { return step_; }
  double grad() const { return grad_; }

  /// Runs until a waveform within every limit is found (true), or until the
  /// distance to one stops shrinking or `iterations` steps are done (false).
  /// A later call goes on from where the last one stopped.
  bool run(int64_t *iterations, int64_t at_most = 0) {
    if (!independent_)
      return false;
    const int64_t budget = at_most > 0 ? std::min<int64_t>(at_most, lobe_.iterations)
                                       : static_cast<int64_t>(lobe_.iterations);
    double best = 1e300, before = 1e300, reached = 0.0, reached_before = 0.0;
    bool found = false;
    // x: the least-squares step, with the moments exact.
    const auto least_squares = [&] {
      ++*iterations;
      for (size_t i = 0; i < n_; ++i)
        rhs_[i] =
            z1_[i] - u1_[i] +
            weight_ * ((z2_[i] - u2_[i] - fixed_[i]) - (z2_[i + 1] - u2_[i + 1] - fixed_[i + 1]));
      for (size_t a = 0; a < cut_rows_.size(); ++a) {
        const double towards = cut_z_[a] - cut_u_[a];
        for (size_t i = 0; i < n_; ++i)
          rhs_[i] += cut_rows_[a][i] * towards;
      }
      if (lobe_.b_value > 0.0)
        for (size_t i = 0; i < n_; ++i)
          rhs_[i] = free_[i] ? rhs_[i] + pull_[i] : 0.0;
      else if (masked_)
        for (size_t i = 0; i < n_; ++i)
          rhs_[i] = free_[i] ? rhs_[i] : 0.0;
      solve(rhs_.data());
      const size_t k = rows_.size();
      double miss[ROWS] = {}, lambda[ROWS] = {};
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
      if (lobe_.b_value > 0.0) {
        // x over (1 + worst) is within every limit, with the moments still
        // zero: a waveform, whose b-value is that of x over (1 + worst)^2.
        const double inside = 1.0 / (1.0 + std::max(worst, 0.0));
        const double b = climb() * inside * inside;
        if (b >= lobe_.b_value) {
          const double scale = inside * std::sqrt(lobe_.b_value / b);
          for (double &v : x)
            v *= scale;
          return found = true;
        }
        reached = std::max(reached, b);
        if (it % 200 == 0) {
          if (it >= 600 && reached < GROWTH * reached_before)
            return true;
          reached_before = reached;
        }
        return false;
      }
      if (worst < tolerance_)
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
    mrlang::admm(least_squares, settled, RELAXATION, budget, Steps{*this},
                 Samples{*this}, Cuts{*this});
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

  /// The cuts, each a half-space.
  struct Cuts {
    const Feasibility &p;
    double *z, *u;
    int64_t size;
    explicit Cuts(Feasibility &f)
        : p(f), z(f.cut_z_.data()), u(f.cut_u_.data()),
          size(static_cast<int64_t>(f.cut_rows_.size())) {}
    double at(int64_t i) const {
      return dot(p.cut_rows_[static_cast<size_t>(i)].data(), p.x.data(), p.n_);
    }
    double over(int64_t i, double a) const {
      const double bound = p.cut_bound_[static_cast<size_t>(i)];
      return (a - bound) / std::max(std::fabs(bound), 1e-9);
    }
    double project(int64_t i, double v) const {
      return std::min(v, p.cut_bound_[static_cast<size_t>(i)]);
    }
  };

  /// The equalities of one lobe, whose `each_` samples start at `from`: its
  /// moments, then its nulled eddy currents.
  void rows_of(const Lobe &lobe, size_t from) {
    for (int order = 0; order < 3; ++order) {
      if (!lobe.has[order])
        continue;
      std::vector<double> row(n_, 0.0);
      double norm = 0.0;
      for (size_t i = 0; i < each_; ++i) {
        const double t =
            (static_cast<double>(i) + 0.5 - (lobe.from_end ? static_cast<double>(each_) : 0.0)) *
            lobe.dt;
        const size_t j = from + i;
        row[j] = free_[j] ? sign_[j] * std::pow(t, order) * lobe.dt * grad_ : 0.0;
        norm += row[j] * row[j];
      }
      norm = std::sqrt(norm);
      for (double &v : row)
        v /= norm;
      rows_.push_back(row);
      wanted_.push_back(lobe.moment[order] / norm);
      moments_ += from == 0 ? 1 : 0;
    }
    for (int e = 0; e < lobe.eddies; ++e) {
      // Step j, at the start of sample j, weighs exp(-(n - j) dt / constant):
      // sample i adds to step i and takes from step i + 1.
      const auto weight = [&](size_t j) {
        return std::exp(-static_cast<double>(each_ - j) * lobe.dt / lobe.eddy[e]);
      };
      std::vector<double> row(n_, 0.0);
      double norm = 0.0;
      for (size_t i = 0; i < each_; ++i) {
        const size_t j = from + i;
        row[j] = free_[j] ? weight(i) - weight(i + 1) : 0.0;
        norm += row[j] * row[j];
      }
      norm = std::sqrt(norm);
      for (double &v : row)
        v /= norm;
      rows_.push_back(row);
      wanted_.push_back((lobe.start * weight(0) - lobe.end * weight(each_)) / (grad_ * norm));
    }
    for (int w = 0; w < lobe.parts; ++w) {
      const Lobe::Part &part = lobe.part[w];
      const double shift = lobe.from_end ? static_cast<double>(each_) : 0.0;
      const double first = std::round(part.from / lobe.dt) + shift;
      const double last = std::round(part.to / lobe.dt) + shift;
      // A lobe too short to hold the part is no lobe.
      if (first < 0.0 || last > static_cast<double>(each_) || !(first < last)) {
        independent_ = false;
        continue;
      }
      for (int order = 0; order < 3; ++order) {
        if (!part.has[order])
          continue;
        if (rows_.size() == ROWS) {
          independent_ = false;
          break;
        }
        std::vector<double> row(n_, 0.0);
        double norm = 0.0;
        for (size_t i = static_cast<size_t>(first); i < static_cast<size_t>(last); ++i) {
          const double t = (static_cast<double>(i) + 0.5 - shift) * lobe.dt - part.zero;
          const size_t j = from + i;
          row[j] = free_[j] ? sign_[j] * std::pow(t, order) * lobe.dt * grad_ : 0.0;
          norm += row[j] * row[j];
        }
        norm = std::sqrt(norm);
        for (double &v : row)
          v /= norm;
        rows_.push_back(row);
        wanted_.push_back(part.moment[order] / norm);
      }
    }
  }

  /// The moments and nulled eddy currents as equalities of the least-squares
  /// step: H^-1 M^T and the inverse of M H^-1 M^T, H with the cuts in it.
  void equalities() {
    const size_t k = rows_.size();
    solved_rows_ = rows_;
    for (auto &row : solved_rows_)
      solve(row.data());
    double s[ROWS][ROWS] = {};
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b)
        for (size_t i = 0; i < n_; ++i)
          s[a][b] += rows_[a][i] * solved_rows_[b][i];
    independent_ = independent_ && invert(s, k);
  }

  /// Diffusion: which samples are silent (the refocusing pulse, centred half
  /// way to the echo) and which count as inverted (those after it).
  void refocused() {
    const double dt = lobe_.dt, slack = 1e-6 * dt;
    const double echo = lobe_.before + static_cast<double>(n_) * dt + lobe_.after;
    const double from = 0.5 * (echo - lobe_.refocus), to = 0.5 * (echo + lobe_.refocus);
    // The pulse must fit between the lobe's start and its end.
    independent_ = from >= lobe_.before - slack &&
                   to <= lobe_.before + static_cast<double>(n_) * dt + slack;
    size_t left = 0;
    for (size_t i = 0; i < n_; ++i) {
      const double start = lobe_.before + static_cast<double>(i) * dt;
      free_[i] = !(start + dt > from + slack && start < to - slack);
      sign_[i] = start + 0.5 * dt > 0.5 * echo ? -1.0 : 1.0;
      left += free_[i] ? 1 : 0;
    }
    independent_ = independent_ && left >= 4;
  }

  /// Diffusion: the first pull.  With the area nulled F ends at zero; with
  /// the first moment nulled too its integral is zero, and with the second
  /// its integral against time: F is orthogonal to the polynomials of lower
  /// degree than the number of moments, so it is pulled towards the Legendre
  /// polynomial of that degree over the lobe.
  void start_climb() {
    flow_.assign(n_, 0.0);
    slope_.assign(n_, 0.0);
    pull_.assign(n_, 0.0);
    const size_t degree = moments_ ? moments_ - 1 : 0;
    double tail = 0.0, peak = 0.0;
    for (size_t i = n_; i-- > 0;) {
      const double at = (2.0 * static_cast<double>(i) + 1.0) / static_cast<double>(n_) - 1.0;
      tail += degree == 0 ? 1.0 : degree == 1 ? at : 1.5 * at * at - 0.5;
      pull_[i] = free_[i] ? sign_[i] * tail : 0.0;
      peak = std::max(peak, std::fabs(pull_[i]));
    }
    for (double &v : pull_)
      v *= PULL / peak;
  }

  /// Diffusion: the b-value of x in s/m^2, and into pull_ its slope by every
  /// sample, scaled to PULL at its largest.  The waveform is constant over a
  /// sample, so F = integral of the waveform (inverted after the refocusing
  /// pulse) is linear over it and the integral of F^2 is exact.
  double climb() {
    double f = 0.0, sum = 0.0;
    for (size_t i = 0; i < n_; ++i) {
      const double last = f;
      f += sign_[i] * x[i];
      flow_[i] = f;
      sum += last * last + last * f + f * f;
    }
    double tail = 0.0, peak = 0.0;
    for (size_t i = n_; i-- > 0;) {
      // The slope of `sum` by F after sample i ...
      tail += (i ? flow_[i - 1] : 0.0) +
              (i + 1 < n_ ? 4.0 * flow_[i] + flow_[i + 1] : 2.0 * flow_[i]);
      // ... which every sample up to i adds to.
      slope_[i] = free_[i] ? sign_[i] * tail : 0.0;
      peak = std::max(peak, std::fabs(slope_[i]));
    }
    if (peak > 0.0)
      for (size_t i = 0; i < n_; ++i)
        pull_[i] = slope_[i] * (PULL / peak);
    const double unit = lobe_.gamma * grad_ * lobe_.dt;
    return unit * unit * lobe_.dt * sum / 3.0;
  }

  /// Solves (I + weight D^T D + C^T C) y = b in place, C the cuts: the
  /// tridiagonal part, then the cuts by the Woodbury identity.
  void solve(double *b) const {
    tridiagonal(b);
    const size_t k = cut_rows_.size();
    if (!k)
      return;
    std::vector<double> &t = cut_scratch_;
    for (size_t a = 0; a < k; ++a)
      t[a] = dot(cut_rows_[a].data(), b, n_);
    for (size_t a = 0; a < k; ++a) {
      for (size_t j = 0; j < a; ++j)
        t[a] -= cut_factor_[a][j] * t[j];
      t[a] /= cut_factor_[a][a];
    }
    for (size_t a = k; a-- > 0;) {
      for (size_t j = a + 1; j < k; ++j)
        t[a] -= cut_factor_[j][a] * t[j];
      t[a] /= cut_factor_[a][a];
    }
    for (size_t a = 0; a < k; ++a)
      for (size_t i = 0; i < n_; ++i)
        b[i] -= cut_solved_[a][i] * t[a];
  }

  /// Solves (I + weight D^T D) y = b in place.
  void tridiagonal(double *b) const {
    b[0] /= pivot_[0];
    for (size_t i = 1; i < n_; ++i)
      b[i] = (b[i] - link_[i] * b[i - 1]) / pivot_[i];
    for (size_t i = n_ - 1; i-- > 0;)
      b[i] -= upper_[i] * b[i + 1];
  }

  /// Inverts the leading k x k part of a symmetric positive matrix into
  /// inverse_; false where it is singular to working precision.
  bool invert(double s[ROWS][ROWS], size_t k) {
    double a[ROWS][2 * ROWS] = {};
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
  size_t each_, n_; ///< samples of one lobe, and of all with what is between
  bool masked_ = false;
  double grad_ = 0.0, step_ = 0.0, weight_ = 0.0, tolerance_ = TOLERANCE;
  std::vector<double> reach_, fixed_, z1_, u1_, z2_, u2_, rhs_, upper_, pivot_, link_, sign_;
  std::vector<char> free_;
  std::vector<double> flow_, slope_, pull_;
  std::vector<std::vector<double>> cut_rows_, cut_solved_, cut_factor_;
  std::vector<double> cut_bound_, cut_z_, cut_u_;
  mutable std::vector<double> cut_scratch_;
  std::vector<std::vector<double>> rows_, solved_rows_;
  std::vector<double> wanted_;
  double inverse_[ROWS][ROWS] = {};
  size_t moments_ = 0;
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

/// Cuts for the nerve model at a waveform `g` (T/m): for every stretch of
/// samples whose response is over the target, one cut at its highest sample,
/// for the axis that responds most there.  The response of a sample is a
/// convex function of the waveform (filters, magnitudes and sums with
/// positive weights), so it is nowhere under its tangent at `g`: asking the
/// tangent to stay under the target removes `g` and no waveform that passes.
/// The tangent's slope is the adjoint of pns.h.  Returns how many cuts were
/// added: none where `g` passes.
inline int cut_over_target(const Lobe &lobe, const std::vector<double> &g, Feasibility *problem) {
  const size_t n = g.size();
  const int64_t count = static_cast<int64_t>(n);
  const auto played = [&](int axis) { return lobe.axis < 0 || lobe.axis == axis; };
  std::vector<double> rested(n), r[3], worst(n, 0.0);
  std::vector<int> on(n, -1);
  for (size_t i = 0; i < n; ++i)
    rested[i] = g[i] - lobe.start;
  lobe.model->axes(lobe.dt, [&](int axis, const auto &m) {
    if (!played(axis))
      return;
    r[axis].resize(n);
    response(m, rested.data(), count, 1, 1.0 / lobe.dt, r[axis].data(), nullptr);
    for (size_t i = 0; i < n; ++i)
      if (r[axis][i] > worst[i]) {
        worst[i] = r[axis][i];
        on[i] = axis;
      }
  });
  std::vector<size_t> tops;
  for (size_t i = 0; i < n;) {
    if (!(worst[i] > lobe.pns_target)) {
      ++i;
      continue;
    }
    size_t top = i;
    for (; i < n && worst[i] > lobe.pns_target; ++i)
      if (worst[i] > worst[top])
        top = i;
    tops.push_back(top);
  }
  if (tops.empty())
    return 0;
  lobe.model->axes(lobe.dt, [&](int axis, const auto &m) {
    using Model = std::decay_t<decltype(m)>;
    std::vector<double> keep, weight(n, 0.0), slope(n);
    for (const size_t top : tops) {
      if (on[top] != axis)
        continue;
      if (keep.empty()) {
        keep.resize(n * static_cast<size_t>(kept<Model>()));
        response(m, rested.data(), count, 1, 1.0 / lobe.dt, nullptr, keep.data());
      }
      weight[top] = 1.0;
      pull(m, rested.data(), weight.data(), keep.data(), count, 1, 1.0 / lobe.dt, slope.data());
      weight[top] = 0.0;
      std::vector<double> row(n);
      for (size_t j = 0; j < n; ++j)
        row[j] = slope[j] * problem->grad();
      const double here = dot(slope.data(), g.data(), n);
      problem->cut(std::move(row), CUT_AIM * lobe.pns_target - worst[top] + here);
    }
  });
  problem->cut_done();
  return static_cast<int>(tops.size());
}

/// Cuts for `count` lobes of `n` samples played together, lobe `a` on the
/// axis `lobes[a].axis` with its samples at `g[a * n]` (T/m).  What is held
/// under the target is the root of the sum of the squared responses of the
/// axes, sample by sample, as mr.design.pns(...).norm(dim=-1) reads it.  That
/// is convex too (a norm of convex responses that are not negative), so the
/// tangent at `g` is a cut as in cut_over_target: the tangents of the axes,
/// each weighted by its share of the response at that sample.  One cut per
/// stretch over the target, at its highest sample.
inline int cut_block(const Lobe *lobes, size_t count, size_t n, const std::vector<double> &g,
                     Feasibility *problem) {
  const Lobe &shared = lobes[0];
  const int64_t samples = static_cast<int64_t>(n);
  std::vector<std::vector<double>> rested(count, std::vector<double>(n)),
      r(count, std::vector<double>(n, 0.0));
  for (size_t a = 0; a < count; ++a)
    for (size_t i = 0; i < n; ++i)
      rested[a][i] = g[a * n + i] - lobes[a].start;
  shared.model->axes(shared.dt, [&](int axis, const auto &m) {
    for (size_t a = 0; a < count; ++a)
      if (lobes[a].axis == axis)
        response(m, rested[a].data(), samples, 1, 1.0 / shared.dt, r[a].data(), nullptr);
  });
  std::vector<double> together(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (size_t a = 0; a < count; ++a)
      together[i] += r[a][i] * r[a][i];
    together[i] = std::sqrt(together[i]);
  }
  std::vector<size_t> tops;
  for (size_t i = 0; i < n;) {
    if (!(together[i] > shared.pns_target)) {
      ++i;
      continue;
    }
    size_t top = i;
    for (; i < n && together[i] > shared.pns_target; ++i)
      if (together[i] > together[top])
        top = i;
    tops.push_back(top);
  }
  if (tops.empty())
    return 0;
  std::vector<std::vector<double>> rows(tops.size(), std::vector<double>(problem->size(), 0.0));
  std::vector<double> here(tops.size(), 0.0);
  shared.model->axes(shared.dt, [&](int axis, const auto &m) {
    using Model = std::decay_t<decltype(m)>;
    std::vector<double> keep(n * static_cast<size_t>(kept<Model>())), weight(n, 0.0), slope(n);
    for (size_t a = 0; a < count; ++a) {
      if (lobes[a].axis != axis)
        continue;
      response(m, rested[a].data(), samples, 1, 1.0 / shared.dt, nullptr, keep.data());
      for (size_t t = 0; t < tops.size(); ++t) {
        const size_t top = tops[t];
        const double share = r[a][top] / together[top];
        if (!(share > 0.0))
          continue;
        weight[top] = 1.0;
        pull(m, rested[a].data(), weight.data(), keep.data(), samples, 1, 1.0 / shared.dt,
             slope.data());
        weight[top] = 0.0;
        double *const row = rows[t].data() + problem->at(a);
        for (size_t j = 0; j < n; ++j)
          row[j] = share * slope[j] * problem->grad();
        here[t] += share * dot(slope.data(), g.data() + a * n, n);
      }
    }
  });
  for (size_t t = 0; t < tops.size(); ++t)
    problem->cut(std::move(rows[t]), CUT_AIM * shared.pns_target - together[tops[t]] + here[t]);
  problem->cut_done();
  return static_cast<int>(tops.size());
}

/// Waveforms of `n` samples each that meet `count` lobes played together,
/// lobe after lobe in `g` (T/m), or false: each within its limits and with
/// its moments, and with a nerve model the response of all together under
/// the target (cut_block).
inline bool block_at_length(const Lobe *lobes, size_t count, int64_t n, std::vector<double> *g,
                            int64_t *iterations) {
  Feasibility problem(lobes, count, n);
  const size_t each = static_cast<size_t>(n);
  bool coarse = false;
  for (int round = 0; round < std::max(1, lobes[0].rounds); ++round) {
    if (!problem.run(iterations, coarse ? CUT_STEPS : 0))
      return false;
    g->resize(count * each);
    for (size_t a = 0; a < count; ++a)
      for (size_t i = 0; i < each; ++i)
        (*g)[a * each + i] = problem.x[problem.at(a) + i] * problem.grad();
    if (!lobes[0].model)
      return true;
    if (cut_block(lobes, count, each, *g, &problem)) {
      problem.tolerance(COARSE);
      coarse = true;
      continue;
    }
    if (!coarse)
      return true;
    problem.tolerance(TOLERANCE);
    coarse = false;
  }
  return false;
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
  bool coarse = false;
  for (int round = 0; round < std::max(1, lobe.rounds); ++round) {
    if (!problem.run(iterations, coarse ? CUT_STEPS : 0))
      return false;
    g->resize(count);
    for (size_t i = 0; i < count; ++i)
      (*g)[i] = problem.x[i] * problem.grad();
    if (!lobe.model)
      return true;
    if (lobe.cuts) {
      // While cuts are being added the waveform only has to be near its
      // limits; one that passes the model is then brought within them, and
      // read again.
      if (cut_over_target(lobe, *g, &problem)) {
        problem.tolerance(COARSE);
        coarse = true;
        continue;
      }
      // (A diffusion encoding is brought within its limits by its scaling.)
      if (!coarse || lobe.b_value > 0.0)
        return true;
      problem.tolerance(TOLERANCE);
      coarse = false;
      continue;
    }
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
  // (Nulled eddy currents alone ask for nothing: no waveform leaves none.)
  bool anything = lobe.start != 0.0 || lobe.end != 0.0 || lobe.b_value > 0.0;
  for (int order = 0; order < 3; ++order) {
    anything = anything || (lobe.has[order] && lobe.moment[order] != 0.0);
    for (int w = 0; w < lobe.parts; ++w)
      anything = anything || (lobe.part[w].has[order] && lobe.part[w].moment[order] != 0.0);
  }
  if (!anything)
    return true; // nothing to play
  std::vector<double> tried;
  int64_t short_of = 0, enough = 4;
  for (;;) {
    if (lobe::at_length(lobe, enough, &tried, iterations))
      break;
    short_of = enough;
    if (enough >= lobe.longest)
      return false;
    enough = std::min(2 * enough, lobe.longest);
  }
  *g = tried;
  // With cuts for a nerve model the length is found to within a hundredth:
  // the lengths next to the shortest are the costly ones.
  const auto close = [&] {
    return lobe.model && lobe.cuts ? std::max<int64_t>(1, enough / 128) : int64_t{1};
  };
  while (enough - short_of > close()) {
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

/// The shortest block of `count` lobes that end together, lobe after lobe in
/// `g` (T/m), `*length` samples each.  It is no shorter than the longest of
/// the lobes alone and without the nerve model, which is found to the
/// sample; where that block passes the model as it is, it is the answer.
/// Otherwise the block is no shorter than the longest of the lobes alone
/// under the model either, and the response of all together may ask for
/// more, which is looked for upward from there, by doubling what is added
/// and then halving.
inline bool shortest_block(const Lobe *lobes, size_t count, std::vector<double> *g,
                           int64_t *length, int64_t *iterations) {
  *iterations = 0;
  *length = 0;
  g->clear();
  const auto longest_alone = [&](bool held, int64_t *samples) {
    *samples = 0;
    for (size_t a = 0; a < count; ++a) {
      Lobe one = lobes[a];
      if (!held)
        one.model = nullptr;
      std::vector<double> alone;
      int64_t steps = 0;
      const bool found = shortest_lobe(one, &alone, &steps);
      *iterations += steps;
      if (!found)
        return false;
      *samples = std::max(*samples, static_cast<int64_t>(alone.size()));
    }
    return true;
  };
  int64_t enough = 0;
  if (!longest_alone(false, &enough))
    return false;
  if (enough == 0)
    return true; // nothing to play on any axis
  const int64_t longest = lobes[0].longest;
  std::vector<double> tried;
  int64_t short_of = enough - 1;
  // The block without the model, read by the model.
  std::vector<Lobe> bare(lobes, lobes + count);
  for (Lobe &one : bare)
    one.model = nullptr;
  if (!lobe::block_at_length(bare.data(), count, enough, &tried, iterations))
    return false;
  lobe::Feasibility unused(lobes, count, enough);
  if (lobes[0].model &&
      lobe::cut_block(lobes, count, static_cast<size_t>(enough), tried, &unused)) {
    int64_t held = 0;
    if (!longest_alone(true, &held))
      return false;
    // (What the lobes alone need under the model is known to a hundredth,
    // as the block will be.)
    if (held > enough) {
      enough = held;
      short_of = held - 1;
    }
    for (int64_t more = 1; !lobe::block_at_length(lobes, count, enough, &tried, iterations);
         more *= 2) {
      short_of = enough;
      if (enough >= longest)
        return false;
      enough = std::min(enough + more, longest);
    }
  }
  *g = tried;
  while (enough - short_of > std::max<int64_t>(1, enough / 128)) {
    const int64_t middle = short_of + (enough - short_of) / 2;
    if (lobe::block_at_length(lobes, count, middle, &tried, iterations)) {
      enough = middle;
      *g = tried;
    } else {
      short_of = middle;
    }
  }
  *length = enough;
  return true;
}

/// The diffusion encoding of the shortest echo time (`lobe.b_value` above
/// zero), in T/m.  Where a nerve model is held by the slew rule of at_length,
/// which slows the millisecond before a sample over the target, the rule is
/// no match for an encoding of tens of milliseconds that is over the target
/// at most of its ramps: a slew limit lowered for the whole encoding can do
/// better.  Both are used: the rule is tried under the slew limit and under
/// fractions of it, each only for encodings shorter than the best so far.
inline bool shortest_encoding(const Lobe &lobe, std::vector<double> *g, int64_t *iterations) {
  *iterations = 0;
  g->clear();
  for (const double part : {1.0, 0.7, 0.5, 0.35, 0.25}) {
    Lobe tried = lobe;
    tried.max_slew = part * lobe.max_slew;
    if (!g->empty())
      tried.longest = static_cast<int64_t>(g->size()) - 1;
    std::vector<double> found;
    int64_t steps = 0;
    if (shortest_lobe(tried, &found, &steps) && (g->empty() || found.size() < g->size()))
      *g = found;
    *iterations += steps;
    // (Cuts hold the model itself: a lower slew limit has nothing to add.)
    if (!lobe.model || lobe.cuts)
      break;
  }
  return !g->empty();
}

} // namespace mrlang_design

#endif
