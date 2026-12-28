// The scalars of every turn of a solver that runs as a list (common/list.h), and
// when it is over.

#ifndef MRLANG_COMMON_SCHEDULE_H
#define MRLANG_COMMON_SCHEDULE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace mrlang::list {

/// One sees the numbers that a turn measured and says what the next one runs with.
class Schedule {
public:
  virtual ~Schedule() = default;
  /// From the start again, for `count` turns of the same step and threshold, or for
  /// those it has where count is 0.  Returns how many.
  virtual int64_t begin(int64_t count, double step, double shrink) = 0;
  /// The scalars of turn `turn`.  Each is asked for once, in order.
  virtual const std::vector<double> &row(int64_t turn) = 0;
  /// Turn `turn` has measured these.  Whether the solver is close enough.
  virtual bool over(int64_t turn, const std::vector<double> &found, double tol) = 0;
};

/// Of one linear solve: its lam.
class Once : public Schedule {
  std::vector<double> values;

public:
  explicit Once(double lam) : values{lam} {}
  int64_t begin(int64_t, double, double) override { return 1; }
  const std::vector<double> &row(int64_t) override { return values; }
  bool over(int64_t, const std::vector<double> &, double) override { return false; }
};

/// What was asked of proximal gradient steps: their lengths and thresholds, in which
/// turns the residual is looked at, and whether they have a start.
struct Asked {
  std::vector<double> steps, shrinks;
  int64_t check;
  bool started;
};

/// Of proximal gradient steps.  The numbers: the squares of the residual, of the
/// right-hand side, and of how far the image moved.
class Steps : public Schedule, protected Asked {
protected:
  std::vector<double> values;
  double whole = 0;

  double step(int64_t i) const { return steps[std::min(i, last())]; }
  /// The step that ends turn `i` belongs to the next one, if there is one.
  double shrink(int64_t i) const { return shrinks[std::min(i + 1, last())]; }
  int64_t last() const { return int64_t(steps.size()) - 1; }

public:
  explicit Steps(Asked all) : Asked(std::move(all)) {}

  int64_t begin(int64_t count, double step, double shrink) override {
    if (count)
      steps.assign(count, step), shrinks.assign(count, shrink);
    return int64_t(steps.size());
  }
  bool over(int64_t turn, const std::vector<double> &found, double tol) override {
    if (!(tol > 0))
      return false;
    if (turn == 0)
      whole = found[1];
    return turn % check == 0 && (turn > 0 || started) && found[0] < tol * tol * whole;
  }
};

/// FISTA.  BART's loop is prox, momentum, gradient, and one more prox at the end.
/// This is the same sequence, cut before the momentum: a given start gets the first
/// prox, and the first momentum has nothing to go on from.
/// Scalars: the step, the threshold, that for the start, 1 + m and -m.
class Fista : public Steps {
  double p, q, r; // t <- (p + sqrt(q + r t^2)) / 2
  // The momentum starts again where the image moves by less in so many steps than in as
  // many before them, all since the last time; 0: never.  W. Su, S. Boyd, E. J. Candes,
  // J. Mach. Learn. Res. 17 (2016), section 5 ("speed restart"), who compare two single
  // steps: where the steps are drawn, chance alone makes every second one shorter.
  int64_t restart;
  double t = 1;
  std::vector<double> moved; // by every step since the last time

  bool slower() const {
    if (int64_t(moved.size()) < 2 * restart)
      return false;
    const auto middle = moved.end() - restart;
    return std::accumulate(middle, moved.end(), 0.0) <
           std::accumulate(middle - restart, middle, 0.0);
  }

  double longer(double t) const { return (p + std::sqrt(q + r * t * t)) / 2; }

public:
  Fista(Asked all, std::vector<double> pqr, int64_t after)
      : Steps(std::move(all)), p(pqr[0]), q(pqr[1]), r(pqr[2]), restart(after) {}

  int64_t begin(int64_t count, double step, double shrink) override {
    t = 1;
    moved.clear();
    return Steps::begin(count, step, shrink);
  }
  const std::vector<double> &row(int64_t i) override {
    double m = 0;
    if (i == 0) {
      t = longer(1);
    } else {
      const double next = longer(t);
      m = (t - 1) / next;
      t = next;
    }
    values = {step(i), shrink(i), shrinks[0], 1 + m, -m};
    return values;
  }
  bool over(int64_t turn, const std::vector<double> &found, double tol) override {
    if (restart > 0) {
      moved.push_back(found[2]);
      if (slower()) {
        t = 1;
        moved.clear();
      }
    }
    return Steps::over(turn, found, tol);
  }
};

/// The momentum of the proximal optimized gradient method: D. Kim, J. A. Fessler,
/// "Adaptive restart of the optimized gradient method for convex optimization", J.
/// Optim. Theory Appl. 178 (2018), algorithm 3.  Its t grows without end, and on a
/// problem that is better conditioned than the worst the image then swings around
/// the solution.  The paper starts again where that shows; a limit that grows slowly
/// takes as many steps or fewer (docs/design/solvers.md), and as it does not look at the
/// image, places and frames solved apart take the steps of the whole.
///
/// The method goes `OVER` = 1 times t / t_next further along the gradient than FISTA,
/// which is 0 here, and grows without bound from a step of 1 over the largest eigenvalue
/// on, where FISTA forgives 4/3: in the limit of large t the bound is 1 + (1 - OVER) /
/// (3 + OVER).  As the eigenvalue is an estimate from below, a little less: 1.096.
///
/// The two arrays the method keeps beside the image, the gradient step w and the prox's
/// argument, are only read as one sum whose weights are known a step ahead: LEAP.
/// Scalars: the step, the threshold, that for the start, and the weights of LEAP.
class Leaps : public Steps {
  static constexpr double OVER = 0.65;
  struct At {
    double t = 1, gamma = 0; // of the step before
    double of_new = 0, of_old = 0, of_x = 0;

    /// For step `i` of size `step`: t, and what w - w_before, w - x and the prox's
    /// argument before weigh in the prox's new argument.
    void next(int64_t i, double step) {
      const double longer = (1 + std::sqrt(1 + 4 * t * t)) / 2;
      of_new = (t - 1) / longer;
      of_x = OVER * t / longer;
      of_old = i ? of_new * step / gamma : 0;
      gamma = step * (1 + of_new + of_x); // so that a solution stays where it is
      t = std::min(longer, std::max(10.0, 10.0 + double(i - 19) / 8));
    }
  } then;

public:
  explicit Leaps(Asked all) : Steps(std::move(all)) {}

  int64_t begin(int64_t count, double step, double shrink) override {
    count = Steps::begin(count, step, shrink);
    then = At();
    then.next(0, steps[0]);
    return count;
  }
  const std::vector<double> &row(int64_t i) override {
    const At now = then;
    then.next(i + 1, step(i + 1));
    values = {step(i),
              shrink(i) * now.gamma / step(i),
              shrinks[0],
              1 + now.of_new + now.of_x,
              -now.of_x - now.of_old,
              -then.of_new,
              then.of_old};
    return values;
  }
};

/// The residuals of ADMM, as in BART's `admm`: when it is over, and how rho moves.  The
/// numbers: the squares of G x - z, G x and z over all splits, of how far the sum of the
/// G^H z moved, and of the sum of the G^H u.
struct Balance {
  double abstol = 0, reltol = 0, mu = 0, tau_max = 0;
  bool moves = false, dynamic = false, relative = false;
  int64_t splits = 0, size = 0; // real values in all splits, and in the image
  double tau = 2;
  // After a turn:
  bool done = false;
  double factor = 1;

  void look(const std::vector<double> &m, double rho) {
    const double primal = std::sqrt(m[0]), scale = std::sqrt(std::max(m[1], m[2]));
    const double dual = rho * std::sqrt(m[3]), dual_scale = rho * std::sqrt(m[4]);
    done = primal < abstol * std::sqrt(double(splits)) + reltol * scale &&
           dual < abstol * std::sqrt(double(size)) + reltol * dual_scale;
    factor = 1;
    if (done || !moves)
      return;
    if (dynamic) {
      double w = dual > 0 ? std::sqrt(primal / dual) : INFINITY;
      w = w > 0 ? std::max(w, 1 / w) : INFINITY;
      tau = std::min(w, tau_max);
    }
    double one = primal, two = dual;
    if (relative) {
      one = scale > 0 ? one / scale : 0;
      two = dual_scale > 0 ? two / dual_scale : 0;
    }
    factor = one > mu * two ? tau : two > mu * one ? 1 / tau : 1;
  }
};

/// Of ADMM: the scalars of each turn as they were described, the last ones for all that
/// follow, and before them those for the start.  It ends where `balance` says so, or
/// where rho is to change.
class Rows : public Schedule {
  std::vector<std::vector<double>> each;
  std::vector<double> ahead;
  std::vector<char> moves; // by turn: whether its rho is another than the last one's
  int64_t turns;

public:
  Balance balance;
  bool watched = false; // whether there are residuals
  double rho = 0;

  Rows(std::vector<std::vector<double>> values, std::vector<double> start, std::vector<char> shifts,
       int64_t count)
      : each(std::move(values)), ahead(std::move(start)), moves(std::move(shifts)), turns(count) {}
  bool shifts(int64_t turn) const {
    return turn >= 0 && turn < int64_t(moves.size()) && moves[turn];
  }
  int64_t begin(int64_t, double, double) override { return turns; }
  const std::vector<double> &row(int64_t turn) override {
    return turn < 0 ? ahead : each[std::min(turn, int64_t(each.size()) - 1)];
  }
  bool over(int64_t, const std::vector<double> &found, double) override {
    if (!watched)
      return false;
    balance.look(found, rho);
    return balance.done || balance.factor != 1;
  }
};

} // namespace mrlang::list

#endif
