// How far to go along a descent direction: the full step first, and a shorter one as
// long as the value has not fallen enough (Armijo).  The next length is the minimum of
// the parabola through the value and the slope at the start and the value just found,
// no less than a quarter and no more than half of the last (Dennis and Schnabel,
// Numerical Methods for Unconstrained Optimization, algorithm A6.3.1, who allow a
// tenth; BART's line_search_backtracking in src/iter/italgos.c always takes half).  A
// signal that grows exponentially is no parabola, and a tenth was far too short there.
//
// Only numbers: whoever steps says what the value is, a misfit or any loss.

#ifndef MRLANG_SEARCH_H
#define MRLANG_SEARCH_H

#include <algorithm>
#include <cmath>

namespace mrlang {

struct Backtrack {
  double before;       // the value at the start
  double slope;        // minus its derivative along the step, for the step's length
  double noise;        // what rounding does to a value
  int tries = 6;       // evaluations in all
  double length = 1.0; // to try now, of the full step

  bool enough(double value) const {
    return value <= before + noise - 1e-4 * length * std::max(slope, 0.0);
  }
  /// The value at `length` was not low enough.  False: give up.
  bool shorter(double value) {
    if (--tries < 1)
      return false;
    const double fall = slope * length, bent = value - before + fall;
    double part = 0.25; // of something infinite or none
    if (std::isfinite(value) && fall > 0 && bent > 0)
      part = std::min(std::max(0.5 * fall / bent, 0.25), 0.5);
    length *= part;
    return true;
  }
};

/// The same where every trial also gives the derivative at no further cost, as a loss
/// that is differentiated does.  A length is taken once the value has fallen enough and
/// the slope has flattened (Wolfe's conditions, those of BART's search), so that the
/// change of the gradient has a positive product with the step.  A length that is too
/// short grows to where the slope would be zero if it changed evenly, twice to ten times
/// as long; between two known lengths the search halves.
struct Wolfe {
  double before, slope, noise; // see Backtrack
  double length;
  double reach = 10; // the most a length grows or shrinks in one go
  int tries = 25;
  double low = 0, high = HUGE_VAL;

  enum Say { TAKE, AGAIN, STOP };

  /// `left` is minus the derivative at `length`, for a unit of it.
  Say said(double value, double left) {
    const double most = before + noise - 1e-4 * length * slope;
    const bool fell = value <= most && std::isfinite(left);
    if (fell && left <= 0.9 * slope)
      return TAKE;
    if (--tries < 1)
      return fell ? TAKE : STOP;
    if (fell) {
      low = length;
      const double bends = slope - left;
      const double next = bends > 0 ? slope / bends : HUGE_VAL;
      length = high < HUGE_VAL ? 0.5 * (low + high) : length * std::min(std::max(next, 2.0), reach);
    } else {
      high = length;
      const double bent = value - before + slope * length;
      double part = 0.25;
      if (std::isfinite(value) && bent > 0)
        part = std::min(std::max(0.5 * slope * length / bent, std::min(0.25, 1 / reach)), 0.5);
      length = low > 0 ? 0.5 * (low + high) : part * length;
    }
    // A step that short changes the value by less than its rounding.
    return length * slope > 0.1 * noise ? AGAIN : STOP;
  }
};

} // namespace mrlang

#endif
