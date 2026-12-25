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

} // namespace mrlang

#endif
