// The repeated-train and sequence-adjoint CPU paths use the same profile
// layout and gather. The host checks its inputs before either launch.
#ifndef MRLANG_CPU_EPG_PROFILE_H
#define MRLANG_CPU_EPG_PROFILE_H

#include "../common/numbers.h"

#include <algorithm>

namespace mrlang {

struct Profile {
  /// Return the in-range mask and replace each place by its distance from
  /// the left knot. The right knot can be the last one in the table.
  static Lanes gather(const float *table, int64_t knots, Lanes &place, Lanes *near, Lanes *slope0,
                      Lanes *far, Lanes *slope1) {
    Lanes inside;
    Lanes *to[4] = {near, slope0, far, slope1};
    const float last = static_cast<float>(knots - 1);
    for (int i = 0; i < LANES; ++i) {
      inside[i] = place[i] <= last ? 1.0f : 0.0f;
      const float at = std::max(0.0f, std::min(place[i], last));
      const int64_t knot = std::min<int64_t>(static_cast<int64_t>(at), knots - 2);
      place[i] = at - static_cast<float>(knot);
      for (int part = 0; part < 4; ++part)
        for (int c = 0; c < 4; ++c)
          to[part][c][i] = table[8 * knot + 4 * part + c];
    }
    return inside;
  }
};

} // namespace mrlang

#endif
