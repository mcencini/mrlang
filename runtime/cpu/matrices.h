// The matrices whose singular values a thread shrinks (../low_rank.h), as many side by side
// as a vector register has lanes.

#pragma once

#include "../low_rank.h"

#include <vector>

namespace {

using namespace mrlang_low_rank;

using Z = Complex<Wide>;

/// What a thread diagonalises with.
struct Matrices {
  std::vector<Z> held;
  Wide sums[MAX_K], bound[2], line[5 * MAX_K];
  int more;
  double slope = 0.;
  Matrices(int k, int64_t besides = 0) : held(3 * even(k) * even(k) + besides) {}
  static int64_t even(int k) { return (k + 1) & ~1; }
  Z *Q(int k) { return held.data() + 2 * even(k) * even(k); }
  Work<Wide> work(int k) {
    return {held.data(), held.data() + even(k) * even(k), sums, bound, &more, line};
  }
  /// Work's G becomes S, and with `along` Q becomes B.
  /// Out of line: inlined, it uses up what GCC allows a function to grow by, and the sums
  /// over a block around it are no longer inlined (up to 40 % slower).
  template <class Gain> __attribute__((noinline)) void solve(int k, const Gain &f, bool along) {
    if (!along)
      return shrinkage(Alone{}, k, f, work(k));
    derivative(Alone{}, k, f, work(k), Q(k), [&](int, Wide part) {
      for (int w = 0; w < LANES; ++w)
        slope += part[w];
    });
  }
};

} // namespace
