/// A product that no kernel takes as a whole: where it is cut into some that kernels
/// take.  An array lies in memory at every cut, written by one kernel and read by the
/// next, so the cuts with the fewest values together move and hold the least: two
/// encodings one after the other meet in an image, not in coil images.
#ifndef MRLANG_PIECES_H
#define MRLANG_PIECES_H

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrlang::pieces {

/// Where the pieces begin, the first one's 0 left out.  `between[i]` is the size of what
/// factor `i`, in order of application, hands on to the next, `kernels` the runs
/// [first, end) of factors that have a kernel.  Of equal ways the one with fewer pieces;
/// nothing if there is no way.
inline std::vector<int64_t> cuts(const std::vector<int64_t> &between,
                                 const std::vector<std::pair<int64_t, int64_t>> &kernels) {
  const int64_t count = int64_t(between.size()) + 1;
  constexpr int64_t NEVER = std::numeric_limits<int64_t>::max();
  struct Way {
    int64_t moved = NEVER, pieces = 0, from = 0;
  };
  std::vector<std::vector<int64_t>> ending(std::size_t(count + 1));
  for (const auto &[first, end] : kernels) {
    if (first < 0 || end <= first || end > count)
      throw std::invalid_argument("a run of factors lies within the product");
    ending[std::size_t(end)].push_back(first);
  }
  std::vector<Way> best(std::size_t(count + 1)); // of the factors before each place
  best[0].moved = 0;
  for (int64_t end = 1; end <= count; ++end)
    for (const int64_t first : ending[std::size_t(end)]) {
      const Way &before = best[std::size_t(first)];
      if (before.moved == NEVER)
        continue;
      const int64_t moved = before.moved + (first ? between[std::size_t(first - 1)] : 0);
      Way &here = best[std::size_t(end)];
      if (moved < here.moved || (moved == here.moved && before.pieces + 1 < here.pieces))
        here = {moved, before.pieces + 1, first};
    }
  std::vector<int64_t> found;
  if (best[std::size_t(count)].moved == NEVER)
    return found;
  for (int64_t at = best[std::size_t(count)].from; at > 0; at = best[std::size_t(at)].from)
    found.insert(found.begin(), at);
  return found;
}

} // namespace mrlang::pieces

#endif
