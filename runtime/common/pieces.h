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

/// Where a product is cut whatever kernels there are, so that no more than its `ends` lies
/// in between: at the narrowest place between any two that hold more than that.  As one,
/// two encodings one after the other would hold the images of all coils of the first.
inline std::vector<int64_t> waists(const std::vector<int64_t> &between, int64_t ends) {
  std::vector<int64_t> found;
  std::size_t at = between.size(); // the narrowest since the last wide place
  bool wide = false;
  for (std::size_t i = 0; i < between.size(); ++i) {
    if (between[i] <= ends) {
      if (wide && (at == between.size() || between[i] < between[at]))
        at = i;
      continue;
    }
    if (at != between.size())
      found.push_back(int64_t(at) + 1);
    at = between.size();
    wide = true;
  }
  return found;
}

/// The same where a matrix over images stands at an end of a product, such as the equations
/// of a signal, before images grow many: `mixes` says which factors are one.  It ties all
/// images, so as one piece no coil could go by itself.  Its stage ends at the narrowest place
/// between it and the widest, at both ends alike.  Whether that holds less is for the caller.
inline std::vector<int64_t> stages(const std::vector<int64_t> &between, const std::vector<int64_t> &mixes) {
  const std::size_t n = between.size();
  if (mixes.size() != n + 1)
    throw std::invalid_argument("each factor mixes images or does not");
  std::size_t first = 0, last = 0; // of the widest places
  for (std::size_t i = 0; i < n; ++i) {
    first = between[i] > between[first] ? i : first;
    last = between[i] >= between[last] ? i : last;
  }
  std::vector<int64_t> found;
  std::size_t at = first;
  for (std::size_t i = first; i-- > 0;) { // place i lies behind factor i
    at = between[i] <= between[at] ? i : at;
    if (mixes[i]) {
      if (between[at] < between[first])
        found.push_back(int64_t(at) + 1);
      break;
    }
  }
  at = last;
  for (std::size_t i = last + 1; i < n; ++i) { // and before factor i + 1
    at = between[i] < between[at] ? i : at;
    if (mixes[i + 1]) {
      if (between[at] < between[last])
        found.push_back(int64_t(at) + 1);
      break;
    }
  }
  return found;
}

} // namespace mrlang::pieces

#endif
