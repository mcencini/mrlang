// Several stencils in one launch on a card: the halos that a tile needs, whether they can
// be had, and what tile to take.  The compiler writes the launch
// (compiler/lib/Dialect/MRI/WalkStencils.cpp), the planner chooses the tile before.

#ifndef MRLANG_COMMON_WALKS_H
#define MRLANG_COMMON_WALKS_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <utility>
#include <vector>

#include "card.h"
#include "counts.h"

namespace mrlang::walks {

using Extents = std::vector<int64_t>;

/// Places along the last axis that come from the cache in one piece: 128 bytes of a line,
/// of 8 bytes each.
constexpr int64_t LINE = 16;

/// What one stencil reads around a place.
struct Step {
  Extents below, above;       ///< the furthest reads along each axis
  std::vector<bool> periodic; ///< the other axes end
  int64_t terms = 0;          ///< numbers read for a place,
  int64_t lines = 0;          ///< pieces of `LINE` places that threads beside each other share, and
  double sited = 0;           ///< bytes of coefficients that are its own
  int64_t inputs = 1, outputs = 1;
};

/// The signed step of a term along an axis of `n` places: the shorter way around a
/// periodic one.  Beyond `n` on an axis that ends in zeros there is nothing.
inline int64_t signed_step(int64_t d, int64_t n, bool periodic, bool clamp) {
  if (periodic) {
    d %= n;
    return 2 * std::abs(d) > n ? (d > 0 ? d - n : d + n) : d;
  }
  return clamp ? std::clamp(d, 1 - n, n - 1) : std::clamp(d, -n, n);
}

/// A step from its terms' offsets, one after the other.  `reads` is false if a transposed
/// step would have to gather what an end was repeated for: no fixed number of places.
inline bool reads(const Extents &grid, const Extents &offsets, const std::vector<bool> &periodic,
                  const std::vector<bool> &clamp, bool transposed, Step &step) {
  const size_t rank = grid.size();
  step.below.assign(rank, 0), step.above.assign(rank, 0), step.periodic = periodic;
  step.terms = int64_t(offsets.size() / rank);
  // Terms beside each other along the last axis are in one line, those at one place are
  // of several images.
  std::map<Extents, std::map<int64_t, int64_t>> lines;
  for (size_t t = 0; t < offsets.size(); t += rank) {
    Extents row(offsets.begin() + t, offsets.begin() + t + rank);
    const int64_t d = signed_step(row.back(), grid.back(), periodic.back(), clamp.back());
    row.back() = (d + (d < 0 ? -LINE / 2 : LINE / 2)) / LINE;
    ++lines[row][d];
  }
  step.lines = 0;
  for (const auto &[row, at] : lines)
    step.lines += std::max_element(at.begin(), at.end(), [](const auto &a, const auto &b) {
                    return a.second < b.second;
                  })->second;
  for (size_t t = 0; t < offsets.size(); ++t) {
    const size_t a = t % rank;
    int64_t d = signed_step(offsets[t], grid[a], periodic[a], clamp[a]);
    if (transposed && d && clamp[a])
      return false;
    d = transposed ? -d : d;
    step.below[a] = std::max(step.below[a], -d);
    step.above[a] = std::max(step.above[a], d);
  }
  return true;
}

/// What a stage leaves for those after it.
struct Halo {
  Extents left, right;     ///< places beyond the tile
  std::vector<bool> wraps; ///< whether they are the other end of the grid
  int64_t planes = 0;      ///< kept along the first axis, one of them being written
  int64_t lead = 0;        ///< planes that it is before the last stage

  int64_t width(size_t a, const Extents &tile) const { return tile[a] + left[a] + right[a]; }
  /// Of a plane.
  int64_t places(const Extents &tile) const {
    int64_t all = 1;
    for (size_t a = 1; a < tile.size(); ++a)
      all *= width(a, tile);
    return all;
  }
};

/// The halos of steps taken one after the other, or why they cannot share a launch.
inline const char *halos(const Extents &grid, const Extents &tile, const std::vector<Step> &steps,
                         std::vector<Halo> &out) {
  const size_t rank = grid.size(), count = steps.size();
  if (rank < 2 || rank > 3 || tile.size() != rank)
    return "a tile has two or three axes";
  for (size_t a = 0; a < rank; ++a)
    if (tile[a] < 1 || tile[a] > grid[a])
      return "a tile lies in the grid";
  out.assign(count, {});
  for (size_t k = count; k-- > 0;) {
    Halo &h = out[k];
    h.left.assign(rank, 0), h.right.assign(rank, 0), h.wraps.assign(rank, false);
    const bool last = k + 1 == count;
    for (size_t a = 0; a < rank && !last; ++a) {
      const Step &next = steps[k + 1];
      const bool reads = next.below[a] || next.above[a];
      h.left[a] = out[k + 1].left[a] + next.below[a];
      h.right[a] = out[k + 1].right[a] + next.above[a];
      h.wraps[a] = reads ? bool(next.periodic[a]) : bool(out[k + 1].wraps[a]);
      if (!h.wraps[a])
        continue;
      // Behind a seam there is the other end of the grid.  The first step finds it in the
      // field, the others only if they go around the axis as well.
      if (k && !steps[k].periodic[a] && (steps[k].below[a] || steps[k].above[a]))
        return "a halo that goes around an axis is made by a step that does not";
      const int64_t n = grid[a], t = tile[a];
      if (h.left[a] > n || ((n - 1) / t + 1) * t + h.right[a] > 2 * n)
        return "a halo goes around the grid";
    }
    h.planes = last ? 0 : steps[k + 1].below[0] + steps[k + 1].above[0] + 2;
    h.lead = h.right[0] + int64_t(count - 1 - k);
  }
  return nullptr;
}

/// A launch: its tile and block, and what it takes.
struct Walk {
  double seconds = 0;
  double behind = 0; ///< of the cache and the arithmetic, which may go on behind the memory
  int64_t threads = 0, shared = 0, evaluated = 0;
  Extents tile;
};

/// Shared memory that every card gives a block, in bytes.
constexpr int64_t ROOM = 48 << 10;

/// Threads that one processor of a card has registers for: 65,536 of them, 64 to 80 for a
/// thread of these launches.
constexpr double FULL = 768;

/// The part of a card that `blocks` keep busy, each with `threads` and `shared` bytes.  What
/// one processor holds of them ends with its shared memory or its registers.
inline double busy(double blocks, double threads, double shared, const card::Machine &m) {
  if (!(m.processors > 0))
    return 1;
  const double fits = std::floor(double(counts::SHARED) / std::max(shared, 1.0));
  const double each = std::max(1.0, std::min(fits, std::floor(FULL / threads)));
  return std::min(1.0, std::min(blocks / m.processors, each) * threads / FULL);
}

/// Bytes between the memory and a card for `steps` in one launch: each block reads its halo
/// again, but from the cache, where its neighbours have just brought it.
inline double moved(double places, const std::vector<Step> &steps, double bytes) {
  double all = places * bytes * double(steps.front().inputs + steps.back().outputs);
  for (const Step &s : steps)
    all += places * s.sited;
  return all;
}

/// The memory, the cache and the arithmetic of a card go on meanwhile, and a launch takes as
/// long as the longest of them.  A card that is not full has less arithmetic, and no less of
/// the others: a few of its threads keep them busy.  A40, complex volumes of 128^3 to 256^3, 7
/// terms, 6 steps, 1 to 6 of them a launch: told 0.87 times what they took on average, all
/// between 0.54 and 1.41 times.  The sum of the three was told before: 2.4 times, up to 5.
inline double together(double memory, double cache, double products, double full) {
  return std::max({memory, cache, products / full});
}

/// One step by itself: a thread for each place.
inline double alone(const Extents &grid, const Step &step, double bytes, const card::Machine &m) {
  double places = 1;
  for (int64_t n : grid)
    places *= double(n);
  return m.launch + together(moved(places, {step}, bytes) / m.memory,
                             places * double(step.lines) * bytes / m.cache,
                             places * double(step.terms) / m.products,
                             busy(places / 256, 256, 0, m));
}

/// The time of one launch.  Every step pays for its places, halos and idle threads
/// included; only the first one also reads them from the card's memory or its cache.
inline double seconds(const Extents &grid, const std::vector<Step> &steps, double bytes,
                      const std::vector<Halo> &halos, const card::Machine &m, Walk &walk) {
  double places = 1, blocks = 1, products = 0, again = 0;
  for (size_t a = 0; a < grid.size(); ++a)
    places *= double(grid[a]), blocks *= double((grid[a] - 1) / walk.tile[a] + 1);
  walk.shared = walk.evaluated = 0;
  for (size_t k = 0; k < steps.size(); ++k) {
    const int64_t plane = halos[k].places(walk.tile);
    // Beyond an axis that ends there is nothing to work out.
    double made = 0;
    for (int64_t at = 0; at < grid[0]; at += walk.tile[0]) {
      int64_t first = at - halos[k].left[0];
      int64_t end = std::min(at + walk.tile[0], grid[0]) + halos[k].right[0];
      if (!halos[k].wraps[0])
        first = std::max<int64_t>(first, 0), end = std::min(end, grid[0]);
      made += double(end - first);
    }
    made *= blocks / double((grid[0] - 1) / walk.tile[0] + 1);
    const double turns = double((plane - 1) / walk.threads + 1) * double(walk.threads);
    products += made * turns * double(steps[k].terms);
    again += made * double(plane) * (k ? 0 : double(steps[k].lines)) * bytes +
             made * double(plane) * steps[k].sited;
    walk.evaluated += int64_t(made) * plane;
    walk.shared += int64_t(double(halos[k].planes * plane * steps[k].outputs) * bytes);
  }
  const double full = busy(blocks, double(walk.threads), double(walk.shared), m);
  const double memory = moved(places, steps, bytes) / m.memory;
  walk.behind = again / m.cache + products / m.products / full;
  return m.launch + together(memory, again / m.cache, products / m.products, full);
}

/// The tile that takes least time, none if no tile lets the steps share a launch.
/// `asked`: this tile and no other.
inline Walk best(const Extents &grid, const std::vector<Step> &steps, double bytes,
                 const card::Machine &m, const Extents &asked = {}) {
  Walk found;
  const size_t rank = grid.size();
  if (rank < 2 || rank > 3 || (!asked.empty() && asked.size() != rank))
    return found;
  const auto sizes = [&](size_t a) {
    Extents all;
    if (!asked.empty())
      return Extents{asked[a]};
    if (!a)
      for (int64_t n = grid[0]; n >= 8 || n == grid[0]; n = (n + 1) / 2)
        all.push_back(n);
    else
      for (int64_t n : {8, 16, 32, 64, 128})
        if (all.empty() || all.back() < grid[a])
          all.push_back(std::min(n, grid[a]));
    return all;
  };
  std::vector<Halo> around;
  const Extents one{1};
  for (int64_t first : sizes(0))
    for (int64_t y : sizes(1))
      for (int64_t x : rank == 3 ? sizes(2) : one) {
        Walk walk;
        walk.tile = {first, y, x};
        walk.tile.resize(rank);
        if (halos(grid, walk.tile, steps, around))
          continue;
        // A thread for each place of the tile's planes, if they are not too many.
        for (walk.threads = 32; walk.threads < std::min<int64_t>(y * x, 256);)
          walk.threads *= 2;
        walk.seconds = seconds(grid, steps, bytes, around, m, walk);
        // Of those that wait for the memory, the one with least to do meanwhile.
        const bool less = std::pair(walk.seconds, walk.behind) < std::pair(found.seconds, found.behind);
        if (walk.shared <= ROOM && (found.tile.empty() || less))
          found = walk;
      }
  return found;
}

} // namespace mrlang::walks

#endif
