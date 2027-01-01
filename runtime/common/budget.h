// Who gets which part of the memory in a solve or a training step.  Part of the planner:
// plain C++ on sizes in bytes.
//
// The function's schedule comes first (schedules.h): it decides most of the time.  Then
// a solver's vectors, which wait on the host where they do not fit, and the slabs of the
// products (slabs.h).  What a network keeps for its gradient takes what is left.

#ifndef MRLANG_COMMON_BUDGET_H
#define MRLANG_COMMON_BUDGET_H

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrlang::budget {

/// What an operator is taken to need beside its input and output, in arrays of a solver:
/// the Toeplitz pairs work in one, with a coil map's slots or the function's beside it.
constexpr double OPERATOR = 2;
/// Images a solver's step and its gradient work in, ADMM with one prior; measured.
constexpr int64_t STEP = 16;

/// Of `free` bytes, those that may be planned with: less the headroom, or as set by hand
/// (`asked`, negative if not) where that is less.
///
/// The headroom is a share of all that the program can have, so of what is free and what
/// is its `own` already.  Were it one of what is free, plans that follow one another (a
/// Toeplitz function, a solver's arrays, the operator, a denoiser) would each leave less
/// of the card.  Where the arrays there leave little, half of that is still planned with.
inline int64_t allowed(int64_t free, int64_t own, double headroom, int64_t asked) {
  if (free < 0 || own < 0)
    throw std::invalid_argument("negative byte count in the memory budget");
  if (!(headroom >= 0 && headroom <= 1))
    throw std::invalid_argument("headroom must be a finite share from 0 to 1");
  const double left = double(free), all = left + double(own);
  const double most =
      std::min(std::max(left - headroom * all, left / 2), left * (1.0 - headroom));
  // The estimate cannot exceed free. Near INT64_MAX, double(free) may round
  // up to 2^63, which cannot be converted back to an int64_t.
  const int64_t room = most >= left ? free : int64_t(most);
  return asked < 0 ? room : std::min(room, asked);
}

/// Keep the entire expanded bank only where no smaller slab was
/// requested, and within both the fixed cap and one eighth of available
/// memory. Other plans can generate weights where they are read. Check
/// by division so the full byte count need never be representable.
template <class Available>
bool whole_maps(int64_t coils, int64_t one, int64_t slab, int64_t cap, Available available) {
  return coils > 0 && one > 0 && (slab < 0 || slab >= coils) &&
         one <= cap / coils && one <= available() / 8 / coils;
}

/// An otherwise dead pure artifact may bridge an edit if there is room
/// for it beside the next call (including replacing it on a miss). Compare
/// byte traffic: the cost of checking every input against the expected
/// work avoided. Count one hit and one miss before any observations.
inline bool retain(int64_t room, int64_t workspace, int64_t bytes, int64_t inspect,
                   int64_t work, int64_t hits, int64_t attempts) {
  if (room < 0 || workspace < 0 || bytes < 0 || inspect < 0 || work < 0 || hits < 0 ||
      attempts < hits)
    throw std::invalid_argument("invalid artifact costs or reuse counts");
  if (!bytes || workspace > room || bytes > room - workspace)
    return false;
  return double(work) * (double(hits) + 1) > double(inspect) * (double(attempts) + 2);
}

/// How many of the arrays that a solver can do without on the card wait on the host: the
/// first of `parts` until the rest of its `vectors` fits in `room` beside what an
/// operator needs, `need` bytes where that is known (negative if not).  Sizes in arrays
/// of `one` byte count, `room` in bytes.
inline int64_t waiting(double vectors, const std::vector<double> &parts, int64_t one,
                       int64_t room, int64_t need) {
  double missing = vectors * double(one) - double(room);
  missing += need < 0 ? OPERATOR * double(one) : double(need);
  int64_t count = 0;
  for (double size : parts) {
    if (missing <= 0)
      break;
    missing -= size * double(one);
    ++count;
  }
  return count;
}

/// Graphs of all parts may wait for backward, or each part must run again.
/// A negative allowance leaves the denoiser's setting unchanged.
struct Graphs {
  int64_t held;
  bool keep, whole;
  int64_t allowance;
};

/// Rule out a whole-image gradient before asking a device for free memory.
/// A solve saves its work arrays in parts, unless a denoiser's records
/// dominate. Independent frames save products even when all graphs fit.
inline bool consider_whole(bool solves, bool denoiser, bool card, bool frames) {
  return card && !frames && (!solves || denoiser);
}

/// A learned iteration keeps seven images with a linear solve, four
/// otherwise. With an automatic budget, leave seven eighths for the
/// operator and its workspaces. This is the existing training estimate,
/// not an upper bound on the activations of an arbitrary network.
inline Graphs training(int64_t bytes, int64_t iterations, bool solves, bool denoiser,
                       bool card, bool frames, int64_t room, bool automatic,
                       int64_t count, int64_t width) {
  if (bytes < 0 || iterations <= 0 || count <= 0 || width <= 0 || width > count)
    throw std::invalid_argument("invalid learned iteration or slab size");
  const int64_t images = solves ? 7 : 4;
  if (bytes > INT64_MAX / iterations / images)
    throw std::overflow_error("learned iteration byte count");
  const int64_t step = bytes * iterations, held = step * images;
  const bool keep = held <= (automatic ? room / 8 : room);
  const bool whole = consider_whole(solves, denoiser, card, frames) && keep;
  const int64_t parts = 1 + (count - 1) / width;
  int64_t allowance = -1;
  if (keep && !automatic)
    allowance = (room - held) / parts;
  else if (!keep && automatic)
    allowance = step;
  return {held, keep, whole, allowance};
}

/// How many of the `patches` of a network's call stay recorded for its gradient, the
/// `later` ones of the calls to come first: the backward pass begins with those and gives
/// their memory back, so that what has to run again later finds it free.  All cost the
/// same to keep and to run again, so only their number matters.
///
/// `calls` in all; in bytes `cost` of a patch kept, `inside` what the gradient of one
/// takes besides, `image` what a call keeps anyway, `weights` of the network, there
/// again as the sum of their gradients.
inline int64_t kept(int64_t memory, int64_t calls, int64_t later, int64_t patches, int64_t cost,
                    int64_t inside, int64_t image, int64_t weights) {
  if (calls < 0 || later < 0 || patches < 0 || cost < 0 || inside < 0 || image < 0 || weights < 0)
    throw std::invalid_argument("negative count or byte size in the training budget");
  // Subtract each fixed cost only after checking that it fits. A cost larger
  // than the whole budget leaves no recorded patches, without forming a
  // potentially unrepresentable intermediate byte count.
  if (memory <= 0 || weights > memory || inside > memory - weights)
    return 0;
  int64_t room = memory - weights - inside;
  if (image) {
    const int64_t fits = room / image;
    if (fits < STEP || calls > fits - STEP)
      return 0;
    room -= (calls + STEP) * image;
  }
  // Include allocator overhead only when the adjusted cost fits as well.
  if (cost > room || cost / 64 > room - cost)
    return 0;
  cost += cost / 64;
  const int64_t most = room / std::max<int64_t>(cost, 1);
  return most <= later ? 0 : std::min(most - later, patches);
}

/// A single in-flight draw. Only indexed Gaussian sources can be remade
/// from their counters. Reuse whole buffers for the others and split the
/// largest eligible draws first until their joint allowance is respected.
inline std::vector<int64_t> draw_parts(std::vector<int64_t> bytes,
                                       std::vector<int64_t> indexed, int64_t room,
                                       int64_t threshold) {
  if (room < 0 || threshold < 1 || bytes.size() != indexed.size())
    throw std::invalid_argument("invalid uncertainty source budget");
  std::vector<int64_t> parts(bytes.size());
  std::vector<size_t> candidates;
  int64_t left = room / 4;
  for (size_t i = 0; i < bytes.size(); ++i) {
    if (bytes[i] < 0 || (indexed[i] != 0 && indexed[i] != 1))
      throw std::invalid_argument("invalid uncertainty source");
    if (indexed[i])
      candidates.push_back(i);
    else
      left = std::max<int64_t>(0, left - bytes[i]);
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](size_t i, size_t j) { return bytes[i] < bytes[j]; });
  for (auto i : candidates) {
    if (bytes[i] >= threshold || bytes[i] > left)
      parts[i] = 1;
    else
      left -= bytes[i];
  }
  return parts;
}

/// Independent directions through one recorded tensor pullback. Reserve
/// for all visible intermediates and the source and result of each lane,
/// plus the resident moments. Never allocate in proportion to an unbounded
/// Monte Carlo count. At width one the original, streamable path applies.
inline int64_t probe_width(int64_t probes, int64_t room, int64_t moments,
                           int64_t source, int64_t values, int64_t graph,
                           int64_t cache) {
  if (probes < 1 || probes > (int64_t(1) << 44) || room < 0 || moments < 0 ||
      source < 0 || values < 0 || graph < 0 || cache < 0)
    throw std::invalid_argument("invalid uncertainty probe budget");
  if (probes < 2 || room <= moments || !source || !values || !graph)
    return 1;
  room -= moments;
  int64_t cost = 0;
  for (auto bytes : {source, values, graph}) {
    if (bytes > room - cost)
      return 1;
    cost += bytes;
  }
  // On CPU, avoid multiplying traffic for directions whose recorded
  // intermediates already exceed a core's cache. Bound the group of
  // simultaneously live inputs and outputs by that same capacity.
  // Whole draw buffers share the same quarter as in draw_parts.
  const auto lanes = std::min<int64_t>({8, probes, room / cost, room / 4 / source});
  if (lanes < 2)
    return 1;
  if (!cache)
    return lanes;
  if (cost > cache)
    return 1;
  return std::min(lanes, cache / (source + values));
}

struct Propagation {
  enum { Auto, Gradients, Probes, Replicas };
  int method;
  int64_t checks, pulls, live, moments, working;
  std::vector<std::pair<int64_t, int64_t>> panels;
};

/// One list of covariance products, stored in the user's upper-triangle
/// order. To compute rows [a,b), retain their gradients and stream one
/// later column at a time. Every pair belongs to exactly one panel.
/// Count pullbacks including recomputation and the locality test before
/// committing to it. Only Auto may choose a different estimator, and only
/// within the first-order family. A replica has no derivative graph.
inline Propagation propagation(int method, int64_t outputs, int64_t voxels, bool joint,
                                int64_t draws, int64_t checks, int64_t source,
                                int64_t largest, bool diagnostic, int64_t room) {
  using P = Propagation;
  if (method < P::Auto || method > P::Replicas || outputs < 1 || voxels < 1 ||
      (joint && outputs > 32) || draws < 1 || draws > (int64_t(1) << 44) ||
      (method == P::Replicas && (draws < 2 || diagnostic)) || checks < -1 ||
      checks > 128 || source < 0 || largest < 0 || largest > source || room < 0)
    throw std::invalid_argument("invalid uncertainty dimensions or policy");
  auto add = [](int64_t a, int64_t b) {
    if (b > INT64_MAX - a)
      throw std::overflow_error("uncertainty byte count");
    return a + b;
  };
  auto mul = [](int64_t a, int64_t b) {
    if (a && b > INT64_MAX / a)
      throw std::overflow_error("uncertainty byte count");
    return a * b;
  };
  const auto pairs = joint ? outputs * (outputs + 1) / 2 : outputs;
  const auto row = mul(4, voxels), values = mul(outputs, row), maps = mul(pairs, row);
  const auto means = method == P::Replicas ? values : 0;
  P p{method, 0, 0, 0, add(maps, means), 0, {}};
  if (method != P::Probes && method != P::Replicas && checks >= 0) {
    // The seed and (if requested) diagnostic direction accompany the
    // gradients. Include a factor application, two for a scalar cross term.
    const auto fixed = add(add(maps, values), add(diagnostic ? values : 0,
                            mul(voxels == 1 && joint && outputs > 1 ? 2 : 1, largest)));
    const int64_t slots = source ? std::max<int64_t>(0, room - fixed) / source : outputs;
    const auto live = joint ? std::min(outputs, std::max<int64_t>(2, slots)) : 1;
    if (joint) {
      for (int64_t a = 0; a < outputs;) {
        const auto b = outputs - a <= live ? outputs : a + live - 1;
        p.panels.emplace_back(a, b);
        p.pulls += outputs - a;
        a = b;
      }
    } else {
      p.pulls = outputs;
    }
    if (method == P::Gradients || (p.pulls <= draws && checks <= draws - p.pulls)) {
      p.method = P::Gradients;
      p.checks = checks;
      p.live = live;
      p.working = add(fixed, mul(live, source));
      return p;
    }
  }
  if (method == P::Gradients)
    throw std::invalid_argument("nonlocal gradient covariance");
  if (method == P::Auto)
    p.method = P::Probes;
  p.panels.clear();
  p.pulls = p.method == P::Probes ? 1 : 0; // one recorded pullback, reused for all draws
  // Whole-source upper estimate before indexed draws, not the opaque
  // program's own graph, allocator, or operator scratch.
  p.working = add(add(p.moments, values), source);
  if (p.method == P::Probes)
    p.working = add(p.working, add(source, values));
  return p;
}

} // namespace mrlang::budget

#endif
