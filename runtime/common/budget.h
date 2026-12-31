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

} // namespace mrlang::budget

#endif
