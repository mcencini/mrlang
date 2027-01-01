// The time the passes of an operator (counts.h) take on a card.  Part of the planner.
//
// The roofline model's form (Williams et al. 2009), a time for the bytes and one for
// the arithmetic, summed as in Halide's cost model
// (src/autoschedulers/adams2019/cost_model_generator.cpp).

#ifndef MRLANG_COMMON_CARD_H
#define MRLANG_COMMON_CARD_H

#include <algorithm>
#include <vector>

#include "counts.h"

namespace mrlang::card {

/// What a card does in a second, or holds.
struct Machine {
  double memory;       // bytes read or written, too many for the cache
  double cache;        // the same, within the last cache
  double holds;        // bytes of that cache
  double library;      // points x log2(length), library transform along the last axis
  double apart;        // the same along other axes alone
  double lines;        // the same inside a line kernel
  double launch;       // seconds a call costs
  double products = 0; // products between transforms; 0: as the cache gives them
  double fast = 0;     // as `lines`, with cuFFTDx inside; 0: no better
  double folds = 0;    // products of a fold's kernel; 0: as the lines give them
  double crossing = 6e9; // bytes from page-locked host memory, PCIe 3.0 x8
  double processors = 0; // that run blocks; 0: not known

  counts::Resources resources = {};

  Machine complete() const {
    Machine m = *this;
    m.fast = fast ? fast : lines;
    m.products = products ? products : cache / 24;
    m.folds = folds ? folds : lines;
    return m;
  }
};

/// The arithmetic of planes that stay in the cache, against that of lines on their way
/// through memory: these wait for the memory, those for each other's shared memory.  A40,
/// 4 coefficients: 32 coils of 384 x 192 told 2.1 ms without, took 3.0.
constexpr double PLANE = 2;

/// The time the passes take on a card.
inline double seconds(const std::vector<counts::Pass> &passes, const Machine &m) {
  double total = 0;
  for (const counts::Pass &p : passes) {
    if (p.meanwhile) {
      total += std::max(p.moved / m.memory, PLANE * p.work / m.lines) + p.calls * m.launch;
      continue;
    }
    // The part of the data that is still in the cache when it is needed again: all of
    // it up to the cache's size, none from twice that on.
    double kept = std::clamp(2.0 - p.flight / m.holds, 0.0, 1.0);
    // A line kernel's launch finds nothing there: its lines lie across those the one
    // before has written.  With this the formula's picks lose 2 % on average on the
    // A40, 6 % without, when it took 2-D images coil by coil through line kernels.
    if (p.work && !p.library)
      kept = 0;
    const double bytes = p.moved * ((1.0 - kept) / m.memory + kept / m.cache) + p.again / m.cache;
    const double rate = !p.library ? m.lines : p.apart ? m.apart : m.library;
    const double steps = p.work / rate + (p.folds ? p.folds / m.folds : p.points / m.products);
    // Samples found by a table: two divisions and two reads for each, while the memory works.
    const double finds = p.gathered / m.folds;
    total += std::max(bytes + steps, finds) / p.fill + p.calls * m.launch;
  }
  return total;
}

/// What one application takes in a generated kernel beside its passes, once for all
/// coils.  On 416 timings of the A40 it takes the first pick from the fastest way in 79
/// of 89 choices to 83: small flat images were told up to 0.09 ms too fast.
constexpr double GENERATED = 9e-5;

} // namespace mrlang::card

#endif
