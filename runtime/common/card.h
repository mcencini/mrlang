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

  Machine complete() const {
    Machine m = *this;
    m.fast = fast ? fast : lines;
    m.products = products ? products : cache / 24;
    m.folds = folds ? folds : lines;
    return m;
  }
};

/// The time the passes take on a card.
inline double seconds(const std::vector<counts::Pass> &passes, const Machine &m) {
  double total = 0;
  for (const counts::Pass &p : passes) {
    if (p.meanwhile) {
      total += std::max(p.moved / m.memory, p.work / m.lines) + p.calls * m.launch;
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
    total += p.moved * ((1.0 - kept) / m.memory + kept / m.cache);
    const double rate = !p.library ? m.lines : p.apart ? m.apart : m.library;
    total += p.work / rate + (p.folds ? p.folds / m.folds : p.points / m.products) +
             p.calls * m.launch;
  }
  return total;
}

} // namespace mrlang::card

#endif
