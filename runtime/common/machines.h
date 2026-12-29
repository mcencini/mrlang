// Machines the planner knows without asking them, and what the passes of real
// operators reach of a machine's raw speeds.  The numbers in the tables are written
// by tools/fit_cost.py (--write), from the timings in bench/; the speeds of the
// machine in use come from its own probes (src/mrlang/_choices.py, `raw` and
// `processor`), which the wisdom file keeps.

#ifndef MRLANG_COMMON_MACHINES_H
#define MRLANG_COMMON_MACHINES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "card.h"
#include "host.h"

namespace mrlang::machines {

using card::Machine;
using host::Processor;
using host::Reached;

// --- cards --------------------------------------------------------------------------

/// Raw speeds by name, for a start without measuring.
struct Card {
  const char *name;
  Machine raw;
};
inline const std::vector<Card> CARDS = {
    {"NVIDIA A40",
     {/* memory */ 5.53e11, /* cache */ 6.1e11, /* holds */ 6 << 20, /* library */ 3.0e11,
      /* apart */ 2.22e11, /* lines */ 1.37e11, /* launch */ 6.3e-6, /* products */ 0,
      /* fast */ 0, /* folds */ 0, /* crossing */ 2.449e10, /* processors */ 84}},
};

/// The part of each raw speed that real operators reach, by the fields of `Machine`: a
/// speed is multiplied by it, a launch goes so many times as fast.  From
/// bench/timings.jsonl.
constexpr Machine CARD_REACHED{
    /* memory */ 1.01,
    /* cache */ 2.03,
    /* holds */ 1,
    /* library */ 9.63,
    /* apart */ 0.145,
    /* lines */ 13.6,
    /* launch */ 1.22,
    /* products */ 52.6,
    /* fast */ 30.6,
    /* folds */ 0.35,
    /* crossing */ 1.03,
    /* processors */ 1,
};

/// What passes of real operators do in a second, on a card with these raw speeds.
inline Machine scaled(const Machine &raw, const Machine &reached) {
  Machine m = raw.complete();
  for (double Machine::*speed :
       {&Machine::memory, &Machine::cache, &Machine::holds, &Machine::library, &Machine::apart,
        &Machine::lines, &Machine::products, &Machine::fast, &Machine::folds, &Machine::crossing})
    m.*speed *= reached.*speed;
  m.launch /= reached.launch;
  return m;
}

// --- processors ---------------------------------------------------------------------

/// How many times what a probe takes the same takes in real operators.  From
/// bench/timings-cpu.jsonl.gz.
constexpr Reached HOST_REACHED{
    /* moving */ 0.71,
    /* along */ 0.87,
    /* across */ 1.51,
    /* within */ 1.03,
    /* mixed */ 1.71,
    /* paired */ 1.51,
    /* turned */ 0.913,
    /* region */ 2.22,
    /* fresh */ 1.11,
    /* huge */ 0.00724,
};

/// Bytes a second over 16, 32, ... 256 MiB.
inline host::Curve by_size(const std::vector<double> &rates) {
  host::Curve found;
  double size = 16 << 20;
  for (double rate : rates) {
    found.push_back({size, rate});
    size *= 2;
  }
  return found;
}

/// An AMD EPYC 7763 as GitHub lends it, two cores of two threads each, by the threads
/// in use (medians of three machines, bench/timings-cpu.jsonl.gz): what is taken where
/// nothing may be measured, with as many threads.
inline Processor shipped(int64_t threads, cost::Library library, bool wide) {
  struct Asked {
    int64_t threads;
    std::vector<double> moving;
    double along, fresh, region;
  };
  static const std::vector<Asked> asked = {
      {1, {76e9, 51e9, 40e9, 34e9, 31e9}, 0.99, 2.4e9, 2.9e-6},
      {2, {146e9, 93e9, 54e9, 43e9, 39e9}, 0.54, 4.0e9, 2.9e-6},
      {4, {145e9, 76e9, 48e9, 44e9, 39e9}, 0.51, 4.8e9, 5.0e-6},
  };
  auto away = [&](const Asked &a) { return std::abs(std::log(double(a.threads) / threads)); };
  const Asked &near = *std::min_element(
      asked.begin(), asked.end(),
      [&](const Asked &a, const Asked &b) { return away(a) < away(b); });
  const double along = near.along * (double(near.threads) / threads);
  Processor m;
  m.moving = by_size(near.moving);
  m.moving_alone = by_size(asked[0].moving);
  m.along = m.within = along;
  m.across = 1.04 * near.along * (double(near.threads) / threads);
  m.along_alone = asked[0].along;
  m.fresh = near.fresh;
  m.region = near.region;
  m.threads = threads;
  m.library = library;
  m.wide = wide;
  return m;
}

// --- trials -------------------------------------------------------------------------

/// Two ways are timed where the formula has them within this factor: about twice what
/// it is off by on encodings it was not fitted to.
constexpr double CLOSE = 1.6;
/// And whatever the formula says as long as the trial takes less than this many seconds:
/// small operators, where it is least accurate.
constexpr double CHEAP = 0.1;
/// Not where that would take longer than this many seconds (FFTW stops at two,
/// FFTW_TIME_LIMIT).
constexpr double PATIENCE = 2.0;

/// The ways worth a trial by their predicted seconds, the fastest first, as many as there is
/// patience for; that one alone where the others are too far behind or a trial of two would
/// take too long.  A way more never costs a faster one its trial (GPT, issue 412): the fast
/// ones are cheap together, however long the last one takes.  `runs`: how often a trial
/// runs each.
inline std::vector<int> near(const std::vector<double> &seconds, int64_t runs) {
  std::vector<int> order(seconds.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return seconds[a] < seconds[b]; });
  std::vector<int> close;
  double took = 0;
  for (int i : order) {
    took += seconds[i];
    if (runs * took >= CHEAP &&
        (seconds[i] >= CLOSE * seconds[order[0]] || runs * took >= PATIENCE))
      break;
    close.push_back(i);
  }
  if (close.empty() && !order.empty())
    close.push_back(order[0]);
  return close;
}

/// A leaner way is worth this much time, as among schedules (`schedules::SLOWER`), where
/// it saves more than this many bytes.
constexpr double SLOWER = 1.05;
constexpr int64_t SMALL = 32 << 20;

/// Which way runs, by the seconds and the bytes each takes: of those within a twentieth
/// of the fastest the leanest.  Four cores, normal product of 4 volumes of 128^3 with 8
/// coils: 283 ms and 384 MiB a coil to a thread, 227 ms and 64 MiB by lines, predicted
/// within one part in 200 of each other.
inline int taken(const std::vector<double> &seconds, const std::vector<int64_t> &held) {
  if (seconds.empty() || held.size() != seconds.size())
    throw std::invalid_argument("each way takes some time and some memory");
  const int first =
      int(std::min_element(seconds.begin(), seconds.end()) - seconds.begin());
  int best = first;
  for (std::size_t i = 0; i < seconds.size(); ++i)
    if (seconds[i] <= SLOWER * seconds[first] && held[i] + SMALL < held[first] &&
        held[i] < held[best])
      best = int(i);
  return best;
}

} // namespace mrlang::machines

#endif
