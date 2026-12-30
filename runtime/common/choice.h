// Which least-squares solver: by the sizes alone, or by whole solves on the machine and
// the data that they are for.  Python hands over a function that solves once
// (src/mrlang/_tune_least_squares.py); what is tried, when, and what wins is decided here.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace mrlang::choice {

enum Method : int { LSMR, LSQR, CG, DIRECT, METHODS };
inline const char *name(int m) {
  static const char *const names[] = {"lsmr", "lsqr", "cg", "direct"};
  return names[m];
}

/// Bytes of each iterative solver's vectors, for an image and data of so many.
struct Sizes {
  int64_t of[DIRECT];
  /// `both`: also of the adjoint problem, which a gradient solves by the same method; the
  /// two sets of vectors are live at different times.
  Sizes(int64_t image, int64_t data, bool both)
      : of{5 * image + 2 * data, 4 * image + 2 * data, 4 * image + data} {
    if (both) {
      const Sizes back(data, image, false);
      for (int m = 0; m < DIRECT; ++m)
        of[m] = std::max(of[m], back.of[m]);
    }
  }
};

/// A problem as the choice sees it.
struct Problem {
  int64_t image, data; // bytes
  bool normal;         // CG and direct solves may stand in: allowed, and damped
  bool implicit;       // a gradient solves the adjoint problem as well
  bool card;
  int64_t cap;        // bytes of solver vectors, or negative
  std::string direct; // why there is no direct solve, or empty

  Sizes sizes() const { return {image, data, implicit}; }
  bool fits(int64_t bytes) const { return cap < 0 || bytes <= cap; }
};

struct Chosen {
  int method;
  const char *reason;
};

/// Among the iterative ones, by structure.
inline Chosen iterative(const Problem &p) {
  const Sizes sizes = p.sizes();
  // The card's kernels go from image to image: no pass over all coils' samples.
  if (p.normal && p.card && p.fits(sizes.of[CG]))
    return {CG, "CG runs on the compiled normal product"};
  if (p.normal && !p.fits(sizes.of[LSQR]))
    return {CG, "CG fits the state budget with one data vector"};
  // A tall forward encoding is wide in backward: its shape alone does not favor CG for
  // the pair of solves.
  if (p.normal && !p.implicit && p.data >= 2 * p.image)
    return {CG, "CG saves a data vector for a tall encoding"};
  if (!p.fits(sizes.of[LSMR]))
    return {LSQR, "LSQR saves one image under the state budget"};
  return {LSMR, "LSMR targets the normal residual"};
}

/// Why each method is not eligible (empty: it is), and the one that structure picks.
struct Admitted {
  std::string refused[METHODS];
  int baseline;
  bool any() const {
    return std::any_of(refused, refused + METHODS, [](auto &s) { return s.empty(); });
  }
};
inline Admitted admit(const Problem &p) {
  Admitted out;
  if (!p.normal)
    out.refused[DIRECT] = out.refused[CG] = "needs allow_normal=True and positive damping";
  else if (p.cap >= 0)
    out.refused[DIRECT] = "factor storage is not bounded by the state cap";
  else
    out.refused[DIRECT] = p.direct;
  const Sizes sizes = p.sizes();
  for (int m = 0; m < DIRECT; ++m)
    if (!p.fits(sizes.of[m]) && out.refused[m].empty())
      out.refused[m] = "needs " + std::to_string(sizes.of[m]) + " bytes of solver state";
  out.baseline = out.refused[DIRECT].empty() ? int(DIRECT) : iterative(p).method;
  return out;
}

/// What solves by one method, that looks at its residual every `check` steps, gave.
struct Trial {
  int method;
  int64_t check;
  std::string refused;        // or why it was given up
  std::vector<int64_t> times; // ns
  std::vector<int64_t> steps, back_steps;
  std::vector<double> residuals, back_residuals; // relative
  int64_t peak = -1; // bytes beside the encoding and the data; negative: not known

  bool valid() const { return refused.empty(); }
  int64_t total() const {
    int64_t sum = 0;
    for (int64_t t : times)
      sum += t;
    return sum;
  }
  /// Twice the median, a whole number.
  int64_t middle() const {
    std::vector<int64_t> t = times;
    std::sort(t.begin(), t.end());
    const std::size_t n = t.size();
    return n ? t[(n - 1) / 2] + t[n / 2] : 0;
  }
};

struct Picked {
  int index; // among the trials, or negative
  const char *reason;
};

/// The fastest that repeats, against the choice of structure.
inline Picked pick(const std::vector<Trial> &trials, int baseline, int64_t check) {
  const auto best = [&](auto &&counts) {
    int found = -1;
    for (int i = 0; i < int(trials.size()); ++i)
      if (trials[i].valid() && counts(trials[i]) &&
          (found < 0 || trials[i].middle() < trials[found].middle()))
        found = i;
    return found;
  };
  int at = -1;
  for (int i = 0; i < int(trials.size()); ++i)
    if (trials[i].valid() && trials[i].method == baseline && trials[i].check == check)
      at = i;
  if (at < 0)
    return {best([](const Trial &) { return true; }),
            "lowest median after structural choice failed"};
  const Trial &base = trials[at];
  // Isolated fast solves on a busy machine should not displace a sound plan.
  const auto typical = [&](const Trial &t) {
    if (t.middle() >= base.middle())
      return false;
    std::size_t wins = 0;
    for (std::size_t k = 0; k < std::min(t.times.size(), base.times.size()); ++k)
      wins += t.times[k] < base.times[k];
    return 4 * wins >= 3 * base.times.size();
  };
  if (best(typical) < 0)
    return {at, "kept structural choice after paired trials"};
  // A rare expensive acquisition can erase all of the typical gains: an equal or slower
  // batch cannot pay back the calibration on this mix.
  const int found = best([&](const Trial &t) { return typical(t) && t.total() < base.total(); });
  if (found < 0)
    return {at, "kept structural choice because paired wins did not reduce total time"};
  return {found, "lower total and median, faster in at least 75% of paired trials"};
}

/// One solve's answer.
struct Solved {
  int64_t steps = 0;
  double residual = 0;
  std::string refused; // why it does not count, or empty
};

struct Asked {
  int64_t check;
  bool adaptive; // other intervals between two looks at the residual are tried too
  int rounds, samples;
};

struct Tuned {
  std::vector<Trial> trials;
  int baseline; // among them
  Picked picked{-1, ""};
  int64_t elapsed = 0; // ns
};

/// Times whole solves: one of each to warm up, then `rounds` in an order that is shuffled
/// anew each time, all methods on the same sample in a round.  `on`:
///   solve(method, check, sample, back, Solved &) solves once; false ends everything;
///   clock() in ns; held() bytes in use, whose peak counts from then on; most() that peak.
/// Returns false if a call did.
template <class On>
bool tune(On &on, const Problem &p, const Admitted &admitted, const Asked &asked, Tuned &out) {
  const int64_t start = on.clock();
  auto &trials = out.trials;
  for (int m = 0; m < METHODS; ++m) {
    trials.push_back({m, asked.check, admitted.refused[m]});
    if (m == admitted.baseline)
      out.baseline = m;
  }
  std::mt19937 random(259);
  for (int turn = 0; turn <= asked.rounds; ++turn) {
    const int sample = turn ? (turn - 1) % asked.samples : 0;
    std::vector<int> order(trials.size());
    for (int i = 0; i < int(order.size()); ++i)
      order[i] = i;
    // Not std::shuffle, which differs between standard libraries.
    for (std::size_t i = order.size(); i > 1; --i)
      std::swap(order[i - 1], order[random() % i]);
    for (std::size_t k = 0; k < order.size(); ++k) {
      const int i = order[k];
      if (!trials[i].valid())
        continue;
      const int64_t held = on.held(), before = on.clock();
      Solved there, back;
      const char *phase = "primal";
      if (!on.solve(trials[i].method, trials[i].check, sample, false, there))
        return false;
      if (p.implicit && there.refused.empty()) {
        phase = "adjoint";
        if (!on.solve(trials[i].method, trials[i].check, sample, true, back))
          return false;
      }
      const std::string &refused = there.refused.empty() ? back.refused : there.refused;
      if (!refused.empty()) {
        trials[i].refused =
            std::string(phase) + " on sample " + std::to_string(sample) + ": " + refused;
        continue;
      }
      const int64_t took = on.clock() - before; // the residuals were read: all is done
      if (turn) {
        Trial &t = trials[i];
        t.peak = std::max(t.peak, on.most() - held);
        t.times.push_back(took);
        t.steps.push_back(there.steps), t.residuals.push_back(there.residual);
        if (p.implicit)
          t.back_steps.push_back(back.steps), t.back_residuals.push_back(back.residual);
      } else if (asked.adaptive && trials[i].check == asked.check && trials[i].method != DIRECT) {
        // CG looks at its recursive estimate, which is cheap.  LSQR and LSMR may need two
        // products for a look: fewer for long solves, earlier ones for short solves.
        const int64_t steps = std::max(there.steps, back.steps);
        const int64_t other = trials[i].method == CG || steps <= asked.check ? 1
                              : steps > 2 * asked.check                      ? 2 * asked.check
                                                                             : 0;
        if (other && other != asked.check) {
          order.push_back(int(trials.size())); // warmed up before the timed rounds
          trials.push_back({trials[i].method, other, ""});
        }
      }
      if (on.failed())
        return false;
    }
  }
  out.picked = pick(trials, admitted.baseline, asked.check);
  out.elapsed = on.clock() - start;
  return true;
}

} // namespace mrlang::choice
