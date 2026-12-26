// The fastest gradient along a k-space path, under limits that vary along it.
//
// The path is geometry: where the readout goes, not how fast.  The sweep
// finds how fast.  It walks the path backwards from its end and records, at
// every place, the largest gradient from which the end can still be reached;
// then it walks forwards, taking at each step the largest gradient the slew
// limit allows, held under what the backward walk recorded.  Every step needs
// the step before it, so the walk is one recursion in time and is written by
// hand; what varies between designs is the limits it reads.
//
// shape() makes the limits vary along the path: the slew limit is lowered
// before the samples where a nerve model passes its target, and the amplitude
// limit where the waveform's spectrum fails a forbidden band; then the sweep
// runs again.  The waveform that results passes a model, not a scanner: the
// scanner's own stimulation and resonance checks decide.
//
// Adapted from pypulseqpp (MIT, Matteo Cencini; third_party/pypulseqpp),
// src/cpp/bindings/shaped_mag.cpp and shaped_mag.h, which restate the sweep
// of MRArbGrad's Mag::solve (MIT, Copyright 2026 Rui Luo;
// third_party/MRArbGrad) with its two limits read along the path.  The
// arithmetic is kept, so the same path under the same limits gives the same
// waveform.

#ifndef MRLANG_DESIGN_SWEEP_H
#define MRLANG_DESIGN_SWEEP_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "path.h"
#include "pns.h"
#include "spectrum.h"

namespace mrlang_design {

/// A limit along the path: values at increasing arc lengths, linear between
/// them, held past the ends.  It reads the vectors it is given, where
/// pypulseqpp's holds copies of them, and it looks for a place from the place
/// it was asked for last, where pypulseqpp's bisects: a sweep asks for
/// neighbouring places, and the interval found is the same.
struct PathLimit {
  const std::vector<double> &at;
  const std::vector<double> &value;
  mutable size_t last = 1;

  double operator()(double p) const {
    if (at.size() == 1 || p <= at.front())
      return value.front();
    if (p >= at.back())
      return value.back();
    // The first place past p, as std::upper_bound finds it.
    size_t i = std::min(last, at.size() - 1);
    while (at[i] <= p)
      ++i;
    while (at[i - 1] > p)
      --i;
    last = i;
    const double w = (p - at[i - 1]) / (at[i] - at[i - 1]);
    return value[i - 1] + w * (value[i] - value[i - 1]);
  }
};

struct Solved {
  /// One sample per raster interval, in the path's unit per second.
  Wave gradient;
  /// Arc length reached at each gradient sample's end.
  std::vector<double> arc;
};

namespace sweep {

inline double curvature_radius(const Path &path, double p) {
  const V3 d1 = path.direction(p), d2 = path.second(p);
  const double bend = norm(cross(d1, d2));
  return bend > 0.0 ? std::pow(norm(d1), 3.0) / bend : 1e300;
}

/// The largest gradient norm reachable from g along the path direction at p
/// within one step of slew s.
inline void reach(const Path &path, double p, double sign, const V3 &g, double s, double dt,
                  V3 *unit, double *reached) {
  const V3 dkdp = path.direction(p);
  *unit = dkdp / (norm(dkdp) * sign);
  const double b = -2.0 * inner(g, *unit);
  const double c = inner(g, g) - (s * dt) * (s * dt);
  const double delta = b * b - 4.0 * c;
  *reached = std::fabs((-b + (delta < 0.0 ? 0.0 : std::sqrt(delta))) / 2.0);
}

inline double step_arc(const Path &path, const V3 &g, double dt, double p, double sign) {
  const double l = norm(g) * dt;
  const double k1 = 1.0 / (norm(path.direction(p)) * sign);
  const double k2 = 1.0 / (norm(path.direction(p + k1 * l)) * sign);
  return l * 0.5 * (k1 + k2);
}

inline double bound(const Path &path, const PathLimit &slew, const PathLimit &grad, double p,
                    double reached) {
  reached = std::min(reached, grad(p));
  return std::min(reached, std::sqrt(slew(p) * curvature_radius(path, p)));
}

} // namespace sweep

/// Solve the sweep over `path`.  Each step's slew bound is `slew(p)` and its
/// amplitude bound `grad(p)`, beside the curvature bound sqrt(slew(p) R(p)).
/// `g0` and `g1` are the amplitudes to start and end at.  False when it fails.
inline bool solve(const Path &path, const PathLimit &slew, const PathLimit &grad, double dt,
                  long oversampling, double g0, double g1, Solved *out) {
  using namespace sweep;
  const double p0 = path.begin(), p1 = path.end();
  const double h = dt / static_cast<double>(oversampling);
  const double span = std::fabs(p1 - p0);
  const size_t most = 50000000;

  // Backward from the end: the largest norm from which the end is still
  // reachable, at every arc length.
  std::vector<double> back_p{p1}, back_norm;
  {
    V3 unit = path.direction(p1);
    unit = unit / -norm(unit);
    V3 g = unit * bound(path, slew, grad, p1, g1);
    back_norm.push_back(norm(g));
    for (;;) {
      const double p = back_p.back();
      double reached = 0.0;
      reach(path, p, -1.0, g, slew(p), h, &unit, &reached);
      g = unit * bound(path, slew, grad, p, reached);
      const double next = p + step_arc(path, g, h, p, -1.0);
      if (std::fabs(p - p1) >= (1.0 - 1e-6) * span)
        break;
      back_p.push_back(next);
      back_norm.push_back(norm(g));
      if (back_p.size() > most)
        return false;
    }
  }
  std::reverse(back_p.begin(), back_p.end());
  std::reverse(back_norm.begin(), back_norm.end());
  const PathLimit backward{back_p, back_norm};

  // Forward, held under the backward one.
  std::vector<double> fore_p{p0};
  {
    V3 unit = path.direction(p0);
    unit = unit / norm(unit);
    V3 g = unit * std::min(bound(path, slew, grad, p0, g0), backward(p0));
    for (;;) {
      const double p = fore_p.back();
      double reached = 0.0;
      reach(path, p, 1.0, g, slew(p), h, &unit, &reached);
      reached = std::min(reached, backward(p));
      g = unit * reached;
      const double next = p + step_arc(path, g, h, p, 1.0);
      if (std::fabs(p - p0) >= (1.0 - 1e-6) * span)
        break;
      fore_p.push_back(next);
      if (fore_p.size() > most)
        return false;
    }
  }

  // One raster sample per `oversampling` steps, the gradient as the k-space
  // step between them.
  std::vector<double> arc;
  for (size_t i = 0; i < fore_p.size(); ++i)
    if (static_cast<long>(i) % oversampling == oversampling / 2)
      arc.push_back(fore_p[i]);
  out->gradient.clear();
  out->arc.clear();
  for (size_t i = 1; i < arc.size(); ++i) {
    out->gradient.push_back((path.at(arc[i]) - path.at(arc[i - 1])) / dt);
    out->arc.push_back(arc[i]);
  }
  return out->gradient.size() >= 2;
}

/// Root-sum-square nerve response at each sample of `g` (rows of x y z, in
/// tesla per metre times `gamma`) on a raster of dt, played from rest.
inline std::vector<double> nerve_norm(const NerveModel &model, const double *g, int64_t n,
                                      double dt, double gamma) {
  std::vector<double> r(static_cast<size_t>(n) * 3), total(static_cast<size_t>(n));
  const double to_slew = 1.0 / (dt * gamma);
  model.axes(dt, [&](int axis, const auto &m) {
    response(m, g + axis, n, 3, to_slew, r.data() + axis, nullptr);
  });
  for (int64_t i = 0; i < n; ++i)
    total[i] =
        std::sqrt(r[3 * i] * r[3 * i] + r[3 * i + 1] * r[3 * i + 1] + r[3 * i + 2] * r[3 * i + 2]);
  return total;
}

/// A band the waveform is held out of: frequencies in Hz, tolerance as a
/// gradient amplitude in the path's unit per second.
struct Band {
  double f_min, f_max, tolerance;
};

struct Shaping {
  double max_slew = 0.0, max_grad = 0.0, dt = 10e-6;
  /// A lower gradient limit at each sample of the path, or null: the limit
  /// along the path is the lower of this, linear between samples, and
  /// `max_grad`.  Not in pypulseqpp; a VERSE pulse's peak B1 is such a limit
  /// (Lee, Lustig, Grissom and Pauly, MRM 61:1471, 2009).
  const double *grad_cap = nullptr;
  long oversampling = 8;
  bool start_at_zero = true, end_at_zero = true;
  /// Nerve model the waveform is held under, at `pns_target` of its
  /// threshold; none when null.
  const NerveModel *model = nullptr;
  double pns_target = 1.0;
  /// Path units per tesla (Hz per tesla for a path in cycles per metre).
  double gamma = 42.576e6;
  std::vector<Band> bands;
  /// Window (s) the waveform's spectrum is read over, on every axis.
  double spectrum_window = 20e-3;
  /// Line amplitude (path unit per second) a band with no tolerance may not exceed.
  double spectrum_floor = 0.0;
  /// Line amplitude a band with a tolerance must hold before its tolerance applies.
  double spectrum_line = 0.0;
  /// Half-width (Hz) a failing band is first widened by, and then added each read.
  double widen_first = 50.0, widen_step = 25.0;
  /// Spectrum reads before the design with the fewest failing windows is kept.
  int band_rounds = 12;
  /// Slew is never lowered below this fraction of `max_slew`.
  double slew_floor = 0.25;
  /// Spans (s) a lowered slew limit and a band's amplitude cap are eased over.
  double slew_ease = 0.2e-3, band_ease = 2e-3;
  /// Solves per spectrum read.
  int rounds = 8;
};

namespace sweep {

constexpr double PI = 3.14159265358979323846;
/// A response this close to the target is not lowered again, which ends the
/// rounds the raster's quantisation would otherwise keep alive.
constexpr double PNS_SLACK = 1.01;

/// The worst nerve response over the ways a rotation can lay the waveform on
/// the axes: an axis-dependent model is read with the gradient on each
/// cyclic assignment of axes.
inline std::vector<double> nerve_response(const Wave &g, const Shaping &shaping) {
  const NerveModel &model = *shaping.model;
  const int64_t n = static_cast<int64_t>(g.size());
  std::vector<double> axes(static_cast<size_t>(n) * 3), worst;
  for (int shift = 0; shift < (model.alike() ? 1 : 3); ++shift) {
    for (int64_t i = 0; i < n; ++i)
      for (int a = 0; a < 3; ++a)
        axes[3 * i + (a + shift) % 3] = g[i][a];
    std::vector<double> r = nerve_norm(model, axes.data(), n, shaping.dt, shaping.gamma);
    if (worst.empty())
      worst = std::move(r);
    else
      for (int64_t i = 0; i < n; ++i)
        worst[i] = std::max(worst[i], r[i]);
  }
  return worst;
}

/// Rotation frequency of the gradient vector at each sample, in Hz.
inline std::vector<double> rotation_frequency(const Wave &g, double dt) {
  std::vector<double> f(g.size(), 0.0);
  for (size_t n = 1; n + 1 < g.size(); ++n) {
    const V3 dg = (g[n + 1] - g[n - 1]) / (2.0 * dt);
    const double m2 = inner(g[n], g[n]);
    if (m2 > 0.0)
      f[n] = norm(cross(g[n], dg)) / (2.0 * PI * m2);
  }
  return f;
}

/// Lowers `limit` at the grid points between arcs `lo` and `hi` to `value`.
inline void lower(const std::vector<double> &grid, std::vector<double> *limit, double lo, double hi,
                  double value) {
  auto first = std::lower_bound(grid.begin(), grid.end(), std::min(lo, hi));
  auto last = std::upper_bound(grid.begin(), grid.end(), std::max(lo, hi));
  if (first != grid.begin())
    --first;
  if (last == grid.end())
    --last;
  for (auto it = first; it <= last; ++it) {
    double &v = (*limit)[static_cast<size_t>(it - grid.begin())];
    v = std::min(v, value);
  }
}

/// Running minimum, then running mean, over `width` samples centred on each:
/// every value ends at or below the one it replaces, and the result changes
/// by at most the step it eases over `width` samples.
inline std::vector<double> ease(const std::vector<double> &target, long width) {
  const size_t n = target.size();
  if (width < 2 || n < 2)
    return target;
  const size_t half = static_cast<size_t>(width / 2);
  std::vector<double> low(n), sum(n + 1, 0.0), eased(n);
  for (size_t i = 0; i < n; ++i) {
    const size_t from = i > half ? i - half : 0, to = std::min(n - 1, i + half);
    low[i] = *std::min_element(target.begin() + static_cast<std::ptrdiff_t>(from),
                               target.begin() + static_cast<std::ptrdiff_t>(to) + 1);
  }
  for (size_t i = 0; i < n; ++i)
    sum[i + 1] = sum[i] + low[i];
  for (size_t i = 0; i < n; ++i) {
    const size_t from = i > half ? i - half : 0, to = std::min(n - 1, i + half);
    eased[i] = (sum[to + 1] - sum[from]) / static_cast<double>(to + 1 - from);
  }
  return eased;
}

/// Lowers `limit` along the stretch each sample plays to the eased `target`,
/// where that is below what the limit holds there.
inline void lower_eased(const std::vector<double> &target, const std::vector<double> &arc,
                        const std::vector<double> &grid, long width, double floor,
                        std::vector<double> *limit) {
  // What the limit held before any of it is lowered here.
  const std::vector<double> before = *limit;
  const PathLimit was{grid, before};
  const std::vector<double> eased = ease(target, width);
  for (size_t j = 0; j < eased.size(); ++j)
    if (eased[j] < was(arc[j]))
      lower(grid, limit, arc[j ? j - 1 : 0], arc[std::min(j + 1, arc.size() - 1)],
            std::max(floor, eased[j]));
}

/// Lowers the slew limit over the window before every sample whose nerve
/// response passes the target, by the ratio it passes it by; true when any is.
inline bool lower_slew_for_nerve(const Wave &g, const std::vector<double> &arc,
                                 const std::vector<double> &grid, const Shaping &shaping,
                                 long window, long width, double floor, std::vector<double> *slew) {
  const size_t n = g.size();
  const std::vector<double> r = nerve_response(g, shaping);
  std::vector<double> factor(n, 1.0);
  bool lowered = false;
  for (size_t i = 0; i < n; ++i)
    if (r[i] > PNS_SLACK * shaping.pns_target) {
      lowered = true;
      const size_t from = i > static_cast<size_t>(window) ? i - window : 0;
      for (size_t j = from; j <= i; ++j)
        factor[j] = std::min(factor[j], shaping.pns_target / r[i]);
    }
  if (!lowered)
    return false;
  const PathLimit was{grid, *slew};
  std::vector<double> target(n);
  for (size_t j = 0; j < n; ++j) {
    target[j] = was(arc[j]);
    if (factor[j] >= 1.0)
      continue;
    const double played = norm(g[j] - (j ? g[j - 1] : V3{})) / shaping.dt;
    const double held = std::min(target[j], std::max(played, floor));
    target[j] = std::max(floor, held * factor[j]);
  }
  lower_eased(target, arc, grid, width, floor, slew);
  return true;
}

/// Caps the amplitude limit where a gradient above a band's tolerance rotates
/// at a frequency in the band, widened by `widen` (negative for a band not
/// held), to the amplitude that rotates just below it; returns the samples
/// found in a band.
inline size_t cap_for_bands(const Wave &g, const std::vector<double> &arc,
                            const std::vector<double> &grid, const Shaping &shaping,
                            const std::vector<double> &widen, long width,
                            std::vector<double> *grad) {
  const std::vector<double> f = rotation_frequency(g, shaping.dt);
  const PathLimit was{grid, *grad};
  std::vector<double> target(g.size());
  for (size_t j = 0; j < g.size(); ++j)
    target[j] = was(arc[j]);
  size_t hits = 0;
  for (size_t b = 0; b < shaping.bands.size(); ++b) {
    if (widen[b] < 0.0)
      continue;
    const Band &band = shaping.bands[b];
    const double below = band.f_min - widen[b];
    if (below <= 0.0)
      continue;
    for (size_t j = 0; j < g.size(); ++j) {
      const double amplitude = norm(g[j]);
      if (f[j] <= below || f[j] >= band.f_max + widen[b] || amplitude <= band.tolerance)
        continue;
      ++hits;
      target[j] = std::min(target[j], 0.98 * amplitude * below / f[j]);
    }
  }
  if (hits)
    lower_eased(target, arc, grid, width, 0.0, grad);
  return hits;
}

/// The bands as the spectrum is read against them, every band on every axis.
inline std::vector<ForbiddenBand> guarded(const Shaping &shaping) {
  std::vector<ForbiddenBand> bands;
  for (const Band &band : shaping.bands) {
    ForbiddenBand one;
    one.f_min = band.f_min;
    one.f_max = band.f_max;
    one.threshold = band.tolerance > 0.0 ? shaping.spectrum_line : shaping.spectrum_floor;
    one.gradient_limit = band.tolerance > 0.0 ? band.tolerance : 0.0;
    bands.push_back(one);
  }
  return bands;
}

inline SpectrumOptions reading(const Shaping &shaping) {
  SpectrumOptions options;
  options.window = shaping.spectrum_window;
  options.stride = 0.5 * shaping.spectrum_window;
  return options;
}

/// The limits along the path a design is solved under, lowered from read to
/// read.
struct Design {
  const Path &path;
  const Shaping &shaping;
  std::vector<double> grid, slew, grad;
  /// Per band, how far it is widened on each side (Hz); negative while not held.
  std::vector<double> widen;
  std::vector<double> arc;
  double floor;
  long window, slew_width, band_width;
  /// Reads the spectrum of each design; made at the first reading, once, for
  /// its tables.
  std::unique_ptr<BandReader> spectrum;
  std::vector<ForbiddenBand> bands;

  Design(const Path &p, const Shaping &s, size_t samples)
      : path(p), shaping(s), widen(s.bands.size(), -1.0), floor(s.slew_floor * s.max_slew),
        slew_width(std::lround(s.slew_ease / s.dt)), band_width(std::lround(s.band_ease / s.dt)),
        bands(guarded(s)) {
    // Arc lengths from the path's start to its end, at least 64 of them.
    const double p0 = path.begin(), p1 = path.end();
    const size_t points = std::max<size_t>(samples, 64);
    grid.resize(points);
    for (size_t i = 0; i < points; ++i)
      grid[i] = p0 + (p1 - p0) * static_cast<double>(i) / static_cast<double>(points - 1);
    slew.assign(points, s.max_slew);
    grad.assign(points, s.max_grad);
    if (s.grad_cap) {
      const std::vector<double> &places = path.places();
      const std::vector<double> cap(s.grad_cap, s.grad_cap + places.size());
      const PathLimit cap_at{places, cap};
      for (size_t i = 0; i < points; ++i)
        grad[i] = std::min(grad[i], cap_at(grid[i]));
    }
    // Samples of the past three chronaxies (1 ms under SAFE), the stretch a
    // response is lowered over.
    window = 0;
    if (s.model)
      window = std::lround(
          (s.model->kind == NerveModel::CHRONAXIE ? 3.0 * s.model->chronaxie_time() : 1e-3) / s.dt);
  }

  /// The swept gradient with its ramps from and to zero, and the arc each
  /// sample reaches.
  bool played(Wave *g) {
    const PathLimit slew_at{grid, slew}, grad_at{grid, grad};
    Solved solved;
    if (!solve(path, slew_at, grad_at, shaping.dt, shaping.oversampling,
               shaping.start_at_zero ? 0.0 : shaping.max_grad,
               shaping.end_at_zero ? 0.0 : shaping.max_grad, &solved))
      return false;
    g->clear();
    arc.clear();
    if (shaping.start_at_zero) {
      ramp_front(g, solved.gradient.front(), V3{}, slew_at(solved.arc.front()), shaping.dt);
      arc.assign(g->size(), solved.arc.front());
    }
    g->insert(g->end(), solved.gradient.begin(), solved.gradient.end());
    arc.insert(arc.end(), solved.arc.begin(), solved.arc.end());
    if (shaping.end_at_zero) {
      Wave ramp;
      ramp_back(&ramp, solved.gradient.back(), V3{}, slew_at(solved.arc.back()), shaping.dt);
      g->insert(g->end(), ramp.begin(), ramp.end());
      arc.insert(arc.end(), ramp.size(), solved.arc.back());
    }
    return true;
  }

  /// Solves under the limits and lowers them, round by round, until neither
  /// the nerve response nor a held band lowers them again.
  bool settle(Wave *gradient, int *rounds) {
    size_t last_hits = SIZE_MAX;
    for (int round = 1;; ++round) {
      ++*rounds;
      if (!played(gradient))
        return false;
      if (round >= shaping.rounds)
        return true;
      const bool lowered =
          shaping.model != nullptr &&
          lower_slew_for_nerve(*gradient, arc, grid, shaping, window, slew_width, floor, &slew);
      const size_t hits = hold_bands(*gradient);
      const bool bands_settled = hits == 0 || hits >= last_hits;
      last_hits = hits;
      if (!lowered && bands_settled)
        return true;
    }
  }

  size_t hold_bands(const Wave &gradient) {
    return cap_for_bands(gradient, arc, grid, shaping, widen, band_width, &grad);
  }

  /// Widens every band `gradient` fails and returns its failing windows.
  int64_t widen_failing(const Wave &gradient) {
    if (!spectrum)
      spectrum = std::make_unique<BandReader>(shaping.dt, reading(shaping));
    const std::vector<int64_t> found = spectrum->failing(gradient, bands);
    int64_t total = 0;
    for (size_t b = 0; b < found.size(); ++b) {
      if (found[b] == 0)
        continue;
      total += found[b];
      widen[b] = widen[b] < 0.0 ? shaping.widen_first : widen[b] + shaping.widen_step;
    }
    return total;
  }
};

} // namespace sweep

/// Time-optimal gradient along the path through `samples`, whose slew is
/// lowered locally where the waveform's nerve response passes the target and
/// which is held out of every band its spectrum fails.  Returns the passing
/// design, or the one with the fewest failing windows (then the shortest)
/// after `band_rounds` reads; `rounds` counts the sweeps.
inline bool shape(const Wave &samples, const Shaping &shaping, Wave *gradient, int *rounds) {
  const Path path(samples);
  sweep::Design design(path, shaping, samples.size());
  *rounds = 0;
  if (shaping.bands.empty())
    return design.settle(gradient, rounds);
  Wave best;
  int64_t best_failing = 0;
  for (int read = 0; read < std::max(1, shaping.band_rounds); ++read) {
    if (!design.settle(gradient, rounds))
      return false;
    const int64_t found = design.widen_failing(*gradient);
    if (best.empty() || found < best_failing ||
        (found == best_failing && gradient->size() < best.size())) {
      best = *gradient;
      best_failing = found;
    }
    if (found == 0)
      break;
    design.hold_bands(*gradient);
  }
  *gradient = best;
  return true;
}

} // namespace mrlang_design

#endif
