// Gradient design on the CPU: the sweep along a k-space path
// (../design/sweep.h), the nerve models with their adjoints (../design/pns.h)
// the reading of forbidden bands (../design/spectrum.h) and the shortest lobe
// with given moments (../design/lobe.h).
//
// A waveform is a few thousand samples and every step of it needs the step
// before, so a waveform runs on one thread; several waveforms run side by
// side.  There is no version for cards.

#include "../design/lobe.h"
#include "../design/pns.h"
#include "../design/remez.h"
#include "../design/slr.h"
#include "../design/spectrum.h"
#include "../design/sweep.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

using namespace mrlang_design;

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

namespace {

const char *nerve(int kind, const double *c, const double *g, const double *weight, int64_t count,
                  int64_t n, double dt, double *out) {
  if (kind != NerveModel::SAFE && kind != NerveModel::CHRONAXIE)
    return "the nerve model is SAFE (0) or the chronaxie model (1)";
  if (!(dt > 0.0) || n < 0 || count < 0)
    return "the raster must be positive";
  const NerveModel model{kind, c};
  const double to_slew = 1.0 / dt;
  bool failed = false;
#pragma omp parallel for schedule(static) if (count > 1)
  for (int64_t w = 0; w < count; ++w) {
    try {
      const FlushSubnormals flush;
      const double *const gw = g + w * n * 3;
      double *const ow = out + w * n * 3;
      std::vector<double> keep;
      model.axes(dt, [&](int axis, const auto &m) {
        if (!weight) {
          response(m, gw + axis, n, 3, to_slew, ow + axis, nullptr);
          return;
        }
        // The adjoint needs the states the response passed through.
        keep.resize(static_cast<size_t>(n) * kept<std::decay_t<decltype(m)>>());
        response(m, gw + axis, n, 3, to_slew, nullptr, keep.data());
        pull(m, gw + axis, weight + w * n * 3 + axis, keep.data(), n, 3, to_slew, ow + axis);
      });
    } catch (const std::bad_alloc &) {
#pragma omp atomic write
      failed = true;
    }
  }
  return failed ? "out of memory" : nullptr;
}

} // namespace

extern "C" {

/// Nerve response of `count` waveforms of `n` samples on the three physical
/// axes (rows of x y z, tesla per metre), per axis and sample, as a fraction
/// of the model's threshold.  Returns null, or what went wrong.
MRLANG_EXPORT const char *mrlang_cpu_design_pns(int kind, const double *model, const double *g,
                                                int64_t count, int64_t n, double dt, double *out) {
  return nerve(kind, model, g, nullptr, count, n, dt, out);
}

/// Adjoint of the above at the waveforms `g`: from the adjoint of the
/// response, `weight`, that of the waveforms, in `out`.
MRLANG_EXPORT const char *mrlang_cpu_design_pns_adjoint(int kind, const double *model,
                                                        const double *g, const double *weight,
                                                        int64_t count, int64_t n, double dt,
                                                        double *out) {
  return nerve(kind, model, g, weight, count, n, dt, out);
}

/// The settings of a sweep, in the order a caller packs them.
enum Setting {
  MAX_SLEW,
  MAX_GRAD,
  RASTER,
  OVERSAMPLING,
  START_AT_ZERO,
  END_AT_ZERO,
  PNS_TARGET,
  GAMMA,
  SPECTRUM_WINDOW,
  SPECTRUM_FLOOR,
  SPECTRUM_LINE,
  WIDEN_FIRST,
  WIDEN_STEP,
  BAND_ROUNDS,
  SLEW_FLOOR,
  SLEW_EASE,
  BAND_EASE,
  ROUNDS,
  SETTINGS
};

/// Time-optimal gradient along the path through `points` samples (rows of
/// x y z), under `settings` (see Setting; the path's unit per second for
/// gradients).  `nerve_kind` is -1 for no nerve model.  `bands` holds
/// `band_count` rows of f_min, f_max (Hz) and tolerance.  `grad_cap` is null
/// or a gradient limit per sample of the path.  On success `*result`
/// holds the waveform, of `*samples` rows, for mrlang_cpu_design_take, and
/// `*rounds` the sweeps it took.
MRLANG_EXPORT const char *mrlang_cpu_design_sweep(const double *path, int64_t points,
                                                  const double *grad_cap, const double *settings,
                                                  int nerve_kind, const double *nerve_model,
                                                  const double *bands, int64_t band_count,
                                                  void **result, int64_t *samples, int *rounds) {
  *result = nullptr;
  *samples = 0;
  *rounds = 0;
  if (points < 4)
    return "a path needs at least four samples";
  if (!(settings[MAX_SLEW] > 0.0) || !(settings[MAX_GRAD] > 0.0) || !(settings[RASTER] > 0.0) ||
      !(settings[OVERSAMPLING] >= 1.0))
    return "the slew limit, the gradient limit, the raster and the oversampling must be positive";
  if (nerve_kind < -1 || nerve_kind > NerveModel::CHRONAXIE)
    return "the nerve model is none (-1), SAFE (0) or the chronaxie model (1)";
  try {
    const FlushSubnormals flush;
    Wave k(static_cast<size_t>(points));
    for (int64_t i = 0; i < points; ++i)
      k[i] = {path[3 * i], path[3 * i + 1], path[3 * i + 2]};
    for (int64_t i = 1; i < points; ++i)
      if (!(norm(k[i] - k[i - 1]) > 0.0))
        return "two neighbouring samples of the path coincide";

    const NerveModel model{nerve_kind, nerve_model};
    Shaping shaping;
    shaping.max_slew = settings[MAX_SLEW];
    shaping.max_grad = settings[MAX_GRAD];
    shaping.grad_cap = grad_cap;
    for (int64_t i = 0; grad_cap && i < points; ++i)
      if (!(grad_cap[i] > 0.0))
        return "the gradient limit along the path must be positive";
    shaping.dt = settings[RASTER];
    shaping.oversampling = static_cast<long>(settings[OVERSAMPLING]);
    shaping.start_at_zero = settings[START_AT_ZERO] != 0.0;
    shaping.end_at_zero = settings[END_AT_ZERO] != 0.0;
    shaping.model = nerve_kind >= 0 ? &model : nullptr;
    shaping.pns_target = settings[PNS_TARGET];
    shaping.gamma = settings[GAMMA];
    for (int64_t b = 0; b < band_count; ++b)
      shaping.bands.push_back({bands[3 * b], bands[3 * b + 1], bands[3 * b + 2]});
    shaping.spectrum_window = settings[SPECTRUM_WINDOW];
    shaping.spectrum_floor = settings[SPECTRUM_FLOOR];
    shaping.spectrum_line = settings[SPECTRUM_LINE];
    shaping.widen_first = settings[WIDEN_FIRST];
    shaping.widen_step = settings[WIDEN_STEP];
    shaping.band_rounds = static_cast<int>(settings[BAND_ROUNDS]);
    shaping.slew_floor = settings[SLEW_FLOOR];
    shaping.slew_ease = settings[SLEW_EASE];
    shaping.band_ease = settings[BAND_EASE];
    shaping.rounds = static_cast<int>(settings[ROUNDS]);

    auto *const gradient = new Wave;
    if (!shape(k, shaping, gradient, rounds)) {
      delete gradient;
      return "the sweep found no waveform along this path";
    }
    *result = gradient;
    *samples = static_cast<int64_t>(gradient->size());
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// Copy the waveform of a sweep into `gradient` (rows of x y z; not copied
/// when null) and free it.
MRLANG_EXPORT void mrlang_cpu_design_take(void *result, double *gradient) {
  Wave *const wave = static_cast<Wave *>(result);
  if (wave && gradient)
    for (size_t i = 0; i < wave->size(); ++i) {
      gradient[3 * i] = (*wave)[i].x;
      gradient[3 * i + 1] = (*wave)[i].y;
      gradient[3 * i + 2] = (*wave)[i].z;
    }
  delete wave;
}

/// Reads the eddy-current time constants of a lobe from `settings`: their
/// number, then the constants.  Null, or what is wrong.
static const char *read_eddies(const double *settings, Lobe *lobe) {
  lobe->eddies = static_cast<int>(settings[0]);
  if (lobe->eddies < 0 || lobe->eddies > 3)
    return "up to three eddy-current time constants are nulled";
  for (int e = 0; e < lobe->eddies; ++e) {
    lobe->eddy[e] = settings[1 + e];
    if (!(lobe->eddy[e] > 0.0))
      return "an eddy-current time constant must be positive";
  }
  return nullptr;
}

/// The parts of a lobe that have moments of their own: how many (up to 4),
/// then for each its start, its end and its time zero (s, on the lobe's time
/// axis) and its moments of order 0, 1, 2 (NaN for one that is free).
static const char *read_parts(const double *asked, Lobe *lobe) {
  lobe->parts = static_cast<int>(asked[0]);
  if (lobe->parts < 0 || lobe->parts > 4)
    return "moments are asked over four parts of a lobe at most";
  for (int w = 0; w < lobe->parts; ++w) {
    const double *const one = asked + 1 + 6 * w;
    Lobe::Part &part = lobe->part[w];
    part.from = one[0];
    part.to = one[1];
    part.zero = one[2];
    for (int order = 0; order < 3; ++order) {
      part.has[order] = !std::isnan(one[3 + order]);
      part.moment[order] = part.has[order] ? one[3 + order] : 0.0;
    }
    if (!(part.to > part.from) || !std::isfinite(part.zero))
      return "a part of a lobe ends after it starts";
  }
  return nullptr;
}

/// The shortest lobe with the `moments` of order 0, 1, 2 (T/m s^(order + 1);
/// NaN for one that is free).  `settings` holds the raster (s), the gradient
/// and slew limits (T/m, T/m/s), the amplitudes before and after the lobe
/// (T/m), whether time is counted from the lobe's end (0 or 1), the axis the
/// nerve model is read on (0, 1, 2; -1 for the largest of the three), the
/// nerve target, the solves per duration, the steps per solve, and a number
/// of samples the lobe is to have exactly (0 for the shortest), then how many
/// eddy-current time constants are nulled (up to 3) and the constants (s),
/// and whether the nerve model is held by cuts (1) or by the slew rule (0),
/// then the parts of the lobe that have moments of their own (read_parts).
/// `nerve_kind` is -1 for no nerve model.  On success `*result` holds the
/// waveform in its x column, of `*samples` rows, for mrlang_cpu_design_take,
/// and `*iterations` the solver's steps over all the durations tried.
MRLANG_EXPORT const char *mrlang_cpu_design_lobe(const double *settings, const double *moments,
                                                 int nerve_kind, const double *nerve_model,
                                                 void **result, int64_t *samples,
                                                 int64_t *iterations) {
  *result = nullptr;
  *samples = 0;
  *iterations = 0;
  Lobe lobe;
  lobe.dt = settings[0];
  lobe.max_grad = settings[1];
  lobe.max_slew = settings[2];
  lobe.start = settings[3];
  lobe.end = settings[4];
  lobe.from_end = settings[5] != 0.0;
  lobe.axis = static_cast<int>(settings[6]);
  lobe.pns_target = settings[7];
  lobe.rounds = static_cast<int>(settings[8]);
  lobe.cuts = settings[15] != 0.0;
  lobe.iterations = static_cast<int>(settings[9]);
  const int64_t exactly = static_cast<int64_t>(settings[10]);
  if (!(lobe.dt > 0.0) || !(lobe.max_grad > 0.0) || !(lobe.max_slew > 0.0))
    return "the raster, the gradient limit and the slew limit must be positive";
  if (exactly < 0 || exactly > lobe.longest)
    return "a lobe has between 1 and 200000 samples";
  if (const char *wrong = read_eddies(settings + 11, &lobe))
    return wrong;
  if (const char *wrong = read_parts(settings + 16, &lobe))
    return wrong;
  if (std::fabs(lobe.start) > lobe.max_grad || std::fabs(lobe.end) > lobe.max_grad)
    return "the amplitudes before and after the lobe must be within the gradient limit";
  if (nerve_kind < -1 || nerve_kind > NerveModel::CHRONAXIE || lobe.axis < -1 || lobe.axis > 2)
    return "the nerve model is none (-1), SAFE (0) or the chronaxie model (1), on axis 0, 1, 2 or "
           "any (-1)";
  if (nerve_kind >= 0 && !(lobe.pns_target > 0.0))
    return "the nerve target must be positive";
  for (int order = 0; order < 3; ++order) {
    lobe.has[order] = !std::isnan(moments[order]);
    lobe.moment[order] = lobe.has[order] ? moments[order] : 0.0;
  }
  const NerveModel model{nerve_kind, nerve_model};
  if (nerve_kind >= 0)
    lobe.model = &model;
  try {
    const FlushSubnormals flush;
    std::vector<double> g;
    if (exactly) {
      if (!lobe::at_length(lobe, exactly, &g, iterations))
        return "no lobe of this many samples meets these moments within these limits";
    } else if (!shortest_lobe(lobe, &g, iterations)) {
      return "no lobe of up to 2 s meets these moments within these limits";
    }
    auto *const wave = new Wave(g.size());
    for (size_t i = 0; i < g.size(); ++i)
      (*wave)[i] = {g[i], 0.0, 0.0};
    *result = wave;
    *samples = static_cast<int64_t>(g.size());
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// Three lobes that end together, one per axis, with the nerve response of
/// the three together held under the target by cuts (../design/lobe.h,
/// shortest_block).  `settings` holds the raster (s), the gradient and slew
/// limits (T/m, T/m/s), whether time is counted from the end (1) or the start
/// (0), the nerve target, the solves per duration and the steps per solve;
/// `axes` holds, for x, y and z, the amplitude before and after the block
/// (T/m), the moments of order 0, 1, 2 (NaN for one that is free) and the
/// parts of its lobe with moments of their own (read_parts): 30 numbers.
/// `*result` holds the block, of `*samples` rows with a column per axis, for
/// mrlang_cpu_design_take.
MRLANG_EXPORT const char *mrlang_cpu_design_lobes(const double *settings, const double *axes,
                                                  int nerve_kind, const double *nerve_model,
                                                  void **result, int64_t *samples,
                                                  int64_t *iterations) {
  *result = nullptr;
  *samples = 0;
  *iterations = 0;
  if (!(settings[0] > 0.0) || !(settings[1] > 0.0) || !(settings[2] > 0.0))
    return "the raster, the gradient limit and the slew limit must be positive";
  if (nerve_kind < 0 || nerve_kind > NerveModel::CHRONAXIE)
    return "the nerve model is SAFE (0) or the chronaxie model (1)";
  if (!(settings[4] > 0.0))
    return "the nerve target must be positive";
  const NerveModel model{nerve_kind, nerve_model};
  Lobe lobes[3];
  for (int axis = 0; axis < 3; ++axis) {
    Lobe &lobe = lobes[axis];
    const double *const asked = axes + 30 * axis;
    lobe.dt = settings[0];
    lobe.max_grad = settings[1];
    lobe.max_slew = settings[2];
    lobe.from_end = settings[3] != 0.0;
    lobe.pns_target = settings[4];
    lobe.rounds = static_cast<int>(settings[5]);
    lobe.iterations = static_cast<int>(settings[6]);
    lobe.cuts = true;
    lobe.model = &model;
    lobe.axis = axis;
    lobe.start = asked[0];
    lobe.end = asked[1];
    if (std::fabs(lobe.start) > lobe.max_grad || std::fabs(lobe.end) > lobe.max_grad)
      return "the amplitudes before and after the block must be within the gradient limit";
    for (int order = 0; order < 3; ++order) {
      lobe.has[order] = !std::isnan(asked[2 + order]);
      lobe.moment[order] = lobe.has[order] ? asked[2 + order] : 0.0;
    }
    if (const char *wrong = read_parts(asked + 5, &lobe))
      return wrong;
  }
  try {
    const FlushSubnormals flush;
    std::vector<double> g;
    int64_t length = 0;
    if (!shortest_block(lobes, 3, &g, &length, iterations))
      return "no block of up to 2 s meets these moments within these limits";
    const size_t n = static_cast<size_t>(length);
    auto *const wave = new Wave(n);
    for (size_t i = 0; i < n; ++i)
      (*wave)[i] = {g[i], g[n + i], g[2 * n + i]};
    *result = wave;
    *samples = length;
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// The diffusion encoding of the shortest echo time for a b-value
/// (../design/lobe.h).  `settings` holds the raster (s), the gradient and slew
/// limits (T/m, T/m/s), the b-value (s/m^2), the time from the centre of the
/// excitation to the first sample, the duration of the refocusing pulse and
/// the time from the last sample to the echo (s), the highest moment nulled
/// (0, 1 or 2), the gyromagnetic ratio (Hz/T), the axis the nerve model is
/// read on (0, 1, 2; -1 for the largest of the three), the nerve target, the
/// solves per duration, the steps per solve, the longest encoding tried (s),
/// then how many eddy-current time constants are nulled (up to 3) and the
/// constants (s), and whether the nerve model is held by cuts (1) or by the
/// slew rule (0).  The result is taken as that of mrlang_cpu_design_lobe.
MRLANG_EXPORT const char *mrlang_cpu_design_diffusion(const double *settings, int nerve_kind,
                                                      const double *nerve_model, void **result,
                                                      int64_t *samples, int64_t *iterations) {
  *result = nullptr;
  *samples = 0;
  *iterations = 0;
  Lobe lobe;
  lobe.dt = settings[0];
  lobe.max_grad = settings[1];
  lobe.max_slew = settings[2];
  lobe.b_value = settings[3];
  lobe.before = settings[4];
  lobe.refocus = settings[5];
  lobe.after = settings[6];
  const int nulled = static_cast<int>(settings[7]);
  lobe.gamma = 2.0 * 3.14159265358979323846 * settings[8];
  lobe.axis = static_cast<int>(settings[9]);
  lobe.pns_target = settings[10];
  lobe.rounds = static_cast<int>(settings[11]);
  lobe.cuts = settings[18] != 0.0;
  lobe.iterations = static_cast<int>(settings[12]);
  if (!(lobe.dt > 0.0) || !(lobe.max_grad > 0.0) || !(lobe.max_slew > 0.0))
    return "the raster, the gradient limit and the slew limit must be positive";
  if (!(lobe.b_value > 0.0) || !(lobe.gamma > 0.0))
    return "the b-value and the gyromagnetic ratio must be positive";
  if (!(lobe.before >= 0.0) || !(lobe.refocus >= 0.0) || !(lobe.after >= 0.0))
    return "the times before the encoding, of the refocusing pulse and after the encoding cannot "
           "be negative";
  if (nulled < 0 || nulled > 2)
    return "the highest moment nulled is 0, 1 or 2";
  if (nerve_kind < -1 || nerve_kind > NerveModel::CHRONAXIE || lobe.axis < -1 || lobe.axis > 2)
    return "the nerve model is none (-1), SAFE (0) or the chronaxie model (1), on axis 0, 1, 2 or "
           "any (-1)";
  if (nerve_kind >= 0 && !(lobe.pns_target > 0.0))
    return "the nerve target must be positive";
  if (!(settings[13] > 0.0))
    return "the longest encoding tried must be positive";
  lobe.longest = static_cast<int64_t>(std::min(1e7, std::ceil(settings[13] / lobe.dt)));
  if (const char *wrong = read_eddies(settings + 14, &lobe))
    return wrong;
  for (int order = 0; order <= nulled; ++order)
    lobe.has[order] = true;
  const NerveModel model{nerve_kind, nerve_model};
  if (nerve_kind >= 0)
    lobe.model = &model;
  try {
    const FlushSubnormals flush;
    std::vector<double> g;
    if (!shortest_encoding(lobe, &g, iterations))
      return "no encoding up to the longest allowed reaches this b-value within these limits";
    auto *const wave = new Wave(g.size());
    for (size_t i = 0; i < g.size(); ++i)
      (*wave)[i] = {g[i], 0.0, 0.0};
    *result = wave;
    *samples = static_cast<int64_t>(g.size());
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// Root flipping of an SLR pulse: among every subset of the `flippable`
/// roots (indices into `roots`, pairs of real and imaginary part), the one
/// whose pulse of `n` samples, scaled to a peak |beta| of `target`, has the
/// lowest peak.  `*pattern` receives it, bit j for `flippable[j]`, and
/// `*peak` its peak in rad per sample.
MRLANG_EXPORT const char *mrlang_cpu_design_root_flip(const double *roots, int64_t count,
                                                      const int64_t *flippable,
                                                      int64_t flippable_count, double target,
                                                      int64_t n, uint64_t *pattern, double *peak) {
  if (!(target > 0.0 && target < 1.0))
    return "the target must lie in (0, 1)";
  if (count < 0 || n < count + 1)
    return "a pulse has more samples than its beta has roots";
  if (flippable_count < 0 || flippable_count > 30)
    return "too many flippable roots for an exhaustive search";
  try {
    std::vector<slr::Complex> values(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i)
      values[static_cast<size_t>(i)] = {roots[2 * i], roots[2 * i + 1]};
    std::vector<std::size_t> candidates(static_cast<size_t>(flippable_count));
    for (int64_t j = 0; j < flippable_count; ++j) {
      if (flippable[j] < 0 || flippable[j] >= count)
        return "a flippable root is not one of the roots";
      candidates[static_cast<size_t>(j)] = static_cast<std::size_t>(flippable[j]);
    }
    const slr::Best best = slr::lowest_peak(values, candidates, target, static_cast<size_t>(n));
    *pattern = best.pattern;
    *peak = best.peak;
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// An equiripple FIR filter of `numtaps` taps by the Parks-McClellan
/// program, as scipy.signal.remez(numtaps, bands, desired, weight, fs=1) with
/// type "bandpass": `numbands` bands with edges `bands` (two per band, in
/// cycles per sample, rising from 0 to at most 0.5), the wanted gain and the
/// weight of each.  `taps` receives the filter.
MRLANG_EXPORT const char *mrlang_cpu_design_remez(double *taps, int64_t numtaps,
                                                  const double *bands, const double *desired,
                                                  const double *weight, int64_t numbands,
                                                  int maxiter, int grid_density) {
  // The checks of SciPy's _sigtools_remez, with its messages.
  if (numtaps < 3 || numtaps > (1 << 20))
    return "a filter has at least three taps";
  if (numbands < 1 || maxiter < 1 || grid_density < 1)
    return "bands, iterations and grid density are positive counts";
  double previous = 0.0;
  for (int64_t k = 0; k < 2 * numbands; ++k) {
    if (!(bands[k] >= previous))
      return "Bands must be monotonic starting at zero.";
    if (bands[k] * 2 > 1.0)
      return "Band edges should be less than 1/2 the sampling frequency";
    previous = bands[k];
  }
  try {
    const size_t count = static_cast<size_t>(numbands);
    std::vector<double> edge(bands, bands + 2 * count), gain(desired, desired + count),
        weights(weight, weight + count);
    int niter = 0, ngrid = 0, nfcns = 0;
    const int error = scipy_remez::pre_remez(
        taps, static_cast<int>(numtaps), static_cast<int>(numbands), edge.data(), gain.data(),
        weights.data(), 1, maxiter, grid_density, &niter, &ngrid, &nfcns);
    static thread_local char said[256];
    if (error == -1) {
      std::snprintf(said, sizeof(said),
                    "Failure to converge at iteration %d, try reducing transition band width.",
                    niter);
      return said;
    }
    if (error == -2)
      return "out of memory";
    if (error == -3) {
      std::snprintf(said, sizeof(said),
                    "Band edges are too close together to build the dense frequency grid: it "
                    "has only %d point(s) but at least %d (one per extremal frequency) are "
                    "required. Widen the bands, reduce numtaps, or increase grid_density.",
                    ngrid, nfcns + 1);
      return said;
    }
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// The curve a sweep follows through `points` samples of a path (rows of
/// x y z): its position and its first and second derivative at `count`
/// places `at`, given as lengths along the polygon through the samples, each
/// into rows of x y z where the pointer is not null.  `length` receives the
/// polygon's length, the largest place there is.
MRLANG_EXPORT const char *mrlang_cpu_design_curve(const double *path, int64_t points,
                                                  const double *at, int64_t count, double *position,
                                                  double *first, double *second, double *length) {
  if (points < 4)
    return "a path needs at least four samples";
  try {
    Wave k(static_cast<size_t>(points));
    for (int64_t i = 0; i < points; ++i)
      k[i] = {path[3 * i], path[3 * i + 1], path[3 * i + 2]};
    for (int64_t i = 1; i < points; ++i)
      if (!(norm(k[i] - k[i - 1]) > 0.0))
        return "two neighbouring samples of the path coincide";
    const Path curve(k);
    *length = curve.end();
    const auto store = [](double *rows, int64_t i, const V3 &v) {
      if (rows) {
        rows[3 * i] = v.x;
        rows[3 * i + 1] = v.y;
        rows[3 * i + 2] = v.z;
      }
    };
    for (int64_t i = 0; i < count; ++i) {
      const double p = std::min(std::max(at[i], curve.begin()), curve.end());
      store(position, i, curve.at(p));
      store(first, i, curve.direction(p));
      store(second, i, curve.second(p));
    }
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

/// Read a waveform of `n` samples (rows of x y z) against `count` forbidden
/// bands, rows of f_min, f_max (Hz), threshold and gradient limit (the
/// waveform's unit).  `options` holds the window and the stride (s), the
/// oversampling, how many times longer the second reading is, and what a line
/// must keep on it to count as leakage.  `failing` receives the failing
/// windows of each band, `peaks` the strongest amplitude and its frequency
/// for each band and axis (count x 3 x 2), `windows` how many were read.
MRLANG_EXPORT const char *mrlang_cpu_design_bands(const double *g, int64_t n, double dt,
                                                  const double *bands, int64_t count,
                                                  const double *options, int64_t *failing,
                                                  double *peaks, int64_t *windows) {
  if (!(dt > 0.0) || n < 0 || count < 0)
    return "the raster must be positive";
  if (!(options[0] >= dt) || !(options[1] >= dt))
    return "the window and the stride must be at least one raster";
  try {
    Wave wave(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
      wave[i] = {g[3 * i], g[3 * i + 1], g[3 * i + 2]};
    std::vector<ForbiddenBand> guarded(static_cast<size_t>(count));
    for (int64_t b = 0; b < count; ++b)
      guarded[b] = {bands[4 * b], bands[4 * b + 1], bands[4 * b + 2], bands[4 * b + 3]};
    SpectrumOptions read;
    read.window = options[0];
    read.stride = options[1];
    read.oversampling = static_cast<int>(options[2]);
    read.reread = static_cast<int>(options[3]);
    read.reread_keep = options[4];
    std::vector<Line> lines;
    BandReader reader(dt, read);
    const std::vector<int64_t> found = reader.failing(wave, guarded, &lines);
    for (int64_t b = 0; b < count; ++b) {
      failing[b] = found[b];
      for (int axis = 0; axis < 3; ++axis) {
        peaks[(b * 3 + axis) * 2] = lines[b * 3 + axis].amplitude;
        peaks[(b * 3 + axis) * 2 + 1] = lines[b * 3 + axis].frequency;
      }
    }
    *windows = n ? reader.windows(n) : 0;
  } catch (const std::bad_alloc &) {
    return "out of memory";
  }
  return nullptr;
}

} // extern "C"
