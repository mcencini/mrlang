// Gradient design on the CPU: the sweep along a k-space path
// (../design/sweep.h), the nerve models with their adjoints (../design/pns.h)
// and the reading of forbidden bands (../design/spectrum.h).
//
// A waveform is a few thousand samples and every step of it needs the step
// before, so a waveform runs on one thread; several waveforms run side by
// side.  There is no version for cards.

#include "../design/pns.h"
#include "../design/spectrum.h"
#include "../design/sweep.h"

#include <cstring>
#include <new>
#include <vector>

using namespace mrlang_design;

#define MRLANG_EXPORT __attribute__((visibility("default")))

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
/// `band_count` rows of f_min, f_max (Hz) and tolerance.  On success `*result`
/// holds the waveform, of `*samples` rows, for mrlang_cpu_design_take, and
/// `*rounds` the sweeps it took.
MRLANG_EXPORT const char *mrlang_cpu_design_sweep(const double *path, int64_t points,
                                                  const double *settings, int nerve_kind,
                                                  const double *nerve_model, const double *bands,
                                                  int64_t band_count, void **result,
                                                  int64_t *samples, int *rounds) {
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

/// The curve a sweep follows through `points` samples of a path (rows of
/// x y z): its position and its first and second derivative at `count`
/// places `at`, given as lengths along the polygon through the samples, each
/// into rows of x y z where the pointer is not null.  `length` receives the
/// polygon's length, the largest place there is.
MRLANG_EXPORT const char *mrlang_cpu_design_curve(const double *path, int64_t points,
                                                  const double *at, int64_t count,
                                                  double *position, double *first,
                                                  double *second, double *length) {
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
