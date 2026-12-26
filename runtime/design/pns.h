// Hardware measures of a gradient waveform, with their adjoints.
//
// A measure takes a waveform and returns numbers a scanner limits.  Here is
// the one that cannot be written in a few tensor operations: the response of
// the peripheral nerves, by the SAFE model and by the chronaxie model.  Both
// are recursive filters over the slew of each physical axis, so their value
// costs one pass over the waveform and their adjoint one pass backwards.
//
// The models, their units and the order of their coefficients are those of
// pypulseqpp (MIT, Matteo Cencini; third_party/pypulseqpp),
// src/cpp/pulseq/pns.cpp: the classes Safe and Chronaxie and
// respond_waveform() are adapted from there, and the quadrature of the
// chronaxie kernel is copied.  SAFE follows Hebrank and Gebhardt (ISMRM 2000)
// as implemented by Szczepankiewicz and Witzel (safe_pns_prediction, BSD
// 3-Clause).  The adjoints are new.
//
// A model predicts; the scanner's own stimulation monitor decides.

#ifndef MRLANG_DESIGN_PNS_H
#define MRLANG_DESIGN_PNS_H

#include <cmath>
#include <cstdint>

#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace mrlang_design {

/// Filter states decay towards zero for as long as a waveform rests; without
/// this they end as subnormal numbers, which cost a hundred times a normal one.
class FlushSubnormals {
public:
#if defined(__SSE__) || defined(_M_X64)
  FlushSubnormals() : saved_(_mm_getcsr()) { _mm_setcsr(saved_ | 0x8040u); }
  ~FlushSubnormals() { _mm_setcsr(saved_); }

private:
  unsigned int saved_;
#endif
};

inline double sign(double x) { return (x > 0.0) - (x < 0.0); }

/// SAFE: three RC low-passes of an axis's slew, the second of its magnitude.
///
/// `c` holds a1, a2, a3, tau1, tau2, tau3 (ms), stim_limit (T/m/s), g_scale.
/// The response is a fraction of the stimulation limit.
struct Safe {
  static constexpr int STATES = 3;
  static constexpr int COEFFICIENTS = 8;

  double alpha[3], a[3], stim_limit, g_scale;

  Safe(const double *c, double dt) {
    const double dt_ms = dt * 1e3;
    for (int stage = 0; stage < 3; ++stage) {
      a[stage] = c[stage];
      alpha[stage] = dt_ms / (c[3 + stage] + dt_ms);
    }
    stim_limit = c[6];
    g_scale = c[7];
  }

  /// Advance `state` by one sample of slew and return the response.
  double respond(double *state, double slew) const {
    state[0] = alpha[0] * slew + (1.0 - alpha[0]) * state[0];
    state[1] = alpha[1] * std::fabs(slew) + (1.0 - alpha[1]) * state[1];
    state[2] = alpha[2] * slew + (1.0 - alpha[2]) * state[2];
    return (a[0] * std::fabs(state[0]) + a[1] * state[1] + a[2] * std::fabs(state[2])) /
           stim_limit * g_scale;
  }

  /// One step of the adjoint, taken from the last sample to the first.
  /// `state` is what respond() left at this sample, `adjoint` the running
  /// adjoint of the three filters; returns the adjoint of the slew.
  double pull(const double *state, double slew, double weight, double *adjoint) const {
    const double scale = g_scale / stim_limit;
    adjoint[0] = a[0] * sign(state[0]) * scale * weight + (1.0 - alpha[0]) * adjoint[0];
    adjoint[1] = a[1] * scale * weight + (1.0 - alpha[1]) * adjoint[1];
    adjoint[2] = a[2] * sign(state[2]) * scale * weight + (1.0 - alpha[2]) * adjoint[2];
    return alpha[0] * adjoint[0] + alpha[1] * sign(slew) * adjoint[1] + alpha[2] * adjoint[2];
  }
};

/// Chronaxie model (IEC 60601-2-33): the slew convolved with c / (c + t)^2.
///
/// `c` holds the chronaxie (s), then per axis the rheobase (T/m/s) and alpha.
/// The kernel is c \int s e^{-s (c + t)} ds, taken by quadrature over
/// u = ln(s c): each node is one exponential, so the kernel integrated over a
/// raster interval is a sum of first-order recursions, within 1e-5 of the
/// kernel's unit area out to 2000 chronaxies.
struct Chronaxie {
  static constexpr int STATES = 24;
  static constexpr int COEFFICIENTS = 3;
  static constexpr double NODE_FIRST = -11.0;
  static constexpr double NODE_STEP = 0.6;

  double decay[STATES], weight[STATES], scale;

  /// `c` is chronaxie, rheobase and alpha of one axis.
  Chronaxie(const double *c, double dt) {
    const double chronaxie = c[0];
    for (int k = 0; k < STATES; ++k) {
      const double s = std::exp(NODE_FIRST + NODE_STEP * k) / chronaxie;
      decay[k] = std::exp(-s * dt);
      weight[k] = chronaxie * NODE_STEP * s * std::exp(-s * chronaxie) * -std::expm1(-s * dt);
    }
    scale = c[2] / c[1];
  }

  /// The state kept per sample is the signed sum alone, in state[0].
  double respond(double *state, double slew, double *nodes) const {
    double sum = 0.0;
    for (int k = 0; k < STATES; ++k) {
      nodes[k] = decay[k] * nodes[k] + weight[k] * slew;
      sum += nodes[k];
    }
    state[0] = sum;
    return std::fabs(sum) * scale;
  }

  double pull(const double *state, double, double weight_, double *adjoint) const {
    const double entering = sign(state[0]) * scale * weight_;
    double slew = 0.0;
    for (int k = 0; k < STATES; ++k) {
      adjoint[k] = entering + decay[k] * adjoint[k];
      slew += weight[k] * adjoint[k];
    }
    return slew;
  }
};

/// What a model keeps per sample for its adjoint.
template <class Model> constexpr int kept() { return Model::STATES == 3 ? 3 : 1; }

inline double respond(const Safe &m, double *keep, double slew, double *) {
  return m.respond(keep, slew);
}
inline double respond(const Chronaxie &m, double *keep, double slew, double *nodes) {
  return m.respond(keep, slew, nodes);
}

/// Response of one axis, `stride` apart in `g` and in `out`, to a waveform
/// played from rest: the slew of sample i is its difference from sample
/// i - 1 times `to_slew` (one over the raster, and over what turns the
/// waveform's unit into tesla per metre), from zero before the first.  With
/// `keep`, the states the adjoint needs, kept<Model>() per sample; `out` may
/// then be null.
template <class Model>
void response(const Model &m, const double *g, int64_t n, int64_t stride, double to_slew,
              double *out, double *keep) {
  double nodes[Chronaxie::STATES] = {};
  double state[3] = {0.0, 0.0, 0.0};
  const int width = kept<Model>();
  double previous = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double now = g[i * stride];
    const double slew = (now - previous) * to_slew;
    previous = now;
    const double r = respond(m, state, slew, nodes);
    if (out)
      out[i * stride] = r;
    if (keep)
      for (int j = 0; j < width; ++j)
        keep[i * width + j] = state[j];
  }
}

/// Adjoint of response(): `weight` is the adjoint of the response, `gbar`
/// receives that of the waveform.  `keep` is what response() kept.
template <class Model>
void pull(const Model &m, const double *g, const double *weight, const double *keep, int64_t n,
          int64_t stride, double to_slew, double *gbar) {
  double adjoint[Chronaxie::STATES] = {};
  const int width = kept<Model>();
  double later = 0.0; // adjoint of the slew of the sample after this one
  for (int64_t i = n - 1; i >= 0; --i) {
    const double slew = (g[i * stride] - (i ? g[(i - 1) * stride] : 0.0)) * to_slew;
    const double sbar = m.pull(keep + i * width, slew, weight[i * stride], adjoint);
    gbar[i * stride] = (sbar - later) * to_slew;
    later = sbar;
  }
}

/// A nerve model for the three axes, as a caller packs it: SAFE as three rows
/// of a1, a2, a3, tau1, tau2, tau3 (ms), stim_limit (T/m/s), g_scale; the
/// chronaxie model as the chronaxie (s), three rheobases (T/m/s), three
/// alphas.
struct NerveModel {
  enum Kind { SAFE = 0, CHRONAXIE = 1 };
  int kind = SAFE;
  const double *coefficients = nullptr;

  Safe safe(int axis, double dt) const { return Safe(coefficients + 8 * axis, dt); }
  Chronaxie chronaxie(int axis, double dt) const {
    const double one[3] = {coefficients[0], coefficients[1 + axis], coefficients[4 + axis]};
    return Chronaxie(one, dt);
  }
  double chronaxie_time() const { return coefficients[0]; }

  /// Whether the three axes respond alike, so that turning the waveform onto
  /// other axes changes nothing.
  bool alike() const {
    if (kind != CHRONAXIE)
      return false;
    const double *c = coefficients;
    return c[2] == c[1] && c[3] == c[1] && c[5] == c[4] && c[6] == c[4];
  }

  /// `each(axis, model)` for the model of each axis.
  template <class Each> void axes(double dt, Each &&each) const {
    for (int axis = 0; axis < 3; ++axis) {
      if (kind == SAFE)
        each(axis, safe(axis, dt));
      else
        each(axis, chronaxie(axis, dt));
    }
  }
};

} // namespace mrlang_design

#endif
