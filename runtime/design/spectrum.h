// What the spectrum of a gradient waveform reads inside forbidden bands.
//
// A scanner refuses a sequence whose gradients drive a mechanical resonance
// of its coil.  It reads the waveform a window at a time and compares the
// amplitude inside each forbidden band with a threshold.  This is that
// reading for one waveform on three axes.
//
// The reading is the one of pypulseqpp (MIT, Matteo Cencini;
// third_party/pypulseqpp), src/cpp/pulseq/resonance.cpp, whose header states
// it: windows of N samples every `stride`, the last where it covers the end,
// zero-filled; each mean-subtracted, Hann-tapered and read on the bins of a
// transform `oversampling` times as long, a bin's amplitude being
// 2 |X_k| / sum(w), so that a sustained sinusoid of amplitude A at a bin reads
// A.  A window exceeding a band is read again over a window `reread` times as
// long, and counts as leakage when the strongest line there lies outside the
// band and keeps `reread_keep` of the short reading.  pypulseqpp sums a whole
// sequence block by block; a single waveform needs none of that, so the bins
// are summed directly here.

#ifndef MRLANG_DESIGN_SPECTRUM_H
#define MRLANG_DESIGN_SPECTRUM_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "path.h"

namespace mrlang_design {

struct ForbiddenBand {
  /// Edges in Hz, inclusive.
  double f_min = 0.0, f_max = 0.0;
  /// Amplitude inside the band that exceeds it, in the waveform's unit.
  double threshold = 0.0;
  /// When positive: the band is exceeded only where the axis's gradient also
  /// passes this.
  double gradient_limit = 0.0;
};

struct SpectrumOptions {
  double window = 40e-3, stride = 20e-3;
  int oversampling = 3;
  int reread = 4;
  double reread_keep = 0.8;
};

/// The strongest bin of one window of one axis inside a range of bins.
struct Line {
  double amplitude = 0.0, frequency = 0.0;
};

/// One window length of the reading: its taper and its transform's phases.
class WindowReader {
public:
  WindowReader(double dt, int64_t width, int oversampling)
      : width_(width), length_(width * std::max(1, oversampling)),
        step_hz_(1.0 / (static_cast<double>(length_) * dt)), taper_(static_cast<size_t>(width)),
        cos_(static_cast<size_t>(length_)), sin_(static_cast<size_t>(length_)) {
    const double two_pi = 6.283185307179586476925286766559;
    double sum = 0.0;
    for (int64_t i = 0; i < width; ++i) {
      taper_[i] = 0.5 * (1.0 - std::cos(two_pi * static_cast<double>(i) / width));
      sum += taper_[i];
    }
    scale_ = sum > 0.0 ? 2.0 / sum : 0.0;
    for (int64_t m = 0; m < length_; ++m) {
      const double angle = two_pi * static_cast<double>(m) / static_cast<double>(length_);
      cos_[m] = std::cos(angle);
      sin_[m] = std::sin(angle);
    }
  }

  double frequency_step() const { return step_hz_; }
  int64_t nyquist() const { return length_ / 2; }

  /// The bins a band reads: those inside it, or the one nearest its centre
  /// when it is narrower than a bin.
  void bins(double f_min, double f_max, int64_t *lo, int64_t *hi) const {
    const double eps = 1e-9;
    const double lo_at = f_min / step_hz_, hi_at = f_max / step_hz_;
    *lo = static_cast<int64_t>(std::ceil(lo_at - eps));
    *hi = static_cast<int64_t>(std::floor(hi_at + eps));
    if (*lo > *hi)
      *lo = *hi = std::llround(0.5 * (lo_at + hi_at));
    *lo = std::max<int64_t>(*lo, 0);
    *hi = std::min(*hi, nyquist());
  }

  /// Taper the window of `g` on `axis` that starts at sample `start` into
  /// `tapered`; false when it is flat, and reads nothing.  `largest` receives
  /// the largest gradient magnitude of the window.
  bool taper(const Wave &g, int axis, int64_t start, std::vector<double> &tapered,
             double *largest) const {
    const int64_t n = static_cast<int64_t>(g.size());
    tapered.assign(static_cast<size_t>(width_), 0.0);
    double mean = 0.0, low = 0.0, high = 0.0;
    for (int64_t i = 0; i < width_; ++i) {
      const int64_t at = start + i;
      const double v = at >= 0 && at < n ? g[static_cast<size_t>(at)][axis] : 0.0;
      tapered[i] = v;
      mean += v;
      low = i ? std::min(low, v) : v;
      high = i ? std::max(high, v) : v;
    }
    *largest = std::max(std::fabs(low), std::fabs(high));
    if (low == high)
      return false;
    mean /= static_cast<double>(width_);
    for (int64_t i = 0; i < width_; ++i)
      tapered[i] = (tapered[i] - mean) * taper_[i];
    return true;
  }

  /// The strongest of the bins lo to hi of a tapered window.
  Line strongest(const std::vector<double> &tapered, int64_t lo, int64_t hi) const {
    Line line;
    for (int64_t k = lo; k <= hi; ++k) {
      double re = 0.0, im = 0.0;
      int64_t phase = 0;
      for (int64_t i = 0; i < width_; ++i) {
        re += tapered[i] * cos_[phase];
        im -= tapered[i] * sin_[phase];
        phase += k;
        if (phase >= length_)
          phase -= length_;
      }
      const double amplitude = std::sqrt(re * re + im * im) * scale_;
      if (amplitude > line.amplitude) {
        line.amplitude = amplitude;
        line.frequency = static_cast<double>(k) * step_hz_;
      }
    }
    return line;
  }

private:
  int64_t width_, length_;
  double step_hz_, scale_ = 0.0;
  std::vector<double> taper_, cos_, sin_;
};

inline int64_t window_count(int64_t samples, int64_t width, int64_t step) {
  return samples <= width ? 1 : (samples - width + step - 1) / step + 1;
}

/// Reads waveforms on one raster against bands.  The tapers and the phases of
/// its two window lengths are made once, for all the waveforms it reads.
class BandReader {
public:
  BandReader(double dt, const SpectrumOptions &options)
      : dt_(dt), options_(options), width_(std::max<int64_t>(1, std::llround(options.window / dt))),
        step_(std::max<int64_t>(1, std::llround(options.stride / dt))),
        reader_(dt, width_, options.oversampling) {}

  int64_t windows(int64_t samples) const { return window_count(samples, width_, step_); }

  /// For each band, the windows in which any axis exceeds it.  Every band
  /// guards every axis.  With `peaks`, also the strongest reading of each
  /// band on each axis (bands x 3), exceeding or not.
  std::vector<int64_t> failing(const Wave &g, const std::vector<ForbiddenBand> &bands,
                               std::vector<Line> *peaks = nullptr) {
    const double dt = dt_;
    const SpectrumOptions &options = options_;
    const int64_t samples = static_cast<int64_t>(g.size());
    const int64_t width = width_, step = step_;
    const WindowReader &reader = reader_;
    const int64_t windows = window_count(samples, width, step);
    std::vector<int64_t> failing(bands.size(), 0);
    if (peaks)
      peaks->assign(bands.size() * 3, Line{});
    if (samples == 0)
      return failing;

    struct Exceeding {
      size_t band;
      int axis;
      int64_t window;
      Line line;
    };
    std::vector<Exceeding> exceeding;
    std::vector<double> tapered;
    for (int64_t w = 0; w < windows; ++w)
      for (int axis = 0; axis < 3; ++axis) {
        // The gradient a band's limit is compared with is the largest the axis
        // plays over the window.
        double largest = 0.0;
        if (!reader.taper(g, axis, w * step, tapered, &largest))
          continue;
        for (size_t b = 0; b < bands.size(); ++b) {
          int64_t lo, hi;
          reader.bins(bands[b].f_min, bands[b].f_max, &lo, &hi);
          if (lo > hi)
            continue;
          const Line line = reader.strongest(tapered, lo, hi);
          if (peaks && line.amplitude > (*peaks)[b * 3 + axis].amplitude)
            (*peaks)[b * 3 + axis] = line;
          if (line.amplitude > bands[b].threshold &&
              (bands[b].gradient_limit <= 0.0 || largest > bands[b].gradient_limit))
            exceeding.push_back({b, axis, w, line});
        }
      }

    std::vector<char> leaked(exceeding.size(), 0);
    if (options.reread > 1 && !exceeding.empty()) {
      const int64_t long_width = width * options.reread;
      const int64_t long_windows = window_count(samples, long_width, step);
      if (!longer_)
        longer_ = std::make_unique<WindowReader>(dt, long_width, options.oversampling);
      const WindowReader &longer = *longer_;
      const double lobe = 2.0 / (static_cast<double>(width) * dt);
      // Per band and axis, the highest exceeding frequency of any window.
      std::vector<double> top(bands.size() * 3, -1.0);
      for (const Exceeding &e : exceeding)
        top[e.band * 3 + e.axis] = std::max(top[e.band * 3 + e.axis], e.line.frequency);
      for (size_t i = 0; i < exceeding.size(); ++i) {
        const Exceeding &e = exceeding[i];
        const ForbiddenBand &band = bands[e.band];
        const double reach = top[e.band * 3 + e.axis];
        // The longer window centred on the exceeding one, on the same stride.
        const double start = static_cast<double>(e.window * step + width / 2 - long_width / 2);
        const int64_t at = std::clamp<int64_t>(std::llround(start / static_cast<double>(step)), 0,
                                               long_windows - 1);
        double largest = 0.0;
        if (!longer.taper(g, e.axis, at * step, tapered, &largest))
          continue;
        int64_t lo, hi;
        longer.bins(std::max(0.0, std::min(band.f_min, reach) - lobe), reach + lobe, &lo, &hi);
        if (lo > hi)
          continue;
        const Line line = longer.strongest(tapered, lo, hi);
        if (!(line.amplitude > 0.0))
          continue;
        const bool outside = line.frequency < band.f_min || line.frequency > band.f_max;
        leaked[i] = outside && line.amplitude >= options.reread_keep * e.line.amplitude;
      }
    }

    // A window exceeding a band on two axes is one failing window.
    std::vector<int64_t> last(bands.size(), -1);
    for (size_t i = 0; i < exceeding.size(); ++i) {
      const Exceeding &e = exceeding[i];
      if (leaked[i] || last[e.band] == e.window)
        continue;
      last[e.band] = e.window;
      ++failing[e.band];
    }
    return failing;
  }

private:
  double dt_;
  SpectrumOptions options_;
  int64_t width_, step_;
  WindowReader reader_;
  std::unique_ptr<WindowReader> longer_;
};

} // namespace mrlang_design

#endif
