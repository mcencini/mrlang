// Shinnar-Le Roux design: the exhaustive root-flip search.
//
// Copied from pypulseqpp, src/cpp/bindings/slr.cpp (MIT), whose search
// follows SigPy's `sigpy.mri.rf.slr.root_flip` (BSD 3-Clause; see
// third_party/SigPy).  Each candidate is built and inverted as
// `mrlang._slr._flipped_pulse` does, step for step.  Changed: the patterns
// are shared among OpenMP threads, not std::thread; peaks that differ by
// rounding are a tie (kTie); the FFT's butterflies are written out on the
// real and imaginary parts (same digits, five times faster); and the Python
// binding is a C function (../cpu/design.cpp).

#ifndef MRLANG_DESIGN_SLR_H
#define MRLANG_DESIGN_SLR_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace mrlang_design {
namespace slr {

using Complex = std::complex<double>;

constexpr double kPi = 3.14159265358979323846;

/// Peaks closer than this, as a fraction, are a tie, and the lower pattern is
/// kept.  A pattern and its complement give a pulse and its mirror image in
/// time, whose peaks differ by rounding alone: without this the answer would
/// change with the machine.  (pypulseqpp compares the peaks as they are.)
constexpr double kTie = 1e-9;

/// Most flippable roots accepted; the search tries all 2^count patterns.
constexpr std::size_t kMaxCandidates = 30;

/// Radix-2 FFT of one fixed power-of-two size, with NumPy's sign and scaling.
class Fft {
public:
  explicit Fft(std::size_t size) : size_(size), reversed_(size), twiddle_(size / 2) {
    std::size_t bits = 0;
    while ((std::size_t{1} << bits) < size) {
      ++bits;
    }
    for (std::size_t i = 0; i < size; ++i) {
      std::size_t r = 0;
      for (std::size_t b = 0; b < bits; ++b) {
        if (i & (std::size_t{1} << b)) {
          r |= std::size_t{1} << (bits - 1 - b);
        }
      }
      reversed_[i] = r;
    }
    for (std::size_t k = 0; k < size / 2; ++k) {
      twiddle_[k] =
          std::polar(1.0, -2.0 * kPi * static_cast<double>(k) / static_cast<double>(size));
    }
  }

  std::size_t size() const { return size_; }

  void forward(std::vector<Complex> &x) const { transform(x, false); }

  void inverse(std::vector<Complex> &x) const {
    transform(x, true);
    const double scale = 1.0 / static_cast<double>(size_);
    for (auto &value : x) {
      value *= scale;
    }
  }

private:
  void transform(std::vector<Complex> &x, bool conjugate) const {
    for (std::size_t i = 0; i < size_; ++i) {
      if (i < reversed_[i]) {
        std::swap(x[i], x[reversed_[i]]);
      }
    }
    // The butterflies on the real and imaginary parts, written out: the same
    // digits as pypulseqpp's `x * w` on std::complex, five times faster,
    // since the compiler need neither check the product for infinities nor
    // assume that the samples and the twiddle factors overlap.
    double *__restrict__ d = reinterpret_cast<double *>(x.data());
    const double *__restrict__ t = reinterpret_cast<const double *>(twiddle_.data());
    const double sign = conjugate ? -1.0 : 1.0;
    for (std::size_t length = 2; length <= size_; length <<= 1) {
      const std::size_t half = length / 2;
      const std::size_t stride = size_ / length;
      for (std::size_t start = 0; start < size_; start += length) {
        double *__restrict__ lo = d + 2 * start;
        double *__restrict__ hi = lo + 2 * half;
        for (std::size_t j = 0; j < half; ++j) {
          const double wr = t[2 * j * stride], wi = sign * t[2 * j * stride + 1];
          const double yr = hi[2 * j], yi = hi[2 * j + 1];
          const double vr = yr * wr - yi * wi, vi = yr * wi + yi * wr;
          const double ur = lo[2 * j], ui = lo[2 * j + 1];
          lo[2 * j] = ur + vr;
          lo[2 * j + 1] = ui + vi;
          hi[2 * j] = ur - vr;
          hi[2 * j + 1] = ui - vi;
        }
      }
    }
  }

  std::size_t size_;
  std::vector<std::size_t> reversed_;
  std::vector<Complex> twiddle_;
};

/// Per-thread scratch; `roots` is rewritten for each pattern tried.
struct Workspace {
  Workspace(std::size_t n, std::size_t padded, const std::vector<Complex> &roots)
      : roots(roots), beta(n), alpha(n), spectrum(padded), cepstrum(padded) {}

  std::vector<Complex> roots;
  std::vector<Complex> beta;
  std::vector<Complex> alpha;
  std::vector<Complex> spectrum;
  std::vector<Complex> cepstrum;
};

/// Monic polynomial with these roots, highest power first, as `np.poly`
/// builds it, right-aligned in `coefficients`.
inline void polynomial(const std::vector<Complex> &roots, std::vector<Complex> &coefficients) {
  std::fill(coefficients.begin(), coefficients.end(), Complex{});
  const std::size_t offset = coefficients.size() - roots.size() - 1;
  Complex *c = coefficients.data() + offset;
  c[0] = 1.0;
  for (std::size_t k = 0; k < roots.size(); ++k) {
    for (std::size_t j = k + 1; j > 0; --j) {
      c[j] -= roots[k] * c[j - 1];
    }
  }
}

/// Peak |rf|, in rad per sample, of the pulse whose beta has `w.roots`
/// scaled to a peak |beta| of `target` over the spectrum. Overwrites the
/// other buffers of `w`.
inline double pulse_peak(double target, const Fft &fft, Workspace &w) {
  const std::size_t n = w.beta.size();
  const std::size_t padded = fft.size();
  polynomial(w.roots, w.beta);

  std::fill(w.spectrum.begin(), w.spectrum.end(), Complex{});
  std::copy(w.beta.begin(), w.beta.end(), w.spectrum.begin());
  fft.forward(w.spectrum);
  double peak = 0.0;
  for (const auto &value : w.spectrum) {
    peak = std::max(peak, std::abs(value));
  }
  const double scale = target / peak;
  for (auto &value : w.beta) {
    value *= scale;
  }

  // alpha is the minimum-phase polynomial with |alpha|^2 + |beta|^2 = 1:
  // the log magnitude's causal part, exponentiated.
  for (std::size_t i = 0; i < padded; ++i) {
    const double b = std::abs(w.spectrum[i]) * scale;
    const double magnitude = std::sqrt(std::max(0.0, 1.0 - b * b));
    w.cepstrum[i] = std::log(std::max(magnitude, std::numeric_limits<double>::min()));
  }
  fft.forward(w.cepstrum);
  const std::size_t half = padded / 2;
  for (std::size_t i = 1; i < half; ++i) {
    w.cepstrum[i] *= 2.0;
  }
  for (std::size_t i = half + 1; i < padded; ++i) {
    w.cepstrum[i] = 0.0;
  }
  fft.inverse(w.cepstrum);
  for (auto &value : w.cepstrum) {
    value = std::exp(value);
  }
  fft.forward(w.cepstrum);
  for (std::size_t i = 0; i < n; ++i) {
    w.alpha[i] = w.cepstrum[n - 1 - i] / static_cast<double>(padded);
  }

  // The inverse SLR transform: peel one hard pulse off the end at a time.
  double rf_peak = 0.0;
  std::vector<Complex> &a = w.alpha;
  std::vector<Complex> &b = w.beta;
  for (std::size_t index = n; index-- > 0;) {
    const Complex ratio = b[index] / a[index];
    const double cosine = std::sqrt(1.0 / (1.0 + std::norm(ratio)));
    const Complex sine = std::conj(cosine * ratio);
    rf_peak = std::max(rf_peak, 2.0 * std::atan2(std::abs(sine), cosine));
    for (std::size_t j = 0; j < index; ++j) {
      const Complex a_next = cosine * a[j + 1] + sine * b[j + 1];
      const Complex b_next = -std::conj(sine) * a[j] + cosine * b[j];
      a[j] = a_next;
      b[j] = b_next;
    }
  }
  return rf_peak;
}

struct Best {
  double peak = std::numeric_limits<double>::infinity();
  std::uint64_t pattern = 0;
};

/// The lowest-peak pattern among `first, first + stride, ...`; bit j flips
/// root `candidates[j]`, and ties keep the lower pattern.
inline Best search(const std::vector<Complex> &roots, const std::vector<std::size_t> &candidates,
                   double target, std::size_t n, const Fft &fft, std::uint64_t first,
                   std::uint64_t stride) {
  Workspace w(n, fft.size(), roots);
  Best best;
  const std::uint64_t count = std::uint64_t{1} << candidates.size();
  for (std::uint64_t pattern = first; pattern < count; pattern += stride) {
    for (std::size_t j = 0; j < candidates.size(); ++j) {
      const Complex r = roots[candidates[j]];
      w.roots[candidates[j]] = (pattern >> j) & 1u ? 1.0 / std::conj(r) : r;
    }
    const double peak = pulse_peak(target, fft, w);
    if (peak < best.peak * (1.0 - kTie)) {
      best = {peak, pattern};
    }
  }
  return best;
}

inline std::size_t padded_length(std::size_t n) {
  std::size_t padded = 1;
  while (padded < 16 * n) {
    padded <<= 1;
  }
  return padded;
}

/// The pattern of flips with the lowest peak among all 2^candidates, and that
/// peak in rad per sample; bit j flips root `candidates[j]`.  The lowest
/// pattern among equal peaks, so that the answer does not depend on how the
/// patterns were shared out.
inline Best lowest_peak(const std::vector<Complex> &roots,
                        const std::vector<std::size_t> &candidates, double target, std::size_t n) {
  const Fft fft(padded_length(n));
  const std::uint64_t patterns = std::uint64_t{1} << candidates.size();
  const int shares = static_cast<int>(std::min<std::uint64_t>(patterns, 64));
  std::vector<Best> found(static_cast<std::size_t>(shares));
#pragma omp parallel for schedule(dynamic)
  for (int share = 0; share < shares; ++share)
    found[static_cast<std::size_t>(share)] =
        search(roots, candidates, target, n, fft, static_cast<std::uint64_t>(share),
               static_cast<std::uint64_t>(shares));
  Best best;
  for (const Best &candidate : found)
    if (candidate.peak < best.peak * (1.0 - kTie) ||
        (candidate.peak <= best.peak * (1.0 + kTie) && candidate.pattern < best.pattern))
      best = candidate;
  return best;
}

} // namespace slr
} // namespace mrlang_design

#endif
