// A k-space path as a curve one can ask for position, direction and bend at
// any arc length, and the ramps that join a gradient to rest.
//
// Adapted from MRArbGrad (MIT, Copyright 2026 Rui Luo; third_party/MRArbGrad):
// Knots and Spline are utility/SplineIntp.h with the cached search of
// utility/Intp.h, Path is Spline_TrajFunc of mag/Mag.h, and ramp_front and
// ramp_back are those of mag/Mag.cpp.  The arithmetic is kept as it is there,
// so the same path gives the same numbers.  What is gone is the virtual calls,
// the settings held in globals (two designs can run at once), and two thirds
// of the fit: the part that depends on the knots alone is done once for the
// three coordinates.

#ifndef MRLANG_DESIGN_PATH_H
#define MRLANG_DESIGN_PATH_H

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace mrlang_design {

struct V3 {
  double x = 0.0, y = 0.0, z = 0.0;

  V3 operator+(const V3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(double s) const { return {x * s, y * s, z * s}; }
  V3 operator/(double s) const { return {x / s, y / s, z / s}; }
  double operator[](int axis) const { return axis == 0 ? x : axis == 1 ? y : z; }
};

inline double norm(const V3 &v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
inline double inner(const V3 &a, const V3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3 &a, const V3 &b) {
  return {a.y * b.z - a.z * b.y, -a.x * b.z + a.z * b.x, a.x * b.y - a.y * b.x};
}

using Wave = std::vector<V3>;

/// What a natural cubic spline needs of its knots alone: the three
/// coordinates of a path share their knots, and so this.
struct Knots {
  std::vector<double> x, h, l, mu;

  explicit Knots(std::vector<double> at) : x(std::move(at)) {
    const int64_t n = static_cast<int64_t>(x.size());
    h.resize(n - 1);
    l.assign(n, 1.0);
    mu.assign(n, 0.0);
    for (int64_t i = 0; i < n - 1; ++i)
      h[i] = x[i + 1] - x[i];
    for (int64_t i = 1; i < n - 1; ++i) {
      l[i] = 2e0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
      mu[i] = h[i] / l[i];
    }
  }

  /// The piece that holds p, found from the piece asked for last: a sweep
  /// asks for neighbouring places.
  int64_t piece(double p, int64_t &cached) const {
    const int64_t n = static_cast<int64_t>(x.size());
    int64_t i = cached < 0 ? 0 : cached > n - 2 ? n - 2 : cached;
    while (i > 0 && x[i] > p)
      --i;
    while (i + 1 < n - 1 && x[i + 1] < p)
      ++i;
    return cached = i;
  }
};

/// Natural cubic spline through values at knots.
class Spline {
public:
  void fit(const Knots &knots, const std::vector<double> &y) {
    const std::vector<double> &x = knots.x, &h = knots.h, &l = knots.l, &mu = knots.mu;
    const int64_t n = static_cast<int64_t>(x.size());
    a_ = y;
    b_.assign(n - 1, 0.0);
    c_.assign(n, 0.0);
    d_.assign(n - 1, 0.0);
    std::vector<double> z(n, 0.0);
    for (int64_t i = 1; i < n - 1; ++i) {
      const double alpha = (3e0 / h[i]) * (y[i + 1] - y[i]) - (3e0 / h[i - 1]) * (y[i] - y[i - 1]);
      z[i] = (alpha - h[i - 1] * z[i - 1]) / l[i];
    }
    for (int64_t i = n - 2; i >= 0; --i) {
      c_[i] = z[i] - mu[i] * c_[i + 1];
      b_[i] = (a_[i + 1] - a_[i]) / h[i] - h[i] * (c_[i + 1] + 2e0 * c_[i]) / 3e0;
      d_[i] = (c_[i + 1] - c_[i]) / (3e0 * h[i]);
    }
  }

  double value(double x0, int64_t i, double x) const {
    const double dx = x - x0;
    return a_[i] + b_[i] * dx + c_[i] * dx * dx + d_[i] * dx * dx * dx;
  }
  double slope(double x0, int64_t i, double x) const {
    const double dx = x - x0;
    return b_[i] + c_[i] * 2e0 * dx + d_[i] * 3e0 * dx * dx;
  }
  double bend(double x0, int64_t i, double x) const {
    const double dx = x - x0;
    return c_[i] * 2e0 + d_[i] * 6e0 * dx;
  }

private:
  std::vector<double> a_, b_, c_, d_;
};

/// The curve through samples of a path, by the length of the polygon through
/// them.  One piece index serves the three coordinates, which share their
/// knots.
class Path {
public:
  explicit Path(const Wave &samples) : knots_(lengths(samples)) {
    const size_t n = samples.size();
    std::vector<double> x(n), y(n), z(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = samples[i].x;
      y[i] = samples[i].y;
      z[i] = samples[i].z;
    }
    x_.fit(knots_, x);
    y_.fit(knots_, y);
    z_.fit(knots_, z);
  }

  double begin() const { return knots_.x.front(); }
  double end() const { return knots_.x.back(); }
  /// Where along the curve each sample lies.
  const std::vector<double> &places() const { return knots_.x; }

  V3 at(double p) const {
    const int64_t i = knots_.piece(p, cached_);
    const double p0 = knots_.x[i];
    return {x_.value(p0, i, p), y_.value(p0, i, p), z_.value(p0, i, p)};
  }
  V3 direction(double p) const {
    const int64_t i = knots_.piece(p, cached_);
    const double p0 = knots_.x[i];
    return {x_.slope(p0, i, p), y_.slope(p0, i, p), z_.slope(p0, i, p)};
  }
  V3 second(double p) const {
    const int64_t i = knots_.piece(p, cached_);
    const double p0 = knots_.x[i];
    return {x_.bend(p0, i, p), y_.bend(p0, i, p), z_.bend(p0, i, p)};
  }

private:
  static std::vector<double> lengths(const Wave &samples) {
    std::vector<double> p(samples.size());
    p[0] = 0.0;
    for (size_t i = 1; i < samples.size(); ++i)
      p[i] = p[i - 1] + norm(samples[i] - samples[i - 1]);
    return p;
  }

  Knots knots_;
  Spline x_, y_, z_;
  mutable int64_t cached_ = 0;
};

/// Samples that lead from `wanted` to the gradient `g0` at slew `slew`:
/// `wanted` first, `g0` itself left out.
inline void ramp_front(Wave *ramp, const V3 &g0, const V3 &wanted, double slew, double dt) {
  const V3 dg = wanted - g0;
  const V3 unit = norm(dg) != 0 ? dg / norm(dg) : V3{};
  const int64_t n = static_cast<int64_t>(std::ceil(norm(dg) / (slew * dt)));
  ramp->clear();
  if (n == 0)
    return;
  ramp->reserve(static_cast<size_t>(n));
  ramp->push_back(wanted);
  for (int64_t i = n - 1; i > 0; --i)
    ramp->push_back(g0 + unit * slew * (dt * static_cast<double>(i)));
}

/// Samples that lead from the gradient `g1` to `wanted`: `g1` left out,
/// `wanted` last.
inline void ramp_back(Wave *ramp, const V3 &g1, const V3 &wanted, double slew, double dt) {
  const V3 dg = wanted - g1;
  const V3 unit = norm(dg) != 0 ? dg / norm(dg) : V3{};
  const int64_t n = static_cast<int64_t>(std::ceil(norm(dg) / (slew * dt)));
  ramp->clear();
  if (n == 0)
    return;
  ramp->reserve(static_cast<size_t>(n));
  for (int64_t i = 1; i < n; ++i)
    ramp->push_back(g1 + unit * slew * (dt * static_cast<double>(i)));
  ramp->push_back(wanted);
}

} // namespace mrlang_design

#endif
