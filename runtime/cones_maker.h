// The host's part of cones.h: which rows of a table stand together, and their cones.

#ifndef MRLANG_CONES_MAKER_H
#define MRLANG_CONES_MAKER_H

#include "cones.h"

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

namespace mrlang_formula {

/// Signals of n numbers, of norm one, and the inner products with one of them.
struct Signals {
  const double *of;
  int K, parts, n;

  const double *operator[](int64_t i) const { return of + i * n; }
  /// <c, d>
  void inner(const double *c, const double *d, double &re, double &im) const {
    re = im = 0;
    for (int k = 0; k < n; ++k)
      re += c[k] * d[k];
    if (parts == 2)
      for (int k = 0; k < K; ++k)
        im += c[k] * d[K + k] - c[K + k] * d[k];
  }
  /// `d` times conj(re + i im), added to `to`
  void turned(const double *d, double re, double im, double *to) const {
    for (int k = 0; k < n; ++k)
      to[k] += re * d[k];
    if (parts == 2)
      for (int k = 0; k < K; ++k)
        to[k] += im * d[K + k], to[K + k] -= im * d[k];
  }
};

inline bool unit(double *v, int n) {
  double s = 0;
  for (int k = 0; k < n; ++k)
    s += v[k] * v[k];
  if (!(s > 0))
    return false;
  s = 1 / std::sqrt(s);
  for (int k = 0; k < n; ++k)
    v[k] *= s;
  return true;
}

/// The signal nearest to all of some, whatever their signs or phases: the first left
/// singular vector, by a few steps of the power method.
inline void middle(const Signals &all, const int32_t *which, int64_t count, double *c) {
  std::vector<double> sum(all.n);
  std::copy(all[which[0]], all[which[0]] + all.n, c);
  for (int turn = 0; turn < 6; ++turn) {
    std::fill(sum.begin(), sum.end(), 0.0);
    for (int64_t i = 0; i < count; ++i) {
      double re, im;
      all.inner(c, all[which[i]], re, im);
      all.turned(all[which[i]], re, im, sum.data());
    }
    if (!unit(sum.data(), all.n))
      return;
    std::copy(sum.begin(), sum.end(), c);
  }
}

/// Puts the rows of `which` that belong together before and behind `half`: by where
/// they are along the direction in which they differ most.
inline void halve(const Signals &all, int32_t *which, int64_t count, int64_t half) {
  const int n = all.n;
  std::vector<double> c(n), mean(n), along(n), sum(n), y(n);
  middle(all, which, count, c.data());
  const auto aligned = [&](int32_t i, double *to) {
    double re, im;
    all.inner(c.data(), all[i], re, im);
    const double size = std::hypot(re, im);
    std::fill(to, to + n, 0.0);
    size > 0 ? all.turned(all[i], re / size, im / size, to) : all.turned(all[i], 1, 0, to);
  };
  for (int64_t i = 0; i < count; ++i) {
    aligned(which[i], y.data());
    for (int k = 0; k < n; ++k)
      mean[k] += y[k] / count;
  }
  double farthest = -1;
  for (int64_t i = 0; i < count; ++i) {
    aligned(which[i], y.data());
    double far = 0;
    for (int k = 0; k < n; ++k)
      y[k] -= mean[k], far += y[k] * y[k];
    if (far > farthest)
      farthest = far, along = y;
  }
  for (int turn = 0; turn < 8 && unit(along.data(), n); ++turn) {
    std::fill(sum.begin(), sum.end(), 0.0);
    for (int64_t i = 0; i < count; ++i) {
      aligned(which[i], y.data());
      double t = 0;
      for (int k = 0; k < n; ++k)
        y[k] -= mean[k], t += y[k] * along[k];
      for (int k = 0; k < n; ++k)
        sum[k] += t * y[k];
    }
    along = sum;
  }
  std::vector<std::pair<double, int32_t>> at(count);
  for (int64_t i = 0; i < count; ++i) {
    aligned(which[i], y.data());
    double t = 0;
    for (int k = 0; k < n; ++k)
      t += y[k] * along[k];
    at[i] = {t, which[i]};
  }
  std::nth_element(at.begin(), at.begin() + half, at.end());
  for (int64_t i = 0; i < count; ++i)
    which[i] = at[i].second;
}

/// Fills `c` from `count` signals of `n` numbers, K real parts before the imaginary
/// ones.  `together`: the numbers of a signal, not those of a group.  Groups by halves of
/// halves, which takes N log N steps.  BlochSim's grouping takes the rows nearest to one and
/// goes on with the rest, N^2 steps, and leaves out as many.  Returns whether cones hold: they
/// are of rows of norm one.
template <class T>
inline bool enclosed(const double *given, int64_t count, const Cones<T> &c, bool together,
                     double tolerance = 1e-6) {
  const int n = c.n;
  const auto to = [](const T *p) { return const_cast<T *>(p); };
  const auto put = [&](const T *of, int64_t i, int k, double v) {
    to(of)[i / GROUP * GROUP * n +
           (together ? i % GROUP * n + k : int64_t(k) * GROUP + i % GROUP)] = T(v);
  };
  std::vector<double> all(given, given + count * n);
  // Rows used for argmax are not necessarily normalized. The angular bound
  // compares directions while the score includes length. Reject length errors
  // beyond the rounding allowance of the actual scoring precision, even when
  // the card's cones for a double search are stored as floats.
  tolerance = std::min(tolerance, double(slack<T>(n)));
  bool one = true;
#pragma omp parallel for schedule(static) reduction(&& : one)
  for (int64_t i = 0; i < count; ++i) {
    double *const d = &all[i * n], s = std::inner_product(d, d + n, d, 0.0);
    one = one && std::fabs(s - 1) < tolerance;
  }
  const Signals signals{all.data(), c.K, c.parts, n};
  std::vector<int32_t> which(count);
  std::iota(which.begin(), which.end(), 0);
  struct Node {
    int64_t from, to;
  };
  std::vector<Node> nodes{{0, count}};
  while (one) {
    std::vector<Node> next;
    for (const Node &node : nodes) {
      const int64_t groups = (node.to - node.from + GROUP - 1) / GROUP;
      if (groups < 2)
        continue;
      // Panels of GROUP groups are of a part each, too.
      const int64_t whole = groups > GROUP ? GROUP : 1;
      const int64_t half = node.from + (groups + whole - 1) / whole / 2 * whole * GROUP;
      next.push_back({node.from, half}), next.push_back({half, node.to});
    }
    if (next.empty())
      break;
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < int64_t(next.size()); i += 2)
      halve(signals, &which[next[i].from], next[i + 1].to - next[i].from,
            next[i].to - next[i].from);
    nodes = std::move(next);
  }

  int32_t *const order = const_cast<int32_t *>(c.order);
#pragma omp parallel for schedule(static)
  for (int64_t g = 0; g < c.groups; ++g) {
    const int64_t from = g * GROUP, held = std::min<int64_t>(GROUP, count - from);
    std::sort(&which[from], &which[from] + held); // of equal ones the first is found first
    for (int64_t i = 0; i < GROUP; ++i) {
      order[from + i] = which[from + std::min(i, held - 1)];
      for (int k = 0; k < n; ++k)
        put(c.rows, from + i, k, signals[order[from + i]][k]);
    }
  }

  // Cone `i` of `cones` has `each` rows, but for the last one.
  const auto enclose = [&](int64_t cones, int64_t each, const T *middles, T *reach) {
    const int64_t room = (cones + GROUP - 1) / GROUP * GROUP;
    std::fill(to(middles), to(middles) + room * n, T(0));
    std::fill(reach, reach + room, T(1));
    std::fill(reach + room, reach + 2 * room, T(0));
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < (one ? cones : 0); ++i) {
      const int64_t from = i * each, held = std::min(each, count - from);
      std::vector<double> m(n), d(n);
      middle(signals, &which[from], held, m.data());
      // Between what is kept, in the precision that it is kept in.
      for (int k = 0; k < n; ++k)
        put(middles, i, k, m[k]), m[k] = T(m[k]);
      double least = unit(m.data(), n);
      for (int64_t j = from; j < from + held; ++j) {
        for (int k = 0; k < n; ++k)
          d[k] = T(signals[which[j]][k]);
        double re, im;
        unit(d.data(), n);
        signals.inner(m.data(), d.data(), re, im);
        least = std::min(least, std::hypot(re, im));
      }
      const double e = Limits<T>::STEP;
      // Normalizing both directions and their inner product each incur
      // length-dependent double rounding. Subtract before forming sin(r):
      // a small positive dot error near one otherwise collapses the radius.
      const double cosine = std::max(0.0, least * (1 - 2 * e) - 4 * slack<double>(n));
      reach[i] = T(cosine);
      reach[room + i] = T(std::sqrt(1 - cosine * cosine) * (1 + 2 * e));
    }
  };
  enclose(c.groups, GROUP, c.centres, to(c.reach));
  enclose(c.panels, GROUP * GROUP, c.tops, to(c.spans));
  return one;
}

/// The same for a card and images in double precision.
inline bool enclosed(const double *given, int64_t count, const Twice &c) {
  const int n = c.cones.n;
  double most = 0; // norms, but for those that are none
#pragma omp parallel for schedule(static) reduction(max : most)
  for (int64_t i = 0; i < count; ++i) {
    double s = 0;
    for (int k = 0; k < n; ++k)
      s = std::hypot(s, given[i * n + k]);
    if (s > most && s <= DBL_MAX)
      most = s;
  }
  std::vector<double> scaled;
  if (most > 0 && std::fabs(most - 1) > 1e-6) {
    scaled.resize(count * n);
    for (int64_t i = 0; i < count * n; ++i)
      scaled[i] = given[i] / most;
  }
  const bool one = enclosed(scaled.empty() ? given : scaled.data(), count, c.cones, true,
                            slack<double>(n));
  for (int64_t i = 0; i < c.cones.groups * GROUP; ++i)
    std::copy_n(given + c.cones.order[i] * int64_t(n), n, const_cast<double *>(c.rows) + i * n);
  return one && scaled.empty();
}

} // namespace mrlang_formula

#endif
