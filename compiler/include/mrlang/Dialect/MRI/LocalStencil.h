#ifndef MRLANG_DIALECT_MRI_LOCALSTENCIL_H
#define MRLANG_DIALECT_MRI_LOCALSTENCIL_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mrlang::mri::stencil {

enum class Boundary { Zero, Periodic, Clamp };
enum class Direction { Forward, Adjoint };

/// A term at output (o, p) reads input (i, boundary(strides*p + offset)).
/// The coefficient slot is evaluated at p, even for an adjoint read.
/// Distinct terms may share slots and/or read the same point.
struct Term {
  int64_t output, input, slot;
  std::vector<int64_t> offset;
};

struct Stencil {
  int64_t inputs, outputs, slots;
  std::vector<int64_t> shape;
  std::vector<Boundary> boundary;
  std::vector<Term> terms;
  // Empty selects unit strides. Shape always describes the input.
  std::vector<int64_t> strides = {};
};

/// Cartesian product of unions of closed integer intervals. Splitting a
/// periodic tile along k axes need not materialize 2^k boxes.
struct Interval {
  int64_t first, last;
};
using Axis = std::vector<Interval>;

struct Region {
  int64_t channel;
  std::vector<Axis> axes;
};

struct Read {
  std::size_t term;
  Region source;
};

/// Bounded displacement along an axis of positive extent. Reduce before
/// reversing so INT64_MIN is safe. For zero exterior, a displacement of
/// +/-extent makes the entire term empty. Clamp also needs its endpoint
/// preimages in the adjoint, handled separately by shift.
inline int64_t displacement(int64_t delta, int64_t extent, Boundary boundary,
                            Direction direction) {
  int64_t step = boundary == Boundary::Periodic
                     ? delta % extent
                     : std::clamp(delta, -extent, extent);
  return direction == Direction::Adjoint ? -step : step;
}

namespace detail {

/// The input coordinate and the clipped offset are each bounded by n.
/// Compare before adding so even extents near INT64_MAX are safe.
inline int64_t clipped(int64_t x, int64_t d, int64_t last) {
  if (d > 0 && x > last - d)
    return last;
  if (d < 0 && x < -d)
    return 0;
  return x + d;
}

inline Axis shift(const Axis &axis, int64_t n, Boundary boundary, int64_t delta,
                  Direction direction) {
  bool adjoint = direction == Direction::Adjoint;
  int64_t d = displacement(delta, n, boundary, direction);
  Axis pieces;
  for (auto [lo, hi] : axis) {
    if (boundary == Boundary::Periodic) {
      // Split at the first index that wraps, before doing arithmetic.
      int64_t step = d < 0 ? n + d : d;
      int64_t cut = n - step;
      if (lo < cut)
        pieces.push_back({lo + step, std::min(hi, cut - 1) + step});
      if (hi >= cut)
        pieces.push_back({std::max(lo, cut) - cut, hi - cut});
      continue;
    }

    // A clamped endpoint can have many preimages. If it is requested,
    // extend that side all the way to the corresponding input boundary.
    bool inverseClamp = adjoint && boundary == Boundary::Clamp;
    bool left = inverseClamp && lo == 0;
    bool right = inverseClamp && hi == n - 1;
    if (boundary == Boundary::Zero || inverseClamp) {
      if ((!left && d > 0 && lo > n - 1 - d) || (!right && d < 0 && hi < -d))
        continue;
    }
    pieces.push_back({left ? 0 : clipped(lo, d, n - 1),
                      right ? n - 1 : clipped(hi, d, n - 1)});
  }

  // Coalesce within this term only. A region tracks possible reads,
  // independent of their multiplicity across different requested outputs.
  std::sort(pieces.begin(), pieces.end(),
            [](Interval a, Interval b) { return a.first < b.first; });
  Axis merged;
  for (auto span : pieces) {
    if (merged.empty() || span.first > merged.back().last + 1)
      merged.push_back(span);
    else
      merged.back().last = std::max(merged.back().last, span.last);
  }
  return merged;
}

/// Keep the holes in a sampled forward tile. Enumerate retained
/// coordinates on this axis alone, never the Cartesian product. For an
/// adjoint, project whole fine-grid preimage intervals to the coarse
/// grid without enumerating the preimages of a clamped endpoint.
inline Axis sampled(const Axis &axis, int64_t n, Boundary boundary, int64_t delta,
                    Direction direction, int64_t stride) {
  if (stride == 1)
    return shift(axis, n, boundary, delta, direction);
  Axis result;
  if (direction == Direction::Forward) {
    for (auto [lo, hi] : axis)
      for (int64_t i = lo; i <= hi; ++i)
        result.push_back({i * stride, i * stride});
    return shift(result, n, boundary, delta, direction);
  }
  for (auto [lo, hi] : shift(axis, n, boundary, delta, direction)) {
    int64_t first = lo / stride + (lo % stride != 0);
    int64_t last = hi / stride;
    if (first <= last)
      result.push_back({first, last});
  }
  return result;
}

} // namespace detail

/// Compute structural source regions before masks, stored zeros or
/// cancellation. For a singleton query each point of each returned region
/// contributes once. The adjoint conjugates the original coefficient at
/// that source point. For larger tiles these sets describe reach only.
/// An empty result is a valid zero dependency. nullopt means invalid input.
inline std::optional<std::vector<Read>>
reads(const Stencil &s, const Region &requested, Direction direction) {
  const auto rank = s.shape.size();
  const bool adjoint = direction == Direction::Adjoint;
  if ((!adjoint && direction != Direction::Forward) || !rank ||
      rank != s.boundary.size() || requested.axes.size() != rank ||
      (!s.strides.empty() && s.strides.size() != rank) ||
      s.inputs <= 0 || s.outputs <= 0 || s.slots < 0 ||
      requested.channel < 0 ||
      requested.channel >= (adjoint ? s.inputs : s.outputs))
    return std::nullopt;
  for (std::size_t a = 0; a < rank; ++a) {
    if (s.shape[a] <= 0 || (s.boundary[a] != Boundary::Zero &&
                            s.boundary[a] != Boundary::Periodic &&
                            s.boundary[a] != Boundary::Clamp))
      return std::nullopt;
    int64_t stride = s.strides.empty() ? 1 : s.strides[a];
    if (stride <= 0)
      return std::nullopt;
    int64_t last = (s.shape[a] - 1) / (adjoint ? 1 : stride);
    for (auto [lo, hi] : requested.axes[a])
      if (lo < 0 || lo > hi || hi > last)
        return std::nullopt;
  }
  std::vector<Read> result;
  for (std::size_t i = 0; i < s.terms.size(); ++i) {
    const Term &t = s.terms[i];
    if (t.input < 0 || t.input >= s.inputs || t.output < 0 ||
        t.output >= s.outputs || t.slot < 0 || t.slot >= s.slots ||
        t.offset.size() != rank)
      return std::nullopt;
    if ((adjoint ? t.input : t.output) != requested.channel)
      continue;
    Region source{adjoint ? t.output : t.input, {}};
    for (std::size_t a = 0; a < rank; ++a) {
      int64_t stride = s.strides.empty() ? 1 : s.strides[a];
      auto spans = detail::sampled(requested.axes[a], s.shape[a], s.boundary[a],
                                   t.offset[a], direction, stride);
      if (spans.empty())
        break;
      source.axes.push_back(std::move(spans));
    }
    if (source.axes.size() == rank)
      result.push_back({i, std::move(source)});
  }
  return result;
}

} // namespace mrlang::mri::stencil

#endif
