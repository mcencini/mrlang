// Plan independently executable spans of a Step before its buffers are placed.
// No tensor data, Python, MLIR or device dependencies.
#ifndef MRLANG_COMMON_STEP_SLABS_H
#define MRLANG_COMMON_STEP_SLABS_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "list.h"

namespace mrlang::step_slabs {

using Bytes = uint64_t;
using Index = std::size_t;
constexpr Bytes unlimited = std::numeric_limits<Bytes>::max();
constexpr int unknown = -2, shared = -1;

// Dimension in the actual array that represents the chosen logical axis.
// 'shared' is invariant across all places and may only be read in a span.
// 'unknown' cannot be read or written by a sliced node. Coincident lengths
// do not identify axes. The caller must establish disjoint place addresses
// (including among different array views) before declaring a restriction.
struct Array {
  int dimension = unknown;
  Bytes element_bytes = 0;
  bool kept = false; // e.g. saved for the backward pass or carried between turns
};

// Facts of a possible restricted kernel, from the operator/step backend.
// 'restrictable' is not inferred from across: the implementation must be
// available for every width up to the cap, with unchanged scalar effects,
// valid layouts and no cross-place alias/side effects. Scratch covers every
// other allocation of the operation, including staging or gathered maps.
struct Kernel {
  bool restrictable = false;
  Bytes fixed = 0, per_place = 0;
};

struct Tile {
  Bytes first = 0, skip = 0, count = 0;
};

inline Bytes divide_up(Bytes n, Bytes d) { return n / d + (n % d != 0); }

// Fixed-size kernel, as runtime/parts.h::Cut: the last tile ends at the
// last place. Only [first+skip, first+skip+count) is committed. A backend
// must mask repeated/padded entries and never write them to the whole array.
inline bool tile(Bytes extent, Bytes width, Bytes part, Tile &out) {
  if (!width || width > extent || part >= divide_up(extent, width))
    return false;
  const Bytes at = part * width; // bounded by extent-1
  const Bytes first = std::min(at, extent - width);
  out = {first, at - first, std::min(width, extent - at)};
  return true;
}

inline bool add(Bytes a, Bytes b, Bytes &out) {
  if (b > unlimited - a)
    return false;
  out = a + b;
  return true;
}

inline bool multiply(Bytes a, Bytes b, Bytes &out) {
  if (b && a > unlimited / b)
    return false;
  out = a * b;
  return true;
}

struct Span {
  Index first = 0, end = 0; // half-open node range
  std::vector<int> local; // buffers that need only hold one tile
  Bytes resident = 0; // full arrays and caller's other resident memory
  Bytes local_per_place = 0;
  Bytes width = 0; // 0: no width fits. extent: whole span already fits.
  Bytes parts = 0;
  Bytes allocated = 0; // conservative peak: all local buffers allocated, max operation scratch
  Bytes live = 0; // peak with ideal release or reuse of dead local buffers
  Bytes whole = 0; // allocation upper bound for running unsliced
};

struct Plan {
  bool valid = false; // false: invalid metadata or arithmetic overflow; no spans
  std::vector<Span> spans;
};

namespace detail {

struct Lifetime {
  Index first, last, read, write;
  bool kept = false;
  Bytes bytes = 0, each = 0;
};

inline bool pure_kind(int kind) {
  using namespace mrlang_solvers;
  switch (kind) {
  case SUM:
  case RUN:
  case SHRINK:
  case CLAMP:
  case TANGENT:
  case MASK:
  case LIFT:
  case DROP:
  case SWEEP:
  case FACTORS:
  case SETTLE:
  case DIVERGE:
  case CURVE:
  case LEAP:
    return true;
  default:
    // DOT/SQUARE/NORM are global scalar effects, despite across == 0.
    // SOLVE needs its own scalar/tolerance policy. STEP/BACK and PROX
    // may call arbitrary user code. None are admitted in this first pass.
    return false;
  }
}

inline bool peak(Bytes resident, Bytes per_place, const Kernel &k, Bytes width, Bytes &out) {
  Bytes each, variable, fixed;
  return add(per_place, k.per_place, each) && multiply(each, width, variable) &&
         add(resident, k.fixed, fixed) && add(fixed, variable, out);
}

} // namespace detail

// Analyze a single candidate logical axis. The cost model (arrange.h and
// cost.h::places_at_once/items_at_once) supplies cap: zero means prefer the
// whole extent if it fits. The passed budget already includes headroom.
// other_resident includes weights, backend state, retained allocator cells
// outside the span and allocations not represented below. The executor must
// release or account for dead buffers outside the span, too. Returned bounds
// concern explicit span storage, not GPU peak or elapsed time.
inline Plan analyze(const list::Step &step, unsigned axis, Bytes extent,
                    const std::vector<Array> &arrays, const std::vector<Kernel> &kernels,
                    Bytes budget, Bytes other_resident, Bytes cap = 0) {
  const Index count = step.nodes.size(), size = step.shapes.size();
  if (axis >= 32 || !extent || arrays.size() != size || kernels.size() != count ||
      size > static_cast<Index>(std::numeric_limits<int>::max()))
    return {};
  std::vector<detail::Lifetime> use(size, {count, 0, count, count});
  std::vector<bool> sliced(count);
  auto known = [&](int v) { return v >= 0 && static_cast<Index>(v) < size; };

  // Shapes and bytes describe logical allocations; no speculative strides.
  for (Index v = 0; v < size; ++v) {
    const auto &shape = step.shapes[v];
    const Array &a = arrays[v];
    auto &u = use[v];
    if (!a.element_bytes || a.dimension < unknown ||
        (a.dimension >= 0 &&
         (static_cast<Index>(a.dimension) >= shape.size() ||
          shape[a.dimension] < 1 || static_cast<Bytes>(shape[a.dimension]) != extent)))
      return {};
    u.bytes = a.element_bytes;
    for (int64_t n : shape)
      if (n <= 0 || !multiply(u.bytes, static_cast<Bytes>(n), u.bytes))
        return {};
    u.each = a.dimension >= 0 ? u.bytes / extent : 0;
    u.kept = a.kept;
  }
  for (const auto *kept : {&step.inputs, &step.outputs})
    for (int v : *kept) {
      if (!known(v))
        return {};
      use[v].kept = true;
    }
  if (step.constant != list::NONE) {
    if (!known(step.constant))
      return {};
    use[step.constant].kept = true;
  }

  for (Index i = 0; i < count; ++i) {
    const list::Node &n = step.nodes[i];
    bool good = kernels[i].restrictable && detail::pure_kind(n.kind) &&
                n.when == mrlang_solvers::ALWAYS && n.learned == list::NONE &&
                !(n.across & (uint32_t(1) << axis)) && n.out != list::NONE;
    bool valid = true;
    auto visit = [&](int v, bool write) {
      if (!known(v)) {
        valid = false;
        return;
      }
      auto &u = use[v];
      u.first = std::min(u.first, i);
      u.last = i;
      auto &f = write ? u.write : u.read;
      f = std::min(f, i);
      good = good && (write ? arrays[v].dimension >= 0 : arrays[v].dimension >= shared);
    };
    n.reads([&](int v) { visit(v, false); });
    n.writes([&](int v) { visit(v, true); });
    if (!valid)
      return {};
    sliced[i] = good;
  }

  Plan result{true, {}};
  for (Index first = 0; first < count;) {
    if (!sliced[first]) {
      ++first;
      continue;
    }
    Index end = first + 1;
    while (end < count && sliced[end])
      ++end;
    Span span;
    span.first = first;
    span.end = end;
    span.resident = other_resident;

    // A scratch buffer is local only when the entire lifetime is inside the
    // span, its initial value is definitely made there (strictly before any
    // read), and neither the caller nor another turn needs it.
    std::vector<Bytes> born(end - first), dead(end - first);
    for (Index v = 0; v < size; ++v) {
      const auto &u = use[v];
      const bool intersects = u.first < end && u.last >= first;
      const bool local = intersects && u.first >= first && u.last < end &&
                         u.write < u.read && !u.kept && arrays[v].dimension >= 0;
      if (local) {
        span.local.push_back(static_cast<int>(v));
        if (!add(span.local_per_place, u.each, span.local_per_place) ||
            !add(born[u.first - first], u.each, born[u.first - first]) ||
            !add(dead[u.last - first], u.each, dead[u.last - first]))
          return {};
      } else if (u.kept || intersects) {
        if (!add(span.resident, u.bytes, span.resident))
          return {};
      }
    }

    // Admission counts all local buffers as simultaneously allocated, even
    // if later Compiled::place can reuse them. This is safe without assuming
    // perfect allocator reuse. All operations must fit the same width.
    Bytes width = cap ? std::min(extent, cap) : extent;
    if (span.resident > budget)
      width = 0;
    for (Index i = first; i < end; ++i) {
      const Kernel &k = kernels[i];
      Bytes all, fixed, each;
      if (!detail::peak(span.resident, span.local_per_place, k, extent, all) ||
          !add(span.resident, k.fixed, fixed) ||
          !add(span.local_per_place, k.per_place, each))
        return {};
      span.whole = std::max(span.whole, all);
      if (fixed > budget)
        width = 0;
      else if (each)
        width = std::min(width, (budget - fixed) / each);
    }
    if (width) {
      // Balance exactly as cost.h::even, with overflow-free ceil division.
      span.parts = divide_up(extent, width);
      span.width = divide_up(extent, span.parts);
      Bytes live = 0;
      for (Index i = first; i < end; ++i) {
        const Kernel &k = kernels[i];
        Bytes now, allocated;
        if (!add(live, born[i - first], live) ||
            !detail::peak(span.resident, live, k, span.width, now) ||
            !detail::peak(span.resident, span.local_per_place, k, span.width, allocated))
          return {};
        span.live = std::max(span.live, now);
        span.allocated = std::max(span.allocated, allocated);
        live -= dead[i - first];
      }
    }
    result.spans.push_back(std::move(span));
    first = end;
  }
  return result;
}

} // namespace mrlang::step_slabs

#endif // MRLANG_COMMON_STEP_SLABS_H
