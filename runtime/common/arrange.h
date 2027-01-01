// How a solve is laid out: all of the image at once as it lies, all of it with the axes
// in the order of the product's kernels, or a few places at a time.
//
// Said from facts alone: `Product` is what is known of the operator, `Prior` what a
// proximal step reads, `Solve` the machine and how long it runs.  The axes of the image
// are bits, the first the lowest, as in `Node::across` of list.h.  What an operator or a
// prior is made of is for src/mrlang/_layout.py and _places.py to see.

#ifndef MRLANG_COMMON_ARRANGE_H
#define MRLANG_COMMON_ARRANGE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cost.h"
#include "machines.h"

namespace mrlang::arrange {

using cost::Shape;

/// Compile the per-place changes to a packed call. A scalar occupies one
/// word. Memrefs contain two addresses, an offset, extents and strides.
/// Reject an ambiguous shared address rather than move a broadcast view.
inline Shape place_moves(const Shape &words, int64_t slot, int64_t rank, int64_t places,
                         const std::vector<Shape> &weights, int64_t entry) {
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  if (rank < 2 || rank > 8 || places < 2 || words.size() > 160 ||
      slot < 3 + 2 * rank || slot != int64_t(words.size()) - (3 + 2 * rank))
    return {};
  Shape moves(words.size());
  auto array = [&](int64_t at, int64_t dims, int64_t axis, int64_t bytes) {
    if (axis < 0 || axis >= dims || (bytes != 1 && bytes != 2 && bytes != 4 &&
                                    bytes != 8 && bytes != 16))
      return false;
    int64_t stride = words[at + 3 + dims + axis];
    int64_t ptr = words[at];
    if (ptr < 0 || ptr != words[at + 1] || words[at + 2] != 0 ||
        words[at + 3 + axis] != places || stride < 0 ||
        stride > (limit - ptr) / bytes / (places - 1))
      return false;
    moves[at] = moves[at + 1] = stride * bytes;
    moves[at + 3 + axis] = -1; // PLACES
    return true;
  };
  if (!array(0, rank, 0, entry) || !array(slot, rank, 0, entry))
    return {};
  int64_t at = 3 + 2 * rank;
  for (const auto &w : weights) {
    if (at >= slot)
      return {};
    if (w.empty()) {
      ++at;
      continue;
    }
    if (w.size() != 4 || w[0] < 0 || w[0] > (slot - at - 3) / 2 || slot - at < 3 ||
        w[1] < -1 || w[3] != words[at] ||
        (w[1] != -1 && !array(at, w[0], w[1], w[2])))
      return {};
    at += 3 + 2 * w[0];
  }
  return at == slot ? moves : Shape{};
}

/// Leading blocks are contiguous only when all preceding axes are units.
/// A shared operand stays in place. Otherwise check the exact partition.
inline Shape block_offsets(const Shape &domain, int64_t axis, const std::vector<Shape> &parts) {
  auto size = [](const Shape &shape) -> int64_t {
    int64_t n = 1;
    for (auto dim : shape) {
      if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / 16 / n)
        return 0;
      n *= dim;
    }
    return n;
  };
  int64_t total = size(domain), start = 0;
  if (!total || axis < -1 || axis >= int64_t(domain.size()))
    return {};
  for (int64_t i = 0; i < axis; ++i)
    if (domain[i] != 1)
      return {};
  Shape offsets;
  for (const auto &part : parts) {
    int64_t n = size(part);
    if (!n || n > total - start || (axis < 0 && n != total))
      return {};
    offsets.push_back(start);
    if (axis >= 0)
      start += n;
  }
  return axis < 0 || start == total ? offsets : Shape{};
}

/// Cycles of the in-place return of ADMM split components. Validate the
/// complete permutation before any of the caller's storage is overwritten.
inline std::vector<Shape> split_cycles(const Shape &source) {
  std::vector<bool> used(source.size());
  for (auto k : source) {
    if (k < 0 || size_t(k) >= source.size() || used[k])
      return {};
    used[k] = true;
  }
  std::vector<Shape> cycles;
  for (size_t first = 0; first < source.size(); ++first) {
    if (!used[first])
      continue;
    cycles.emplace_back();
    for (size_t k = first; used[k]; k = source[k]) {
      cycles.back().push_back(k);
      used[k] = false;
    }
  }
  return cycles;
}

/// Describe the two views for the tiled copy in units of *whole* entries.
/// Pairing must preserve all byte offsets, including those of padded rows.
inline std::vector<Shape> square_view(const Shape &shape, const Shape &stride,
                                      int64_t bytes, int64_t address) {
  if (shape.size() != stride.size() || (bytes != 2 && bytes != 4 && bytes != 8) ||
      address <= 0 || address % bytes)
    return {};
  Shape axes;
  bool even = address % (2 * bytes) == 0;
  for (size_t k = 0; k < shape.size(); ++k) {
    if (shape[k] <= 0 || stride[k] < 0)
      return {};
    if (shape[k] > 1)
      axes.push_back(k);
  }
  if (axes.empty())
    return {};
  for (size_t k = 0; k + 1 < axes.size(); ++k)
    even &= stride[axes[k]] % 2 == 0;
  bool pair = bytes < 8 && even && shape[axes.back()] == 2 && stride[axes.back()] == 1;
  if (pair)
    axes.pop_back();
  auto width = pair ? 2 * bytes : bytes;
  if (axes.empty() || axes.size() > 4 || width < 4)
    return {};
  Shape size(4, 1), from(4), to(4);
  int64_t step = 1;
  for (size_t j = 0; j < axes.size(); ++j) {
    auto a = axes[axes.size() - 1 - j];
    size[3 - j] = shape[a];
    from[3 - j] = stride[a] / (pair ? 2 : 1);
    to[3 - j] = step;
    if (shape[a] > std::numeric_limits<int64_t>::max() / width / step)
      return {};
    step *= shape[a];
  }
  return {size, from, to, {width}};
}


/// Keep the active Fourier shifts of an ordered sequence of affine ramps.
/// A row has one coefficient per *other* axis (in coordinate order),
/// then a constant. Half the axis lengths bound the centered coordinates.
/// A tangent may move a stationary line. A reverse pass must gather
/// derivatives even at zero displacement. Singleton transforms are always
/// identities, including in the derivative. Preserve original row indices
/// so a skipped row never changes which gradient slot is updated.
inline std::vector<int64_t> active_ramps(const Shape &shape, const Shape &axes,
                                         const std::vector<double> &values,
                                         const std::vector<double> &changes, bool gather,
                                         double tolerance) {
  if (shape.empty() || !std::isfinite(tolerance) || tolerance < 0 ||
      std::any_of(shape.begin(), shape.end(), [](auto n) { return n <= 0; }) ||
      values.size() % shape.size() || values.size() / shape.size() != axes.size() ||
      (!changes.empty() && values.size() != changes.size()))
    throw std::invalid_argument("invalid affine ramp grid, rows or tolerance");
  std::vector<int64_t> active;
  for (size_t j = 0; j < axes.size(); ++j) {
    if (axes[j] < 0 || size_t(axes[j]) >= shape.size())
      throw std::invalid_argument("affine ramp axis outside grid");
    const auto axis = size_t(axes[j]);
    if (shape[axis] == 1)
      continue;
    auto still = [&](const std::vector<double> &rows) {
      size_t k = j * shape.size();
      double bound = 0;
      for (size_t a = 0; a < shape.size(); ++a)
        if (a != axis)
          bound += std::abs(rows[k++]) * (0.5 * shape[a]);
      return bound + std::abs(rows[k]) <= tolerance;
    };
    if (gather || !still(values) || (!changes.empty() && !still(changes)))
      active.push_back(int64_t(j));
  }
  return active;
}

/// Split a separable transform into consecutive views of the same flat array.
/// The line passes have three spatial axes. Keep as many transformed axes as
/// fit, counting each intervening or trailing batch as one spatial axis.
/// All preceding dimensions are a single batch outside the grid.
inline std::vector<std::pair<Shape, Shape>> transform_stages(const Shape &shape,
                                                             const Shape &axes) {
  int64_t entries = 1;
  for (auto length : shape) {
    if (length <= 0 || entries > std::numeric_limits<int64_t>::max() / length)
      throw std::invalid_argument("invalid transform shape");
    entries *= length;
  }
  int64_t last = -1;
  for (auto axis : axes) {
    if (axis <= last || axis >= int64_t(shape.size()))
      throw std::invalid_argument("invalid transform axes");
    last = axis;
  }

  std::vector<std::pair<Shape, Shape>> stages;
  for (size_t end = axes.size(); end;) {
    size_t start = end;
    int64_t right = int64_t(shape.size());
    int dims = 0;
    while (start && dims + 1 + (axes[start - 1] + 1 < right) <= 3) {
      auto axis = axes[--start];
      dims += 1 + (axis + 1 < right);
      right = axis;
    }
    Shape view, transformed;
    int64_t at = 0;
    auto batch = [&](int64_t stop) {
      if (at < stop) {
        int64_t width = 1;
        while (at < stop)
          width *= shape[at++];
        view.push_back(width);
      }
    };
    for (size_t j = start; j < end; ++j) {
      batch(axes[j]);
      transformed.push_back(int64_t(view.size()));
      view.push_back(shape[at++]);
    }
    batch(int64_t(shape.size()));
    stages.emplace_back(std::move(view), std::move(transformed));
    end = start;
  }
  return stages;
}

/// Unit axes common to every edge of a product, counted from the right
/// because maps can introduce leading coil axes. Strip outer axes first so
/// subsequent offsets remain valid. No transform may lose its last axis.
inline std::vector<int> unit_axes(const std::vector<Shape> &edges,
                                  const std::vector<std::vector<int>> &transforms) {
  if (edges.empty() || transforms.empty())
    return {};
  size_t rank = edges.front().size();
  for (const auto &edge : edges)
    rank = std::min(rank, edge.size());
  std::vector<int> drop;
  for (size_t back = rank; back; --back)
    if (std::all_of(edges.begin(), edges.end(), [back](const Shape &edge) {
          return edge[edge.size() - back] == 1;
        }))
      drop.push_back(int(back));
  for (const auto &axes : transforms)
    if (std::all_of(axes.begin(), axes.end(), [&](int axis) {
          return std::find(drop.begin(), drop.end(), axis) != drop.end();
        }))
      return {};
  return drop;
}

/// Independent item axes, largest first to minimize the bytes of a
/// single place. Ties keep their source order. The binding probe checks
/// legality against the actual operators before any view is used.
inline std::vector<std::vector<int>> item_orders(Shape image, std::vector<int> seen) {
  if (image.size() > 32)
    return {};
  std::vector<std::vector<int>> orders;
  for (int axis = 0; axis < int(image.size()); ++axis) {
    if (image[axis] < 2 || std::find(seen.begin(), seen.end(), axis) != seen.end())
      continue;
    auto &order = orders.emplace_back();
    order.push_back(axis);
    for (int i = 0; i < int(image.size()); ++i)
      if (i != axis)
        order.push_back(i);
  }
  std::stable_sort(orders.begin(), orders.end(), [&](const auto &a, const auto &b) {
    return image[a.front()] > image[b.front()];
  });
  return orders;
}

/// A sum of Cartesian products can share a place layout on a card.
/// On a processor it goes through the general passes instead. Without
/// either layout try frames. Also let the passes compete with a plain
/// product on the processor.
template <class Several>
bool frames_first(bool enabled, bool flat, bool plain, bool card, Several several) {
  if (!flat && card)
    flat = several();
  return enabled && (!flat || (plain && !card));
}

/// Try an independent cut through the general passes before binding an
/// existing frame decomposition. A larger count means less live data per
/// item. Only compare the first feasible (largest) axis and preserve the
/// original split on ties. General cuts on a card still require opt-in.
/// Earlier ten-step CPU CG measurements (ms, readout vs frame): 20 of
/// 24 x 128^2, 6 coils, 4 threads 424 vs 941; 4 of 128^3, 4 coils, 4
/// threads 384 vs 393; 8 of 160^2 x 64, 4 coils, 2 threads 1450 vs 2765.
template <class Plain, class Summed, class Probe, class Bind>
bool select_frames(const Shape &image, const std::vector<int> &seen,
                   const std::vector<int> &axes, int64_t count, bool card, int64_t asked,
                   bool sure, double vectors, Plain plain, Summed summed, Probe probe, Bind bind) {
  const bool existing = count >= 0;
  if ((!card || (!existing && asked > 0)) && (!existing || plain())) {
    const bool sum = summed();
    for (const auto &order : item_orders(image, seen)) {
      if (!probe(order, sure || existing || sum))
        continue;
      const int axis = order.front();
      const bool different = axes.size() != 1 || axes.front() != axis;
      // A sum can win even when small: ten steps on 96^3, 6 coils,
      // 3 shots, 4 threads took 184 ms vs 330 ms whole. Override only
      // the admission estimate, never the live vector count of the solve.
      if ((!existing || (different && image[axis] > count)) &&
          bind(true, sum ? std::numeric_limits<double>::infinity() : vectors))
        return true;
      break;
    }
  }
  return existing && bind(false, vectors);
}

/// A single frame may benefit from reordering or a nested linear solve.
/// Probe for such a layout only when this would change the decision.
template <class Flat>
bool direct_parts(bool frames, int64_t width, bool nested, bool card, bool admm, Flat flat) {
  return !frames || width > 1 || nested || (card && !admm) || !flat();
}

/// Permutations of a volume into independent planes.  Keep coefficient
/// axes ahead of the remaining spatial axes. Prefer the fastest axis,
/// unless a caller requested a specific sequence (including no axes).
inline std::vector<std::vector<int>> volume_orders(int rank, std::vector<int> axes,
                                                    bool automatic) {
  if (rank < 3 || rank > 32)
    return {};
  if (automatic)
    axes = {2, 1, 0};
  std::vector<std::vector<int>> result;
  for (int axis : axes) {
    if (axis < 0 || axis >= 3)
      return {};
    int first = rank - 3 + axis;
    auto &order = result.emplace_back();
    order.push_back(first);
    for (int i = 0; i < rank; ++i)
      if (i != first)
        order.push_back(i);
  }
  return result;
}

/// Probe lazily. Reading all the weights to establish every legal
/// direction would synchronize a card even after the first success.
template <class Probe>
inline std::vector<int> volume(int rank, std::vector<int> axes, bool automatic, Probe probe) {
  for (const auto &order : volume_orders(rank, std::move(axes), automatic))
    if (probe(order.front() - (rank - 3)))
      return order;
  return {};
}

/// A product that falls apart into places along the axis `order[0]`.
struct Product {
  std::vector<int> order; // of the caller's axes
  Shape image;            // in that order
  int64_t coils = 1, count = 1;
  int64_t maps = 0;     // bytes of the maps of a place that a whole solve reads where they lie
  int64_t at_once = 0;  // places it goes by, whatever they cost; 0: it does not say
  bool several = false; // a sum, which has only this to bring its axes into an order
  bool phased = false;  // a weight of the image goes into its maps
  bool folded = false;  // a regular pattern, for which a card has short transforms
};

struct Prior {
  uint32_t across = 0;  // the axes along which it looks from one voxel to another
  bool whole = false;   // it has arrays for the whole image
};

struct Solve {
  bool card = false;
  int64_t threads = 1, applications = 0;
  double vectors = 0; // arrays like the image that it holds
  int64_t budget = 0; // bytes
};

/// What was asked for by hand: 0 or 1 to say no or yes, or -1.  Of places: 0 never, 1 by
/// the rule even where a card would rather not, more: so many at a time.
using Asked = int;
constexpr Asked OPEN = -1;

/// Products from which one more pass over the maps is nothing.
constexpr int64_t ENOUGH = 4;

/// Whether a solve may go by places at all: asked before anything is read of its operator.
inline bool open(int64_t applications, int64_t asked) {
  return asked != 0 && applications >= ENOUGH;
}

/// A card's short transforms are of whole volumes.  A40, 12 coils, ten products of
/// conjugate gradients, ms and MiB by places and whole: 32 x 432 x 496 68.0, 262 and 50.6,
/// 209; 90 x 128 x 128 39.5, 196 and 10.3, 46; 4 x 240 x 240 9.9, 31 and 3.1, 7.
inline bool rather_whole(const Product &p, const Solve &s, int64_t asked) {
  return s.card && p.folded && asked == OPEN;
}

inline bool looks(uint32_t across, const Product &p) { return across >> p.order[0] & 1; }

inline bool turned(const Product &p, const Solve &s, Asked order) {
  const Shape plane(p.image.end() - 2, p.image.end());
  return order != OPEN ? order != 0
                       : cost::turned(p.image[0], plane, p.coils, p.count, s.applications,
                                      s.threads);
}

/// A few places at a time: which of the products, best first, and so many; no places for
/// all of them at once.  `terms`: the axes of finite differences beside the product.
template <class Bind>
inline std::pair<int, int64_t> select_places(const std::vector<Product> &products,
                                      const std::vector<Prior> &priors,
                                      const std::vector<uint32_t> &terms, const Solve &s,
                                      int64_t asked, Asked order, Bind bind) {
  if (!open(s.applications, asked))
    return {0, 0};
  const int64_t many = asked > 1 ? asked : 0;
  for (std::size_t k = 0; k < products.size(); ++k) {
    const Product &p = products[k];
    if (std::any_of(priors.begin(), priors.end(),
                    [&](const Prior &q) { return q.whole || looks(q.across, p); }) ||
        std::any_of(terms.begin(), terms.end(), [&](uint32_t t) { return looks(t, p); }))
      continue;
    if (rather_whole(p, s, asked))
      return {0, 0};
    const int64_t all = p.image[0];
    if (p.at_once > 0 && !many) {
      if (bind(k))
        return {int(k), std::min(p.at_once, all)};
      continue;
    }
    // On a processor neither its size nor the memory of the solver's vectors speaks for a
    // sum as it lies.  A card takes as many places as fill it, of a sum too.
    const double vectors =
        p.several && !s.card ? std::numeric_limits<double>::infinity() : s.vectors;
    const Shape plane(p.image.end() - 2, p.image.end());
    int64_t size = cost::places_at_once(s.card, all, plane, p.coils, p.count, vectors,
                                        s.applications, s.threads, s.budget, many);
    if (p.several && !size && turned(p, s, order))
      size = all;
    // With their maps, as many bytes as a solve of the whole, which copies none.
    const double whole = s.vectors * p.count * cost::COMPLEX * cost::entries(plane);
    if (p.maps && !many && size * (p.maps + whole) >= all * whole)
      size = 0;
    // A prior may only know how to bind some legal permutations.
    // Once the model chooses the whole image, do not probe alternatives.
    if (!size || bind(k))
      return {int(k), size};
  }
  return {0, 0};
}

inline std::pair<int, int64_t> places(const std::vector<Product> &products,
                                      const std::vector<Prior> &priors,
                                      const std::vector<uint32_t> &terms, const Solve &s,
                                      int64_t asked, Asked order) {
  return select_places(products, priors, terms, s, asked, order, [](std::size_t) { return true; });
}

/// Of fits of a signal model (_fits.py), each a solve of its own; 0 for all at once.
inline int64_t fits(const Product &p, const Solve &s, int64_t asked, Asked order) {
  int64_t size = 0;
  if (!s.card || asked > 1)
    size = places({p}, {}, {}, s, asked, order).second;
  else if (open(s.applications, asked) && !rather_whole(p, s, asked))
    size = cost::fits_at_once(p.image[0], cost::entries(Shape(p.image.end() - 2, p.image.end())),
                              p.coils, p.count, s.vectors, s.budget);
  return size < p.image[0] ? size : 0;
}

/// Items with an operator each (_items.py), `each` entries; 0 for all together.  `brought`:
/// see `cost::items_at_once`.
inline int64_t items(int64_t count, int64_t each, bool whole, bool brought, const Solve &s,
                     int64_t asked) {
  if (!open(s.applications, asked))
    return 0;
  return cost::items_at_once(s.card, count, each, whole, brought, s.vectors, s.threads,
                             asked > 1 ? asked : 0, s.budget);
}

/// Whether the vectors of a solve of the whole are more than the budget of a card holds, so
/// that some of them would wait in host memory and cross in every iteration.
inline bool crowded(int64_t points, const Solve &s) {
  return s.card && s.budget > 0 && s.vectors * cost::COMPLEX * double(points) > double(s.budget);
}

/// Prefer a legal straight readout over moving the maps. A sum has
/// already established a common order. For a single volume that would
/// spill, admit every other independent axis in the usual priority.
template <class Add, class Probe>
void place_candidates(int axis, bool several, int64_t points, const Solve &solve,
                      Add add, Probe probe) {
  if (axis < 0 || axis >= 3 || points <= 0)
    throw std::invalid_argument("invalid volume for place selection");
  if (solve.card)
    add(true);
  add(false);
  if (!several && crowded(points, solve))
    for (const auto &order : volume_orders(3, {}, true))
      if (order.front() != axis && !probe(order.front()))
        break;
}

/// Price the first slab with launch costs. Subsequent slabs overlap
/// submission, including the final full-width slab that starts early.
inline double queued_product(int64_t places, int64_t width, double first, double queued) {
  if (width <= 0 || places <= 0 || width > places)
    throw std::invalid_argument("invalid queued slab width");
  return first + ((places - 1) / width) * queued;
}

/// A solve on a card, one way or the other: seconds of its products, all places of the
/// image together.  Of the places, only the first have a card that waits for them: the
/// launches of the others cost nothing beside its work.  A40, 8 coils, 48 of 192 and 32 of
/// 256 places: a product alone as told, 5 and 13 % slower than whole, but a whole solve by
/// conjugate gradients 14 and 13 % faster.
struct Products {
  double whole = 0, few = 0;
};

/// Bytes that move for a byte of the coil maps when places are brought into an array of
/// their own, and those more with a weight of the image: that is PyTorch's.  A40, 8 coils,
/// 192^3 and 256^3: 11 and 27 ms a solve more for a phase, with maps of 432 and 1024 MiB.
constexpr double BROUGHT = 4, WEIGHED = 14;

/// Whether a card solves for so many places at a time, rather than for all as they lie:
/// what is faster, unless the whole does not fit, and of about equals (`machines::taken`)
/// what holds less.  Where the whole goes by the same passes, as it lies in their order or
/// is brought into it once (`turns`, see `Lending` in _layout.py), it needs no copies and
/// fewer launches, and stays whole.  A40, seven volumes, 4 to 24 coils: places take 7 to
/// 18 % longer then, and 21 to 35 % less for conjugate gradients on images that lie
/// otherwise.  `memory`: bytes a second.  `maps`: bytes of all of them.  `terms`: of a
/// sum, which each have a weight of the image if there is one: the whole has a pass over
/// the image for it on either side of every product, the places have it in their maps.
inline bool apart_on_card(const Product &p, const Solve &s, const Products &one, int64_t size,
                          int64_t maps, int64_t terms, double memory, bool turns) {
  const double image = cost::COMPLEX * double(cost::entries(p.image));
  const double weights = p.phased ? 6 * image * double(terms) / memory : 0;
  const double bring = (BROUGHT + (p.phased ? WEIGHED : 0)) * double(maps * terms) / memory;
  const double times = double(s.applications);
  const double places = double(size) * image / double(p.image[0]);
  const double own = places * (s.vectors + 2 + double(p.coils) / double(p.count));
  const double whole = image * (s.vectors + (p.phased ? 2 : 0));
  if (s.budget > 0 && whole > double(s.budget) && own < whole)
    return true;
  if ((turns || std::is_sorted(p.order.begin(), p.order.end())) && !p.phased && !p.several)
    return false;
  return machines::taken({times * one.few + bring, times * (one.whole + weights)},
                         {int64_t(own), int64_t(whole)}) == 0;
}

enum class Maps : int { AsTheyLie, Copied, Lent };

/// All places at once on a card, in the order of its planes: with a `copy` of the maps in
/// that order, or the maps turned where they lie and back (`lend`: nobody looks at them
/// meanwhile).  `copies`: what goes for speed alone may take memory; `spare`: so much.
/// `asked`: 0 never, 1 copied, 2 lent.
inline Maps turned_on_card(int64_t applications, int64_t copy, int64_t points, int64_t spare,
                           bool copies, bool lend, Asked asked) {
  if ((asked == 1 || (asked == OPEN && copies)) &&
      cost::copied_on_card(applications, copy, points, spare))
    return Maps::Copied;
  const bool lent = asked == 2 || (asked == OPEN && cost::lent_on_card(applications));
  return lend && lent ? Maps::Lent : Maps::AsTheyLie;
}

/// All places at once in the order of the product, on a processor.  The coil maps are
/// gathered a few places at a time from where they lie, and with a phase of the image
/// multiplied by it there: a copy in this order takes as many images as there are coils
/// and is no faster.  4 cores, FISTA with wavelets along all three axes, 128^3 with 8
/// coils: 354 ms and 3 images against 371 and 11; with a phase of 96 x 128 x 128 224 and
/// 218 ms; two shots with a phase each 351 and 356 ms, 4 and 16 images.
inline bool ordered(const Product &p, const Solve &s, Asked order) { return turned(p, s, order); }

} // namespace mrlang::arrange

#endif // MRLANG_COMMON_ARRANGE_H
