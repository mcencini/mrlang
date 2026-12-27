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
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "cost.h"

namespace mrlang::arrange {

using cost::Shape;

/// A product that falls apart into places along the axis `order[0]`.
struct Product {
  std::vector<int> order; // of the caller's axes
  Shape image;            // in that order
  int64_t coils = 1, count = 1;
  int64_t maps = 0;     // bytes of the maps of a place that a whole solve reads where they lie
  int64_t at_once = 0;  // places it goes by, whatever they cost; 0: it does not say
  bool several = false; // a sum, which has only this to bring its axes into an order
  bool phased = false;  // a weight of the image goes into its maps
};

struct Prior {
  uint32_t across = 0;  // the axes along which it looks from one voxel to another
  bool whole = false;   // it has arrays for the whole image
  bool follows = false; // its step follows a product place by place (sweep.h)
};

struct Solve {
  bool card = false;
  int64_t threads = 1, applications = 0;
  double vectors = 0; // arrays like the image that it holds
  int64_t budget = 0; // bytes
};

/// What was asked for by hand: 0 or 1 to say no or yes, or -1.
using Asked = int;
constexpr Asked OPEN = -1;

inline bool looks(uint32_t across, const Product &p) { return across >> p.order[0] & 1; }

inline bool turned(const Product &p, const Solve &s, Asked order) {
  const Shape plane(p.image.end() - 2, p.image.end());
  return order != OPEN ? order != 0
                       : cost::turned(p.image[0], plane, p.coils, p.count, s.applications,
                                      s.threads);
}

/// A few places at a time: which of the products, best first, and so many; no places for
/// all of them at once.  `terms`: the axes of finite differences beside the product.
/// `asked`: so many places, or 0.
inline std::pair<int, int64_t> places(const std::vector<Product> &products,
                                      const std::vector<Prior> &priors,
                                      const std::vector<uint32_t> &terms, const Solve &s,
                                      int64_t asked, Asked order) {
  for (std::size_t k = 0; k < products.size(); ++k) {
    const Product &p = products[k];
    if (std::any_of(priors.begin(), priors.end(),
                    [&](const Prior &q) { return q.whole || looks(q.across, p); }) ||
        std::any_of(terms.begin(), terms.end(), [&](uint32_t t) { return looks(t, p); }))
      continue;
    const int64_t all = p.image[0];
    if (p.at_once > 0 && asked <= 0)
      return {int(k), std::min(p.at_once, all)};
    // Neither its size nor the memory of the solver's vectors speaks for a sum as it lies.
    const double vectors = p.several ? std::numeric_limits<double>::infinity() : s.vectors;
    const Shape plane(p.image.end() - 2, p.image.end());
    int64_t size = cost::places_at_once(s.card, all, plane, p.coils, p.count, vectors,
                                        s.applications, s.threads, s.budget, asked);
    if (p.several && !size && turned(p, s, order))
      size = all;
    // With their maps, as many bytes as a solve of the whole, which copies none.
    const double whole = s.vectors * p.count * cost::COMPLEX * cost::entries(plane);
    if (p.maps && asked <= 0 && size * (p.maps + whole) >= all * whole)
      size = 0;
    return {int(k), size};
  }
  return {0, 0};
}

enum class Maps : int { AsTheyLie, Copied, Gathered };

/// All places at once in the order of the product, on a processor: with a copy of the
/// maps, read once a product, or gathered a few places at a time from where they lie,
/// once for all products of a place that follow one another.  `trips`: nothing in the
/// solver's loop asks for a whole image.
inline Maps ordered(const Product &p, const std::vector<Prior> &priors, const Solve &s, bool trips,
                    Asked order, Asked gathered) {
  if (!turned(p, s, order))
    return Maps::AsTheyLie;
  const int64_t copy = cost::COMPLEX * p.coils * cost::entries(p.image) / p.count;
  if (gathered != OPEN)
    return !gathered ? Maps::Copied : p.phased ? Maps::AsTheyLie : Maps::Gathered;
  const bool inside = trips && std::all_of(priors.begin(), priors.end(), [&](const Prior &q) {
                        return q.follows && !looks(q.across, p);
                      });
  if (!cost::scattered(p.count, copy, s.budget, inside))
    return Maps::Copied;
  if (!p.phased)
    return Maps::Gathered;
  return 2 * copy > s.budget ? Maps::AsTheyLie : Maps::Copied; // it goes into a copy
}

} // namespace mrlang::arrange

#endif // MRLANG_COMMON_ARRANGE_H
