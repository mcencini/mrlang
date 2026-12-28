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
#include "machines.h"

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
  bool folded = false;  // a regular pattern, for which a card has short transforms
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
inline std::pair<int, int64_t> places(const std::vector<Product> &products,
                                      const std::vector<Prior> &priors,
                                      const std::vector<uint32_t> &terms, const Solve &s,
                                      int64_t asked, Asked order) {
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
    if (p.at_once > 0 && !many)
      return {int(k), std::min(p.at_once, all)};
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
    return {int(k), size};
  }
  return {0, 0};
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

/// Items with an operator each (_items.py), `each` entries; 0 for all together.
inline int64_t items(int64_t count, int64_t each, bool whole, const Solve &s, int64_t asked) {
  return !open(s.applications, asked) ? 0
                                      : cost::items_at_once(s.card, count, each, whole, s.vectors,
                                                            s.threads, asked > 1 ? asked : 0);
}

/// A solve on a card, one way or the other: seconds of its products, all places of the
/// image together.
struct Products {
  double whole = 0, few = 0;
};

/// Bytes that move for a byte of the coil maps when places are brought into an array of
/// their own, and those more with a weight of the image: that is PyTorch's.  A40, 8 coils,
/// 192^3 and 256^3: 11 and 27 ms a solve more for a phase, with maps of 432 and 1024 MiB.
constexpr double BROUGHT = 4, WEIGHED = 14;

/// Whether a card solves for so many places at a time, rather than for all as they lie:
/// what is faster, and of about equals (`machines::taken`) what holds less.  `memory`:
/// bytes a second.  `maps`: bytes of all of them.  `terms`: of a sum, which each have a
/// weight of the image if there is one: the whole has a pass over the image for it on
/// either side of every product, the places have it in their maps.
inline bool apart_on_card(const Product &p, const Solve &s, const Products &one, int64_t size,
                          int64_t maps, int64_t terms, double memory) {
  const double image = cost::COMPLEX * double(cost::entries(p.image));
  const double weights = p.phased ? 6 * image * double(terms) / memory : 0;
  const double bring = (BROUGHT + (p.phased ? WEIGHED : 0)) * double(maps * terms) / memory;
  const double times = double(s.applications);
  const double places = double(size) * image / double(p.image[0]);
  const double own = places * (s.vectors + 2 + double(p.coils) / double(p.count));
  const double whole = image * (s.vectors + (p.phased ? 2 : 0));
  return machines::taken({times * one.few + bring, times * (one.whole + weights)},
                         {int64_t(own), int64_t(whole)}) == 0;
}

enum class Maps : int { AsTheyLie, Copied, Gathered, Lent };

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
