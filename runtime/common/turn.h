/// A product told in records (`Factor`, compose.h), on images whose last axes lie in
/// another order.
///
/// Weights carry a stride for each axis and transforms name theirs, so the records of the
/// turned product are the old ones with their axes relabelled: no weight is copied, and
/// the plan made of them reads the old weights from arrays in the new order.
#ifndef MRLANG_TURN_H
#define MRLANG_TURN_H

#include "compose.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mrlang::turn {

using compose::Factor;

/// The last axes of an array in another order: the new axis i is the old one `order[i]`,
/// both counted from the first of them.
class Turned {
  const std::vector<int64_t> &order;
  std::vector<int64_t> to; // where an old axis goes
  int64_t many() const { return int64_t(order.size()); }

public:
  explicit Turned(const std::vector<int64_t> &given) : order(given), to(given.size(), -1) {
    for (int64_t i = 0; i < many(); ++i) {
      if (order[i] < 0 || order[i] >= many() || to[order[i]] >= 0)
        throw std::invalid_argument("an order names every axis once");
      to[order[i]] = i;
    }
  }

  /// Whether axis `a` of `rank` keeps its place.
  bool stays(int64_t a, int64_t rank) const { return before(a, rank) == a; }
  /// The old axis that is the new axis `a`, of `rank`.
  int64_t before(int64_t a, int64_t rank) const {
    const int64_t lead = rank - many();
    return a < lead ? a : lead + order[a - lead];
  }
  /// The new place of the old axis `a`, of `rank`.
  int64_t after(int64_t a, int64_t rank) const {
    const int64_t lead = rank - many();
    return a < lead ? a : lead + to[a - lead];
  }
  /// One number an axis, for axes that are the last of an array.
  bool turn(int64_t *n, int64_t rank) const {
    if (rank < many())
      return false;
    const std::vector<int64_t> old(n, n + rank);
    for (int64_t a = 0; a < rank; ++a)
      n[a] = old[before(a, rank)];
    return true;
  }

  /// The record of the turned factor, or false where it says something about the axes that
  /// does not survive.
  bool turn(Factor &g) const {
    const Factor f = g;
    if (f.kind == Factor::END)
      return true;
    if (!turn(g.in, g.in_rank) || !turn(g.out, g.out_rank))
      return false;
    const int64_t in = f.in_rank, out = f.out_rank;
    switch (f.kind) {
    case Factor::WEIGHTS:
      return turn(g.strides, out);
    case Factor::MATRIX: {
      const int64_t behind = in - f.axis - 1; // the axes that its strides behind it are of
      const bool runs = !(f.flags & Factor::BLENDED) && f.axes[0] && f.axes[1];
      return behind >= many() && turn(g.strides + 2, behind) && (!runs || stays(in - 1, in));
    }
    case Factor::TRANSFORM:
      return turn(g.axes, in);
    case Factor::RESIZE:
    case Factor::SCALE:
      return true;
    case Factor::REAL: // of the first entries along the first axis, or of all
      if (f.axis >= f.in[0]) {
        g.axis = g.in[0];
        return true;
      }
      return stays(0, in);
    case Factor::VIEW: { // what it joins or takes apart may not be among them
      bool same = true;
      for (int64_t k = 1; k <= many(); ++k)
        same = same && f.in[in - k] == f.out[out - k];
      return same;
    }
    case Factor::ORDER:
      for (int64_t a = 0; a < out; ++a)
        g.axes[a] = after(f.axes[before(a, out)], in);
      return true;
    case Factor::ROLL:
      g.axis = after(f.axis, in);
      return true;
    case Factor::TERMS: // an axis that the terms share out is no axis of theirs
      return f.axis < in - many() && f.axes[0] < out - many();
    case Factor::GATHER: // the axes of its table, one behind the other
      g.axis = after(f.axis, in);
      for (int64_t k = 0; k < f.type; ++k)
        if (after(f.axis + k, in) != g.axis + k)
          return false;
      return in == out;
    }
    return false;
  }
};

/// The lengths of the last axes of what a factor is given.  A record may name fewer axes
/// than the one before it, or more, but as images are packed those that are turned are the
/// same ones where they have the same lengths.
class Ends {
  using Lengths = std::vector<int64_t>;
  std::size_t many;
  Lengths now, out;
  struct Terms {
    Lengths in, out;
    int64_t left;
  };
  std::vector<Terms> open;

  bool last(const int64_t *n, int64_t rank, Lengths *to) const {
    if (rank < int64_t(many))
      return false;
    to->assign(n + rank - many, n + rank);
    return true;
  }

public:
  Ends(std::size_t axes, const Lengths &from, const Lengths &to) : many(axes) {
    if (!last(from.data(), int64_t(from.size()), &now) || !last(to.data(), int64_t(to.size()), &out))
      throw std::invalid_argument("an order is of axes that the images have");
  }
  bool follows(const Factor &f) {
    if (f.kind == Factor::END) {
      if (open.empty() || now != open.back().out)
        return false;
      now = open.back().in;
      if (--open.back().left == 0) {
        now = open.back().out;
        open.pop_back();
      }
      return true;
    }
    Lengths in, to;
    if (!last(f.adjoint ? f.out : f.in, f.adjoint ? f.out_rank : f.in_rank, &in) ||
        !last(f.adjoint ? f.in : f.out, f.adjoint ? f.in_rank : f.out_rank, &to) || in != now)
      return false;
    if (f.kind == Factor::TERMS)
      open.push_back({in, to, f.type});
    else
      now = to;
    return true;
  }
  bool done() const { return open.empty() && now == out; }
};

/// The words of the records of a product between images of these shapes, on arrays whose
/// last axes are the old ones in this order; nothing where a factor does not allow it.
inline std::vector<int64_t> turned(std::vector<int64_t> words, const std::vector<int64_t> &order,
                                   const std::vector<int64_t> &from, const std::vector<int64_t> &to) {
  constexpr std::size_t each = sizeof(Factor) / sizeof(int64_t);
  if (words.size() % each)
    throw std::invalid_argument("a factor is a whole record");
  const Turned way(order);
  Ends ends(order.size(), from, to);
  for (std::size_t at = 0; at < words.size(); at += each) {
    Factor f;
    std::memcpy(&f, &words[at], sizeof f);
    if (!ends.follows(f) || !way.turn(f))
      return {};
    std::memcpy(&words[at], &f, sizeof f);
  }
  return ends.done() ? words : std::vector<int64_t>{};
}

} // namespace mrlang::turn

#endif
