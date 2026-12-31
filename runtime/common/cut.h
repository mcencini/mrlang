// One place of a product whose places along an axis of the image have nothing to do with
// one another, as those along a readout that no factor transforms or mixes.
//
// The factors are those of compose.h, in the order in which they are applied.  Each says
// what it does to the axis: leaves it, moves it somewhere else, or joins its entries, and
// then there are no places.  Weights that vary along it are told with every run, `step`
// bytes on for the next place.  No kind of product has a name here.

#ifndef MRLANG_COMMON_CUT_H
#define MRLANG_COMMON_CUT_H

#include <cstdint>
#include <vector>

#include "compose.h"

namespace mrlang {
namespace compose {

struct Cut {
  struct Move {
    const char *data = nullptr; ///< of the first place; null: what is gathered for each
    int64_t step = 0;           ///< bytes from one place to the next
  };
  std::vector<Factor> factors; ///< of one place, with the numbers of `moves` as addresses
  std::vector<Move> moves;
  const char *why = nullptr; ///< there are none
};

/// Where the entries along axis `at` on one side of a factor are on its other side, or -1.
inline int64_t across(const Factor &f, int64_t at, bool from_in) {
  const int64_t *const a = from_in ? f.in : f.out, *const b = from_in ? f.out : f.in;
  const int64_t n = from_in ? f.in_rank : f.out_rank, m = from_in ? f.out_rank : f.in_rank;
  int64_t to = -1;
  if (f.kind == Factor::ORDER) {
    if (!from_in)
      to = f.axes[at];
    else
      for (int64_t k = 0; k < m; ++k)
        to = f.axes[k] == at ? k : to;
  } else if (f.kind == Factor::VIEW) { // with as many entries in front of it as before
    int64_t before = 1, here = 1;
    for (int64_t k = 0; k < at; ++k)
      before *= a[k];
    for (int64_t k = 0; k < m && to < 0; here *= b[k++])
      to = here == before && b[k] == a[at] ? k : to;
  } else
    to = at + m - n; // new axes come in front
  return to >= 0 && to < m && a[at] == b[to] ? to : -1;
}

/// The product at one of the places along `axis` of its input.  Weights at `gathered` are
/// brought together for each place, one entry behind the other, and those at `dropped`
/// are in them by then.
inline Cut cut(const std::vector<Factor> &given, int64_t axis, const char *gathered = nullptr,
               const char *dropped = nullptr) {
  Cut c;
  auto no = [&](const char *why) {
    c.factors.clear(), c.moves.clear();
    c.why = why;
    return c;
  };
  int64_t at = axis;
  for (Factor f : given) {
    const bool forward = !f.adjoint;
    if (at >= (forward ? f.in_rank : f.out_rank))
      return no("no such axis");
    const int64_t to = across(f, at, forward);
    if (to < 0)
      return no("the places are taken apart or left out");
    const int64_t i = forward ? at : to, o = forward ? to : at;
    int64_t *varies = nullptr; // how far apart the weights of two places are
    switch (f.kind) {
    case Factor::VIEW:
    case Factor::ORDER:
    case Factor::SCALE:
    case Factor::RESIZE:
      break;
    case Factor::WEIGHTS:
      if (f.flags & Factor::EXPANDED)
        return no("weights that are made where they are used");
      varies = &f.strides[o];
      break;
    case Factor::MATRIX:
      if ((f.flags & Factor::BLENDED) || f.axes[0])
        return no("a matrix that is read through a table");
      if (o == f.axis)
        return no("the places are mixed");
      varies = o > f.axis ? &f.strides[1 + o - f.axis] : nullptr;
      break;
    case Factor::TRANSFORM:
      if (f.axes[o])
        return no("the places are transformed");
      break;
    case Factor::ROLL:
      if (o == f.axis)
        return no("the places are rolled");
      break;
    case Factor::REAL:
      if (i == 0 && f.axis != f.in[0])
        return no("some places are real");
      f.axis = i == 0 ? 1 : f.axis;
      break;
    default:
      return no("a factor that says nothing of its places");
    }
    f.in[i] = f.out[o] = 1;
    at = to;
    if (dropped && f.kind == Factor::WEIGHTS && f.data == dropped)
      continue;
    const bool together = gathered && f.kind == Factor::WEIGHTS && f.data == gathered;
    if (varies && (*varies || together)) {
      if (told_as(f.data))
        return no("weights that are told already");
      c.moves.push_back(together ? Cut::Move{}
                                 : Cut::Move{f.data, *varies * bytes_of(unsigned(f.type))});
      f.data = reinterpret_cast<const char *>(intptr_t(int64_t(c.moves.size()) << TOLD));
      if (together) {
        int64_t step = 1;
        for (int64_t k = f.out_rank - 1; k >= 0; --k) {
          const bool there = f.out[k] > 1 && f.strides[k]; // not what all share
          f.strides[k] = there ? step : 0;
          step *= there ? f.out[k] : 1;
        }
      }
      *varies = 0;
    }
    c.factors.push_back(f);
  }
  if (at != axis)
    c.why = "the places end elsewhere";
  return c;
}

} // namespace compose
} // namespace mrlang

#endif
