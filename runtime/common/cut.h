// One place, or a few, of a product whose places along an axis of the image have nothing to
// do with one another, as those along a readout that no factor transforms or mixes.
//
// The factors are those of compose.h, in the order in which they are applied.  Each says
// what it does to the axis: leaves it, moves it somewhere else, or joins its entries, and
// then there are no places.  Weights that vary along it are told with every run, `step`
// bytes on for the next place.  No kind of product has a name here.

#ifndef MRLANG_COMMON_CUT_H
#define MRLANG_COMMON_CUT_H

#include <cstdint>
#include <cstring>
#include <vector>

#include "compose.h"

namespace mrlang {
namespace compose {

struct Cut {
  struct Move {
    const char *data = nullptr; ///< of the first place; null: what is gathered for each
    int64_t step = 0;           ///< bytes from one place to the next
    /// Weights that are packed for these places, of so many bytes each, with the lengths
    /// and the strides that they have where they lie, in entries: none to read them there.
    int64_t entry = 0;
    std::vector<int64_t> shape, far;
    int64_t bytes() const {
      int64_t n = entry;
      for (const int64_t k : shape)
        n *= k;
      return n;
    }
    /// The first `rows()` of them lie one behind the other in `into`.
    int64_t rows() const { return shape.size() < 2 ? 1 : bytes() / (entry * shape.back()); }
    void pack(int64_t first, char *into, int64_t row, int64_t end) const {
      const int64_t n = shape.back(), jump = far.back();
      for (; row < end; ++row) {
        int64_t at = 0, left = row;
        for (size_t k = shape.size() - 1; k-- > 0; left /= shape[k])
          at += left % shape[k] * far[k];
        const char *const from = data + first * step + at * entry;
        char *const to = into + row * n * entry;
        if (jump == 1)
          std::memcpy(to, from, size_t(n * entry));
        else if (entry == 8)
          spread<double>(to, from, n, jump);
        else if (entry == 4)
          spread<float>(to, from, n, jump);
        else
          spread<int16_t>(to, from, n, jump);
      }
    }

  private:
    template <class T> static void spread(char *to, const char *from, int64_t n, int64_t jump) {
      for (int64_t k = 0; k < n; ++k)
        reinterpret_cast<T *>(to)[k] = reinterpret_cast<const T *>(from)[k * jump];
    }
  };
  std::vector<Factor> factors; ///< of `size` places, with the numbers of `moves` as addresses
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

/// The bytes of an entry of the weights of `f`, if the places lie between others there, or 0.
inline int64_t pack(const Factor &f, int64_t apart) {
  bool between = false;
  for (int64_t k = 0; k < f.out_rank; ++k)
    between |= f.out[k] > 1 && f.strides[k] > apart;
  return between && apart > 0 ? bytes_of(unsigned(f.type)) : 0;
}

/// The product at `size` neighbours of the places along `axis` of its input.  Weights at
/// `gathered` are brought together for each place, one entry behind the other, and those at
/// `dropped` are in them by then: of one place alone.  `packed`: weights whose places lie
/// between those of others are packed for the places at hand, which all runs on them share.
inline Cut cut(const std::vector<Factor> &given, int64_t axis, int64_t size = 1,
               const char *gathered = nullptr, const char *dropped = nullptr,
               bool packed = false) {
  Cut c;
  auto no = [&](const char *why) {
    c.factors.clear(), c.moves.clear();
    c.why = why;
    return c;
  };
  if (gathered && size != 1)
    return no("only the weights of one place are gathered");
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
      f.axis = i == 0 ? size : f.axis;
      break;
    default:
      return no("a factor that says nothing of its places");
    }
    if (size > f.in[i])
      return no("fewer places than that");
    f.in[i] = f.out[o] = size;
    at = to;
    if (dropped && f.kind == Factor::WEIGHTS && f.data == dropped)
      continue;
    const bool together = gathered && f.kind == Factor::WEIGHTS && f.data == gathered;
    if (varies && (*varies || together)) {
      if (told_as(f.data))
        return no("weights that are told already");
      Cut::Move move;
      if (!together) {
        move.data = f.data, move.step = *varies * bytes_of(unsigned(f.type));
        move.entry = packed && f.kind == Factor::WEIGHTS ? pack(f, *varies) : 0;
        for (int64_t k = 0; move.entry && k < f.out_rank; ++k)
          if (f.out[k] > 1 && f.strides[k])
            move.shape.push_back(f.out[k]), move.far.push_back(f.strides[k]);
        move.entry = move.shape.empty() ? 0 : move.entry;
      }
      size_t alike = 0; // the maps and their adjoint
      while (alike < c.moves.size() &&
             !(move.entry && c.moves[alike].data == move.data && c.moves[alike].step == move.step &&
               c.moves[alike].entry == move.entry && c.moves[alike].shape == move.shape &&
               c.moves[alike].far == move.far))
        ++alike;
      const bool pack_it = move.entry != 0;
      if (alike == c.moves.size())
        c.moves.push_back(std::move(move));
      f.data = reinterpret_cast<const char *>(intptr_t(int64_t(alike + 1) << TOLD));
      if (together || pack_it) {
        int64_t step = 1;
        for (int64_t k = f.out_rank - 1; k >= 0; --k) {
          const bool there = f.out[k] > 1 && f.strides[k]; // not what all share
          f.strides[k] = there ? step : 0;
          step *= there ? f.out[k] : 1;
        }
      }
      *varies = size == 1 ? 0 : *varies; // of a pack too, where they are neighbours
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
