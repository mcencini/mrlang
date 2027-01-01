// One place, or a few, of a product whose places along an axis of the image have nothing to
// do with one another, as those along a readout that no factor transforms or mixes.
//
// The factors are those of compose.h, in the order in which they are applied.  Each says
// what it does to the axis: leaves it, moves it somewhere else, or joins its entries, and
// then there are no places.  Weights that vary along it are told with every run, `step`
// bytes on for the next place.  No kind of product has a name here.

#ifndef MRLANG_COMMON_CUT_H
#define MRLANG_COMMON_CUT_H

#include <algorithm>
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
    /// Weights that are packed, the places in front: bytes of an entry, or 0, and the
    /// lengths and the strides of a place where they lie, in entries.
    int64_t entry = 0;
    std::vector<int64_t> shape, far;
    int64_t bytes() const { ///< of a place
      int64_t n = entry;
      for (const int64_t k : shape)
        n *= k;
      return n;
    }
    /// Lines along the last axis, which are packed each by itself.
    int64_t rows() const { return bytes() / (entry * shape.back()); }
    /// Bytes from the weights of one place to those of the next, where a run reads them.
    int64_t next() const { return entry && step ? bytes() : step; }
    /// These lines, of so many places from `first` on.
    void pack(int64_t first, int64_t places, char *into, int64_t row, int64_t end) const {
      for (; row < end; ++row) {
        int64_t at = 0, left = row;
        for (size_t k = shape.size() - 1; k-- > 0; left /= shape[k])
          at += left % shape[k] * far[k];
        const char *const from = data + first * step + at * entry;
        char *const to = into + row * shape.back() * entry;
        if (entry == 8)
          turn<int64_t>(to, from, places);
        else if (entry == 4)
          turn<int32_t>(to, from, places);
        else
          turn<int16_t>(to, from, places);
      }
    }

  private:
    template <class T> void turn(char *to, const char *from, int64_t places) const {
      const int64_t n = shape.back(), all = bytes() / entry, apart = step / entry, jump = far.back();
      const T *const a = reinterpret_cast<const T *>(from);
      T *const b = reinterpret_cast<T *>(to);
      // Eight entries of every place at a time.  Where each of them is a line of memory of
      // its own, those some blocks ahead are asked for meanwhile.
      const bool ahead = jump * entry >= 64;
      for (int64_t lo = 0; lo < n; lo += 8) {
        const int64_t hi = std::min(lo + 8, n);
#ifndef _MSC_VER
        for (int64_t k = lo; ahead && k < hi; ++k)
          __builtin_prefetch(a + (k + 16) * jump);
#endif
        for (int64_t p = 0; p < places; ++p)
          for (int64_t k = lo; k < hi; ++k)
            b[p * all + k] = a[k * jump + p * apart];
      }
    }
  };
  std::vector<Factor> factors; ///< of `size` places, with the numbers of `moves` as addresses
  std::vector<Move> moves;
  const char *why = nullptr; ///< there are none
};

/// Where axis `at` of an image of shape `a` is where it is read as one of shape `b`, or -1:
/// the axis as long, with as many entries in front of it and behind.
inline int64_t viewed(const int64_t *a, int64_t n, const int64_t *b, int64_t m, int64_t at) {
  const auto product = [](const int64_t *k, const int64_t *end) {
    int64_t all = 1;
    while (k != end)
      all *= *k++;
    return all;
  };
  for (int64_t k = 0; k < m; ++k)
    if (b[k] == a[at] && product(b, b + k) == product(a, a + at) &&
        product(b + k, b + m) == product(a + at, a + n))
      return k;
  return -1;
}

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
  } else if (f.kind == Factor::VIEW)
    to = viewed(a, n, b, m, at);
  else
    to = at + m - n; // new axes come in front
  return to >= 0 && to < m && a[at] == b[to] ? to : -1;
}

/// `f` without axis `i` of its input and `o` of its output, which have one entry: so the rows
/// of a place are those of its last axis.
inline void squeeze(Factor &f, int64_t i, int64_t o) {
  const auto drop = [](int64_t *a, int64_t rank, int64_t at) {
    std::copy(a + at + 1, a + rank, a + at);
  };
  if (f.kind == Factor::WEIGHTS)
    drop(f.strides, f.out_rank, o);
  else if (f.kind == Factor::MATRIX) {
    if (o > f.axis)
      drop(f.strides, 10, 1 + o - f.axis);
    else
      --f.axis;
  } else if (f.kind == Factor::ROLL && o < f.axis)
    --f.axis;
  else if (f.kind == Factor::REAL && i == 0)
    f.axis = f.in[1]; // it is one of the real ones
  else if (f.kind == Factor::ORDER) {
    drop(f.axes, f.out_rank, o);
    for (int64_t k = 0; k < f.out_rank - 1; ++k)
      f.axes[k] -= f.axes[k] > i;
  } else if (f.kind == Factor::TRANSFORM)
    drop(f.axes, f.in_rank, i);
  drop(f.in, f.in_rank--, i);
  drop(f.out, f.out_rank--, o);
}

/// How often there are weights of `f` along each of their axes, and how far apart.
struct Along {
  int64_t n, *stride;
};
inline std::vector<Along> along(Factor &f) {
  std::vector<Along> all;
  int64_t axis = 0, k = 0; // the axes of the output that they follow, from this one on
  if (f.kind == Factor::MATRIX) {
    const int64_t rows = f.out[f.axis], columns = f.in[f.axis];
    if (f.flags & Factor::PACKED)
      all.push_back({rows * (rows + 1) / 2, f.strides});
    else
      all.push_back({rows, f.strides}), all.push_back({columns, f.strides + 1});
    axis = f.axis + 1, k = 2;
  }
  for (; axis < f.out_rank; ++axis, ++k)
    if (f.out[axis] > 1 && f.strides[k] != 0)
      all.push_back({f.out[axis], f.strides + k});
  return all;
}

/// Whether the planes that these weights have at a place are not in one piece.
inline bool scattered(const Cut::Move &m) {
  const size_t n = m.shape.size();
  return n > 0 && (m.far[n - 1] != 1 || (n > 1 && m.far[n - 2] != m.shape[n - 1]));
}

/// The product at `size` neighbours of the places along `axis` of its input.  Weights at
/// `gathered` are brought together for each place, one entry behind the other, and those at
/// `dropped` are in them by then: of one place alone.  So is what is `packed`, weights whose
/// places lie between those of others, for all runs on the places at hand; the place goes
/// without its axis then.
inline Cut cut(const std::vector<Factor> &given, int64_t axis, int64_t size = 1,
               const char *gathered = nullptr, const char *dropped = nullptr,
               bool packed = false) {
  Cut c;
  auto no = [&](const char *why) {
    c.factors.clear(), c.moves.clear();
    c.why = why;
    return c;
  };
  if ((gathered || packed) && size != 1)
    return no("only the weights of one place are gathered");
  const bool less = packed && std::all_of(given.begin(), given.end(), [](const Factor &f) {
    return f.in_rank > 2 && f.out_rank > 2;
  });
  bool away = false; // whether the places are those of the transform
  int64_t at = axis, was = 0, how = 0;
  const Factor *last = nullptr;
  for (const Factor &whole : given) {
    Factor f = whole;
    const bool forward = !f.adjoint;
    // One factor may read as other axes what the one before it left, without a view.
    if (last)
      at = viewed(last->adjoint ? last->in : last->out, last->adjoint ? last->in_rank : last->out_rank,
                  forward ? f.in : f.out, forward ? f.in_rank : f.out_rank, at);
    if (at < 0)
      return no("the places are taken apart or left out");
    last = &whole;
    if (at >= (forward ? f.in_rank : f.out_rank))
      return no("no such axis");
    const int64_t to = across(f, at, forward);
    if (to < 0)
      return no("the places are taken apart or left out");
    const int64_t i = forward ? at : to, o = forward ? to : at;
    bool only = false;         // a transform along this axis alone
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
      // There and back is nothing, if all between them is alike along the axis.
      if (f.axes[o]) {
        if (away && (f.adjoint == was || (f.flags ^ how) & Factor::CENTRED))
          return no("the places are transformed twice");
        away = !away, was = f.adjoint, how = f.flags, f.axes[o] = 0;
        only = std::all_of(f.axes, f.axes + f.out_rank, [](int64_t a) { return a == 0; });
      }
      break;
    case Factor::ROLL:
      if (o == f.axis)
        return no("the places are rolled");
      break;
    case Factor::REAL:
      if ((i == 0 && f.axis != f.in[0]) || away)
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
    if (only)
      continue;
    if (away && varies && *varies)
      return no("the places are transformed");
    if (dropped && f.kind == Factor::WEIGHTS && f.data == dropped)
      continue;
    const bool together = gathered && f.kind == Factor::WEIGHTS && f.data == gathered;
    Cut::Move move;
    if (varies && !together && packed && !told_as(f.data)) {
      for (const Along &a : along(f))
        move.shape.push_back(a.n), move.far.push_back(*a.stride);
      move.entry = scattered(move) ? bytes_of(unsigned(f.type)) : 0;
    }
    if (varies && (*varies || together || move.entry)) {
      if (told_as(f.data))
        return no("weights that are told already");
      if (!together)
        move.data = f.data, move.step = *varies * bytes_of(unsigned(f.type));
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
        const std::vector<Along> all = along(f); // not what all share
        for (size_t k = all.size(); k-- > 0; step *= all[k].n)
          *all[k].stride = step;
      }
      *varies = size == 1 ? 0 : *varies;
    }
    if (less)
      squeeze(f, i, o);
    c.factors.push_back(f);
  }
  if (at != axis || away)
    c.why = "the places end elsewhere";
  return c;
}

} // namespace compose
} // namespace mrlang

#endif
