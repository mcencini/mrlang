// Operations of a solver that are put off and then run together, a few places
// of the image at a time.
//
// A pass over a volume reads it from memory and writes it back, and the next
// pass reads it again.  What a solver does between two applications of its
// operator (a step along the gradient, a shift, the steps of a wavelet
// transform one axis after the other, a threshold, the way back, the momentum)
// is a list of such passes.  Most of them do not mix the places along at least
// one axis.  Consecutive ones that share such an axis run as one trip: every
// thread takes a few places along it through all of them, inside its cache.
//
// Nothing here knows a solver or a prior.  An operation says which grid it
// walks and along which axes its parts are independent (`apart`), and whether
// it moves the places along one (a shift).  Two rules decide:
//
//   - neighbours in the list with an axis apart in common are one trip, up to
//     where one would find an array with its places turned by another number;
//   - an operation without neighbours of its own, such as a threshold, goes
//     ahead of operations that stay inside a corner of the grid, for all
//     entries outside that corner.  So it joins the trip over the finest
//     level of a transform.

#ifndef MRLANG_CPU_SWEEP_H
#define MRLANG_CPU_SWEEP_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace mrlang_sweep {

constexpr int MAX_RANK = 8;
constexpr int SUMS = 3;

using Sizes = std::array<int64_t, MAX_RANK>;

/// Entries [0, size) of a grid, or those of [0, whole) that are not.
struct Corner {
  Sizes size{};
  bool outside = false;
};

struct Piece {
  int rank = 0;          // zero: a plain walk over `n` entries, in any grid of as many
  int64_t n = 0;
  Sizes shape{};         // the places along each axis
  unsigned apart = 0;    // the axes along which its parts are independent
  Sizes turn{};          // place i is place i + turn for those that follow
  const void *from = nullptr, *into = nullptr; // with a turn: between these arrays
  bool pointwise = false;
  unsigned tied = 0;     // pointwise: but for these axes, taken whole
  Corner corner;         // pointwise: what it is restricted to
  int64_t bytes = 0;     // what it reads and writes
  // Places [lo, hi) along `axis` of `grid`, on the calling thread.
  std::function<void(const Piece &, int axis, int64_t lo, int64_t hi, double *sums)> part;
  std::function<void(const Piece &)> alone; // all of it, on every thread
  std::function<void(const double *)> sums; // takes the sums of all parts
};

class Sweep {
  std::vector<Piece> list;

  static int64_t volume(const Piece &p) {
    int64_t v = 1;
    for (int k = 0; k < p.rank; ++k)
      v *= p.shape[k];
    return v;
  }

  /// Whether place k along `axis` is the same memory for both: two grids may
  /// split as many entries in other ways.
  static bool lies_alike(const Piece &p, const Piece &q, int axis) {
    if (volume(p) != volume(q))
      return true; // a corner of an array, walked with the strides of the whole
    int64_t a = 1, b = 1;
    for (int k = 0; k < axis; ++k)
      a *= p.shape[k], b *= q.shape[k];
    return a == b;
  }

  /// A plain walk gets the grid of the nearest operation of as many entries.
  void name_grids() {
    for (std::size_t i = 0; i < list.size(); ++i) {
      if (list[i].rank)
        continue;
      auto from = [&](const Piece &q) {
        if (list[i].rank || !q.rank || q.corner.outside || volume(q) != list[i].n)
          return;
        list[i].rank = q.rank;
        list[i].shape = q.shape;
        list[i].apart = (1u << q.rank) - 1;
      };
      for (std::size_t d = 1; d < list.size() && !list[i].rank; ++d) {
        if (i + d < list.size())
          from(list[i + d]);
        if (d <= i)
          from(list[i - d]);
      }
      if (!list[i].rank) {
        list[i].rank = 1;
        list[i].shape[0] = list[i].n;
        list[i].apart = 1;
      }
    }
  }

  /// A pointwise operation goes ahead of those before it that stay inside a
  /// small corner, for what lies outside.
  void move_ahead() {
    for (std::size_t i = 1; i < list.size(); ++i) {
      Piece &p = list[i];
      if (!p.pointwise || p.corner.outside)
        continue;
      std::size_t first = i;
      Sizes most{};
      while (first > 0) {
        const Piece &q = list[first - 1];
        if (q.rank != p.rank || q.pointwise)
          break;
        Sizes grown = most;
        int64_t v = 1;
        for (int k = 0; k < q.rank; ++k) {
          grown[k] = std::max(grown[k], std::max(q.shape[k], q.corner.size[k]));
          v *= grown[k];
        }
        bool whole = 2 * v <= volume(p);
        for (int k = 0; k < q.rank; ++k)
          whole = whole && (!(p.tied >> k & 1) || grown[k] == p.shape[k]);
        if (!whole)
          break;
        most = grown;
        --first;
      }
      if (first == i)
        continue;
      Piece ahead = p;
      ahead.corner = {most, true};
      p.corner = {most, false};
      list.insert(list.begin() + first, std::move(ahead));
      ++i;
    }
  }

  /// Which place of an array a trip has in hand when it starts at place 0: a
  /// second turn may lead back to an array the trip knows, and by another
  /// number of places two threads would meet in it.
  struct Turned {
    std::vector<std::pair<const void *, int64_t>> known;
    int64_t moved = 0;

    bool same(const void *array, int64_t at) {
      for (const auto &[was, by] : known)
        if (was == array)
          return by == at;
      known.emplace_back(array, at);
      return true;
    }
    bool agrees(const Piece &p, int axis) {
      if (!p.from)
        return true;
      const int64_t n = p.shape[axis], to = ((moved + p.turn[axis]) % n + n) % n;
      if (!same(p.from, moved) || !same(p.into, to))
        return false;
      moved = to;
      return true;
    }
  };

public:
  bool empty() const { return list.empty(); }
  void add(Piece p) { list.push_back(std::move(p)); }

  void run(int threads) {
    if (list.empty())
      return;
    name_grids();
    move_ahead();
    for (std::size_t i = 0; i < list.size();) {
      // The axis that the most operations from here on have apart.
      std::size_t end = i;
      int axis = -1;
      // Not the last one, neighbours in memory: a part would be a splinter of
      // every row.
      for (int a = 0; a < std::max(1, list[i].rank - 1); ++a) {
        std::size_t j = i;
        Turned turned;
        while (j < list.size() && a < list[j].rank && (list[j].apart >> a & 1) &&
               list[j].shape[a] == list[i].shape[a] && lies_alike(list[i], list[j], a) &&
               turned.agrees(list[j], a))
          ++j;
        if (j > end)
          end = j, axis = a;
      }
      end = std::max(end, i + 1);
      if (end == i + 1 && list[i].alone)
        list[i].alone(list[i]);
      else
        trip(i, end, axis, threads);
      i = end;
    }
    list.clear();
  }

private:
  void trip(std::size_t from, std::size_t end, int axis, int threads) {
    const int64_t places = list[from].shape[axis];
    int64_t bytes = 0;
    for (std::size_t i = from; i < end; ++i)
      bytes += list[i].bytes;
    // Enough to be worth a turn of the loop, and little enough for a cache.
    constexpr int64_t FEW = 1 << 18;
    const int64_t grain = std::max<int64_t>(1, FEW / std::max<int64_t>(1, bytes / places));
    const int64_t tiles = (places + grain - 1) / grain;
    const std::size_t count = end - from;
    std::vector<double> sums(tiles * count * SUMS, 0.0);
#pragma omp parallel for num_threads(threads) schedule(static) if (tiles > 1)
    for (int64_t t = 0; t < tiles; ++t) {
      const int64_t lo = t * grain, hi = std::min(places, lo + grain);
      int64_t moved = 0; // where the operations so far have taken place 0
      for (std::size_t i = from; i < end; ++i) {
        const Piece &p = list[i];
        double *s = &sums[(t * count + (i - from)) * SUMS];
        const int64_t a = (lo + moved) % places, b = a + (hi - lo);
        p.part(p, axis, a, std::min(b, places), s);
        if (b > places)
          p.part(p, axis, 0, b - places, s);
        moved = ((moved + p.turn[axis]) % places + places) % places;
      }
    }
    for (std::size_t i = from; i < end; ++i)
      if (list[i].sums) {
        double all[SUMS] = {};
        for (int64_t t = 0; t < tiles; ++t)
          for (int k = 0; k < SUMS; ++k)
            all[k] += sums[(t * count + (i - from)) * SUMS + k];
        list[i].sums(all);
      }
  }
};

/// f(first entry, entries) for the runs of a grid of `shape`, contiguous, that
/// places [lo, hi) along `axis` make up.
template <class F>
void runs_of(const Sizes &shape, int rank, int axis, int64_t lo, int64_t hi, F f) {
  int64_t outer = 1, inner = 1;
  for (int k = 0; k < axis; ++k)
    outer *= shape[k];
  for (int k = axis + 1; k < rank; ++k)
    inner *= shape[k];
  for (int64_t o = 0; o < outer; ++o)
    f((o * shape[axis] + lo) * inner, (hi - lo) * inner);
}

} // namespace mrlang_sweep

#endif
