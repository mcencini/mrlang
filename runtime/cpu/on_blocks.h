// The groups of patches.h that are blocks of an image (../blocks.h), one patch each, on the
// CPU.  They are shared among PyTorch's OpenMP threads (the libraries are linked without an
// OpenMP runtime, as the NUFFT module is).

#pragma once

#include "../blocks.h"
#include "patches.h"
#include "shuffles.h"

#include <algorithm>
#include <vector>

namespace {

/// The arrays of up to LANES blocks: where their numbers lie, read and given back.
struct Group {
  const Problem &p;
  const Sizes s; // a row for each entry along the shorter side
  int lanes = 0;
  bool all = true; // every number of the blocks is given back
  bool over = false; // a block reads numbers that others give

  explicit Group(const Problem &p, bool together)
      : p(p),
        s(int(p.by_joint ? p.joint : p.voxels), 1, int(p.by_joint ? p.voxels : p.joint), together),
        run(run_of(p)), rows(LANES * s.L), columns(LANES * s.V), middle(p.voxels),
        mine(LANES * p.voxels) {
    for (int g = 0; g < LANES; ++g)
      offsets(Corner{}, g);
    beside = run == 1 || columns[1] - columns[0] == 1;
    for (int v = 0; v < p.voxels; ++v)
      middle[v] = inside(p, Corner{}, v);
  }

  void take(int64_t from, int64_t to) {
    lanes = int(to - from), all = p.whole, over = false;
    for (int g = 0; g < lanes; ++g) {
      const Corner c = corner(p, from + g);
      if (c.around || around[g])
        offsets(c, g);
      const int last = p.image.count - 1;
      cut[g] = c.around && c.start[last] + p.side[last] > p.image.size[last];
      around[g] = c.around, base[g] = p.data + c.at, gives[g] = middle.data();
      if (c.around && p.extended) {
        char *const own = &mine[g * p.voxels];
        for (int v = 0; v < p.voxels; ++v)
          own[v] = inside(p, c, v);
        gives[g] = own, over = true, all = false;
      }
    }
  }

  /// Of `count` groups from g on, whose arrays lie side by side.
  void load(int g, int count, float *to) const {
    if (strips(count))
      return load_strips(p.data, to);
    // The next block mostly lies beside this one.  Its rows are too short, and too far from
    // each other, for the processor to see them coming.
    const int64_t next = (g + 1 < lanes ? base[g + 1] - base[g] : 0) * count;
    each_run(g, count, [&](int w, int i, int v, const cx *from, auto by, auto n) {
      __builtin_prefetch(from + next);
      float *const re = to + (w - g) + at(i, v), *const im = re + s.half();
      const auto each = [&](auto by, auto apart) {
        for (int j = 0; j < n; ++j)
          re[j * apart] = from[j * by].x, im[j * apart] = from[j * by].y;
      };
      s.apart > 1 ? each(by, LANED()) : each(by, ONE());
    });
  }

  /// The derivative's argument.  A gradient at a voxel is one at the block that gives it.
  void load_along(int g, int count, float *to) const {
    if (strips(count) && !over)
      return load_strips(p.along, to);
    each_run(g, count, [&](int w, int i, int v, const cx *x, auto by, auto n) {
      float *const re = to + (w - g) + at(i, v), *const im = re + s.half();
      const cx *const from = p.along + (x - p.data);
      for (int j = 0; j < n; ++j) {
        const bool some = !over || takes(w, i, v + j);
        re[j * s.apart] = some ? from[j * by].x : 0.f;
        im[j * s.apart] = some ? from[j * by].y : 0.f;
      }
    });
  }

  /// Back into the image.  `others`: only what the derivative adds to numbers that other
  /// blocks give, which all have their result by now.
  void give(int g, int count, const float *from, bool others) const {
    if (strips(count) && all)
      return give_strips(from);
    each_run(g, count, [&](int w, int i, int v, cx *x, auto by, auto n) {
      const float *const re = from + (w - g) + at(i, v), *const im = re + s.half();
      const auto value = [&](int j, auto apart) { return cx{re[j * apart], im[j * apart]}; };
      cx *const to = p.sum ? p.sum + (x - p.data) : p.along ? p.along + (x - p.data) : x;
      const char *const some = gives[w] + (p.by_joint ? v : i);
      const auto run = [&](auto by, auto apart, int lo, auto hi) {
        if (p.sum)
          for (int j = lo; j < hi; ++j)
            to[j * by] = to[j * by] + p.part * value(j, apart);
        else
          for (int j = lo; j < hi; ++j)
            to[j * by] = value(j, apart);
      };
      const auto each = [&](int lo, auto hi) {
        s.apart > 1 ? run(by, LANED(), lo, hi) : run(by, ONE(), lo, hi);
      };
      if (all)
        return each(0, n);
      if (others) {
        for (int j = 0; j < n; ++j)
          if (!some[p.by_joint ? j : 0])
            to[j * by] = to[j * by] + value(j, s.apart);
        return;
      }
      if (!p.by_joint)
        return *some ? each(0, n) : void();
      // Those that a window gives are in the middle; what runs over an edge comes one by one.
      int lo = 0, hi = n;
      while (lo < hi && !some[lo])
        ++lo;
      while (lo < hi && !some[hi - 1])
        --hi;
      each(lo, hi);
    });
  }

private:
  using ONE = std::integral_constant<int, 1>;
  using LANED = std::integral_constant<int, LANES>;
  const int run; // numbers along V that lie as far from each other
  bool beside = true; // the numbers of a run are neighbours
  std::vector<int64_t> rows, columns;
  std::vector<char> middle, mine; // whether a voxel's result is taken; of those over an edge
  cx *base[LANES];
  const char *gives[LANES];
  bool around[LANES] = {}, cut[LANES] = {}; // over an edge; and that of the last axis: its runs

  static int run_of(const Problem &p) {
    const Axes &a = p.by_joint ? p.image : p.joints;
    return !a.count ? 1 : p.by_joint ? p.side[a.count - 1] : int(a.size[a.count - 1]);
  }

  /// Row i, number v, of a group's array.
  int64_t at(int i, int v) const { return int64_t(i) * s.wide + int64_t(v) * s.apart; }
  bool takes(int g, int i, int v) const { return gives[g][p.by_joint ? v : i] != 0; }

  void offsets(const Corner &c, int g) {
    int64_t *const voxels = p.by_joint ? &columns[g * s.V] : &rows[g * s.L];
    int64_t *const joints = p.by_joint ? &rows[g * s.L] : &columns[g * s.V];
    for (int i = 0; i < p.joint; ++i)
      joints[i] = place(p.joints, i);
    // Axis by axis, in place from the last one on: `voxel` asks for every axis every time.
    int many = 1;
    voxels[0] = 0;
    for (int d = 0; d < p.image.count; ++d) {
      const int side = p.side[d];
      for (int v = many - 1; v >= 0; --v)
        for (int i = side - 1; i >= 0; --i) {
          bool beyond;
          const int64_t at = c.around ? along_axis(p, d, c.start[d], i, beyond) - c.start[d] : i;
          voxels[v * side + i] = voxels[v] + at * p.image.stride[d];
        }
      many *= side;
    }
  }

  /// Numbers of a block that come and go together: a quarter of a register's.
  static constexpr int STRIP = LANES / 4, HALF = LANES / 2;
  /// Whether the runs of LANES blocks are made of strips.
  bool strips(int count) const {
    return s.apart > 1 && count == LANES && beside && run % STRIP == 0;
  }
  /// f(place in the array, first voxel, where the lanes' rows begin, whether all blocks have
  /// their voxels at the places of the first one) for every strip.
  template <class F> void each_strip(const F &f) const {
    const auto each = [&](auto alike) {
      for (int i = 0; i < s.L; ++i) {
        int64_t row[LANES];
        for (int w = 0; w < LANES; ++w)
          row[w] = base[w] - p.data + rows[w * s.L + i];
        for (int v = 0; v < s.V; v += STRIP)
          f(int64_t(i) * s.wide + int64_t(v) * LANES, v, row, alike);
      }
    };
    std::any_of(around, around + LANES, [](bool a) { return a; }) ? each(std::false_type())
                                                                  : each(std::true_type());
  }
  /// The strips of LANES blocks, two to a register, become registers of the array: one store
  /// where numbers by themselves take LANES.
  [[gnu::noinline]] void load_strips(const cx *image, float *to) const {
    const int64_t next = (base[1] - base[0]) * LANES;
    each_strip([&](int64_t at, int v, const int64_t *row, auto alike) {
      Wide a[HALF];
      cx own[LANES][STRIP];
      const auto strip = [&](int w) {
        const int64_t *const column = &columns[(alike ? 0 : w * s.V) + v];
        const cx *const from = image + row[w];
        if (alike || !cut[w])
          return from + *column;
        for (int q = 0; q < STRIP; ++q)
          own[w][q] = from[column[q]];
        return static_cast<const cx *>(own[w]);
      };
      if (v % run == 0)
        for (int w = 0; w < LANES; ++w)
          __builtin_prefetch(image + row[w] + columns[v] + next);
      for (int w = 0; w < HALF; ++w)
        a[w] = joined(strip(w), strip(w + HALF));
      turned(a);
      for (int q = 0; q < STRIP; ++q)
        put(to + at + q * LANES, a[2 * q]), put(to + at + s.half() + q * LANES, a[2 * q + 1]);
    });
  }
  [[gnu::noinline]] void give_strips(const float *from) const {
    cx *const image = p.sum ? p.sum : p.along ? p.along : p.data;
    each_strip([&](int64_t at, int v, const int64_t *row, auto alike) {
      Wide a[HALF];
      for (int q = 0; q < STRIP; ++q)
        a[2 * q] = get(from + at + q * LANES), a[2 * q + 1] = get(from + at + s.half() + q * LANES);
      turned(a);
      for (int w = 0; w < LANES; ++w) {
        cx *const to = image + row[w];
        const int64_t *const column = &columns[(alike ? 0 : w * s.V) + v];
        if ((alike || !cut[w]) && !p.sum) {
          part(a[w % HALF], w / HALF, to + *column);
          continue;
        }
        cx made[STRIP];
        part(a[w % HALF], w / HALF, made);
        for (int q = 0; q < STRIP; ++q)
          to[column[q]] = p.sum ? to[column[q]] + p.part * made[q] : made[q];
      }
    });
  }

  /// f(group, row, number, where the first one is, how far they are apart, how many)
  template <class F> void each_run(int g, int count, const F &f) const {
    // Short ones have loops of their own: finding out how long one is takes longer.
    const int n = p.by_joint ? run : 0;
    n == 4   ? each_run<4>(g, count, f)
    : n == 5 ? each_run<5>(g, count, f)
    : n == 6 ? each_run<6>(g, count, f)
    : n == 8 ? each_run<8>(g, count, f)
             : each_run<0>(g, count, f);
  }
  template <int N, class F> void each_run(int g, int count, const F &f) const {
    const int n = N ? N : run;
    bool edge = false;
    for (int w = g; w < g + count; ++w)
      edge |= around[w];
    if (!edge) { // all blocks have the same offsets
      const int64_t *const at = &columns[g * s.V], by = n > 1 ? at[1] - at[0] : 1;
      const auto rows_of = [&](auto by) {
        for (int i = 0; i < s.L; ++i) {
          const int64_t row = rows[g * s.L + i];
          for (int v = 0; v < s.V; v += n)
            for (int w = g; w < g + count; ++w)
              if constexpr (N > 0)
                f(w, i, v, base[w] + row + at[v], by, std::integral_constant<int, N>());
              else
                f(w, i, v, base[w] + row + at[v], by, n);
        }
      };
      return by == 1 ? rows_of(ONE()) : rows_of(by);
    }
    for (int i = 0; i < s.L; ++i)
      for (int v = 0; v < s.V; v += n)
        for (int w = g; w < g + count; ++w) {
          const int64_t *const at = &columns[w * s.V + v];
          cx *const row = base[w] + rows[w * s.L + i];
          if (cut[w] && p.by_joint)
            for (int j = 0; j < n; ++j)
              f(w, i, v + j, row + at[j], ONE(), 1);
          else
            f(w, i, v, row + at[0], n > 1 ? at[1] - at[0] : 1, n);
        }
  }
};

/// The steps that `list(steps)` makes, on every block.  Returns the derivative for their
/// thresholds, times `along`.  A row of the array is an entry along the joint axes, or where
/// not p.by_joint a voxel.  `together`: blocks lie side by side in one array.
template <class List>
double on_blocks(const Problem &p, int threads, bool together, const List &list) {
  double slope = 0.;
#pragma omp parallel num_threads(threads) reduction(+ : slope)
  {
    Group group(p, together);
    Steps steps(group.s);
    list(steps);
    const int at_once = steps.lanes();
    const auto load = [&](int g, int count, float *to) { group.load(g, count, to); };
    const auto give = [&](int g, int count, const float *from) {
      group.give(g, count, from, false);
    };
#pragma omp for schedule(static)
    for (int64_t b = 0; b < p.blocks; b += at_once) {
      group.take(b, std::min<int64_t>(b + at_once, p.blocks));
      if (!p.along) {
        steps.run(group.lanes, load, give);
        continue;
      }
      steps.derivative(
          group.lanes, true, load,
          [&](int g, int count, float *to) { group.load_along(g, count, to); }, give);
      for (int g = 0; g < group.lanes && group.over; ++g)
        group.give(g, 1, steps.made(g), true);
    }
    for (int a = 0; a < int(steps.all.size()); ++a)
      slope += steps.slope(a);
  }
  return slope;
}

} // namespace
