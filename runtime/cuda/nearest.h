// NEAREST of ../cones.h on a card.
//
// `search` walks the cones: a turn scores the GROUP signals of one node, which are the
// middles of cones or rows, so threads that are at different places of the tree still
// do the same.  `every` scores all rows, and is BlochSim's kernel (src/blochsim/_match.cu):
// some voxels a thread, and rows from shared memory, where a block's threads all read the
// same one.

#ifndef MRLANG_CUDA_NEAREST_H
#define MRLANG_CUDA_NEAREST_H

#include "../cones.h"
#include "../cuda/staged.h"

#include <utility>

namespace mrlang_formula {

/// A voxel brought near one: K numbers in registers, or with K 0 read again each time from
/// `at(k)`.
template <int K, bool PAIRED, class At> struct Voxel {
  static constexpr int HELD = K ? K : 1;
  using T = decltype(std::declval<At>()(0));
  T re[HELD], im[PAIRED ? HELD : 1];
  const At at;
  const int numbers;
  T by, norm2;
  bool live; // neither zero nor without a number

  /// Written out where K is known when this is compiled: an entry asked for by a number
  /// that is not keeps the arrays on the thread's stack, in the card's memory.
  __device__ __forceinline__ int count() const { return K ? K : numbers; }
  __device__ __forceinline__ T x(int k) const { return K ? re[k] : by * at(k); }
  __device__ __forceinline__ T y(int k) const { return K ? im[k] : by * at(numbers + k); }

  __device__ __forceinline__ Voxel(const At &at, int numbers) : at(at), numbers(numbers) {
    T size = 0;
#pragma unroll
    for (int k = 0; k < (PAIRED ? 2 : 1) * count(); ++k) {
      const T v = std::fabs(at(k));
      size = v > size ? v : size;
    }
    by = near_one(size);
    norm2 = 0;
#pragma unroll
    for (int k = 0; k < count(); ++k) {
      const T a = by * at(k), b = PAIRED ? by * at(count() + k) : T(0);
      norm2 += a * a + b * b;
      if (K) {
        re[k] = a;
        if (PAIRED)
          im[k] = b;
      }
    }
    live = something(norm2);
  }

  /// |<d, s>|^2
  template <int PARTS> __device__ __forceinline__ T score(const T *d) const {
    T a = 0, b = 0;
#pragma unroll
    for (int k = 0; k < count(); ++k) {
      const T u = d[k];
      a += u * x(k);
      if (PAIRED)
        b += u * y(k);
      if (PARTS == 2) {
        const T v = d[count() + k];
        a += v * y(k);
        b -= v * x(k);
      }
    }
    return PAIRED ? a * a + b * b : a * a;
  }
};

template <int PARTS, class V> struct Search {
  using T = typename V::T;
  const Cones<T> &c;
  const V &s;
  const int n;
  const T error;
  T best = -1;
  int32_t place = 0;

  __device__ __forceinline__ Search(const Cones<T> &c, const V &s)
      : c(c), s(s), n(s.count() * PARTS), error(slack<T>(n)) {}

  /// The signal of `count` from `d` on that is nearest.
  __device__ __forceinline__ int64_t nearest(const T *d, int64_t count) const {
    T most = -1;
    int64_t at = 0;
    for (int64_t a = 0; a < count; ++a, d += n) {
      const T v = s.template score<PARTS>(d);
      if (v > most)
        most = v, at = a;
    }
    return at;
  }

  /// Node `node`: rows, whose best is kept, or the middles of cones, of which those
  /// whose rows may win are bits of what is returned.
  __device__ __forceinline__ uint64_t look(bool rows, const T *d, const T *cosine,
                                           const T *sine, int64_t node, int count) {
    const Needed<T> needed(best > T(0) ? std::sqrt(best) : T(0), s.norm2, error);
    uint64_t in = 0;
    d += node * GROUP * n;
    const int64_t from = node * GROUP;
    for (int a = 0; a < count; ++a, d += n) {
      const T v = s.template score<PARTS>(d);
      if (rows) {
        if (v > best || (v == best && c.order[from + a] < c.order[place]))
          best = v, place = int32_t(from + a);
      } else {
        const T least = needed(cosine[from + a], sine[from + a]);
        in |= uint64_t(least <= T(0) || v >= least * least) << a;
      }
    }
    return in;
  }

  __device__ __forceinline__ void operator()() {
    const auto held = [&](int64_t all, int64_t node) {
      const int64_t rest = all - node * GROUP;
      return int(rest < GROUP ? rest : GROUP);
    };
    // The group whose middle is nearest, of the panel whose middle is.
    const int64_t panel = nearest(c.tops, c.panels);
    const int64_t begun =
        panel * GROUP + nearest(c.centres + panel * GROUP * n, held(c.groups, panel));
    look(true, c.rows, nullptr, nullptr, begun, GROUP);

    for (int64_t w = 0; w < c.wide; ++w) {
      uint64_t some =
          look(false, c.tops, c.spans, c.spans + c.wide * GROUP, w, held(c.panels, w));
      uint64_t groups = 0;
      int64_t from = 0;
      while (some | groups) {
        // One turn of the loop is one node, whichever kind it is of.
        const bool rows = groups != 0;
        const uint64_t todo = rows ? groups : some;
        const int bit = __ffsll(todo) - 1;
        groups = rows ? todo & (todo - 1) : groups;
        some = rows ? some : todo & (todo - 1);
        const int64_t node = rows ? from + bit : w * GROUP + bit;
        if (rows && node == begun)
          continue;
        const uint64_t in = look(rows, rows ? c.rows : c.centres, c.reach,
                                 c.reach + c.panels * GROUP, node,
                                 rows ? GROUP : held(c.groups, node));
        if (!rows)
          groups = in, from = node * GROUP;
      }
    }
  }
};

/// Whether scoring all rows is faster than the search, which looks at few of them but
/// waits for the card's memory.  A40, 256^3: level at 37,000 real rows of 5 numbers, by
/// 1.7 times faster at 10 numbers and 1.2 at complex ones, whose searches grow as the
/// number of rows to the power 0.43.
template <class T>
inline __host__ __device__ bool all_of_them(const Table &t, const Cones<T> &c) {
  if (t.turns_row)
    return t.turns_row > 0;
  return c.groups * GROUP <= int64_t(c.parts == 2 ? 10000 : 9000) * c.K;
}

/// The rows for the voxels of a thread, of a block of T: `x(k, v)` is a number of voxel v, and
/// `to(v)` gets the row's.  `stage`: shared memory for `room` numbers, or none of it.
template <int K, int PARTS, bool PAIRED, int V, int T, class R, class X, class To>
__device__ __forceinline__ void every(const Cones<R> &c, R *stage, int room, X x, To to) {
  const auto read = [&](int v) { return [&x, v](int k) { return x(k, v); }; };
  using One = Voxel<K, PAIRED, decltype(read(0))>;
  R best[V];
  int32_t place[V];
#pragma unroll
  for (int v = 0; v < V; ++v)
    best[v] = -1, place[v] = 0;
  const int n = (K ? K : c.K) * PARTS, tile = room / n / 4 * 4; // whole float4 on both sides
  constexpr int EACH = sizeof(R) / sizeof(float);
  const int64_t count = c.groups * GROUP;
  const auto scored = [&](const One (&s)[V]) {
    for (int64_t start = 0; start < count; start += tile ? tile : GROUP) {
      const int most = tile ? tile : GROUP;
      const int here = int(count - start < most ? count - start : most);
      const R *d = c.rows + start * n;
      if (tile) {
        __syncthreads();
        staged<T>(reinterpret_cast<float *>(stage), EACH * here * n, [d](int i, int &place) {
          return reinterpret_cast<const float *>(d) + (place = 4 * i);
        });
        __syncthreads();
        d = stage;
      }
      for (int a = 0; a < here; ++a, d += n) {
        R value[V];
        bool found = false; // of hardly any row: one branch for all voxels passes it over
#pragma unroll
        for (int v = 0; v < V; ++v)
          value[v] = s[v].template score<PARTS>(d), found |= value[v] >= best[v];
        if (!found)
          continue;
        const int32_t at = int32_t(start + a);
#pragma unroll
        for (int v = 0; v < V; ++v)
          if (value[v] > best[v] || (value[v] == best[v] && c.order[at] < c.order[place[v]]))
            best[v] = value[v], place[v] = at;
      }
    }
#pragma unroll
    for (int v = 0; v < V; ++v)
      to(v) = s[v].live ? float(c.order[place[v]]) : 0.f;
  };
  if constexpr (V == 1)
    scored({One(read(0), c.K)});
  else if constexpr (V == 2)
    scored({One(read(0), c.K), One(read(1), c.K)});
  else
    scored({One(read(0), c.K), One(read(1), c.K), One(read(2), c.K), One(read(3), c.K)});
}

template <int K, int PARTS, bool PAIRED, int V, class R, class X, class To>
__device__ __forceinline__ void search(const Cones<R> &c, X x, To to) {
#pragma unroll
  for (int v = 0; v < V; ++v) {
    const auto read = [&x, v](int k) { return x(k, v); };
    const Voxel<K, PAIRED, decltype(read)> s(read, c.K);
    float row = 0.f;
    if (s.live) {
      Search<PARTS, Voxel<K, PAIRED, decltype(read)>> one(c, s);
      one();
      row = float(c.order[one.place]);
    }
    to(v) = row;
  }
}

} // namespace mrlang_formula

#endif
