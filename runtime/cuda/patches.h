// What is done to groups of patches of an image (docs/design/steps-on-patches.md), on cards:
// ../cpu/patches.h.  A thread block takes a group.  Its array, L entries of K patches of V
// voxels, is read some voxels at a time, once for each step and once for the result, so that
// shared memory holds the small matrices and those voxels only.
//
// Where the groups lie, and how they go back, is said by a type `Where`:
//
//   column(k, v)    voxel v of patch k, which has
//     x(i), d(i)       joint entry i, and that of what a derivative is along
//     put(i, y, others)  takes the result, or with `others` what goes to entries that are
//                      given elsewhere
//     given()          whether put takes anything without `others`
//   others       when that is done: NEVER, or once each voxel held has its own result, or once
//                all have

#pragma once

#include "../low_rank_everywhere.h"
#include "matrices.h"

#include <type_traits>

namespace {

/// A loop up to a number known here is written out: an array that a loop's count asks
/// for lies on the thread's stack, in the card's memory.
#define EVERY(i, from, to) _Pragma("unroll") for (int i = from; i < to; ++i)

/// The step, its derivative, or the adjoint of that.
enum Kind { STEP, ALONG, BACK };
enum Others { NEVER, WITH_EACH, AFTER_ALL };

/// Few rows: every thread sums the products of its own columns.
constexpr int FEW = 8;

/// a[i] of an array of a kernel's own copy: asked for by a number that is not known here, all
/// of the array would lie on the thread's stack, in the card's memory.
template <class T, int N> MRLANG_HD constexpr T one_of(const T (&a)[N], int i) {
  T value = a[0];
  EVERY(q, 1, N)
    value = i == q ? a[q] : value;
  return value;
}

/// The steps, each of which lowers the singular values for one way to unfold the array.
struct List {
  static constexpr int MOST = 2;
  int K, L, V, count = 0;
  bool along_L[MOST] = {};
  float t[MOST] = {};
  MRLANG_HD constexpr List(int K, int L, int V) : K(K), L(L), V(V) {}
  MRLANG_HD constexpr void lower(bool over_L, float by) {
    along_L[count] = over_L, t[count++] = by;
  }
  MRLANG_HD constexpr int rows(int a) const { return one_of(along_L, a) ? L : K; }
  MRLANG_HD constexpr int even(int a) const { return (rows(a) + 1) & ~1; }
};

/// What a thread block holds in shared memory: what is the caller's own, partial sums, the
/// matrices of steps that are done, those of the one under way, and voxels of the array.
/// A single step has the voxels where its eigenvectors are at other times.
struct Shared {
  int wide = 0; // voxels of a patch at a time; 0: not even one fits
  int S[List::MOST] = {}, B[List::MOST] = {}; // -1: in the matrices under way
  size_t parts = 0, line = 0, G = 0, vectors = 0, held = 0, bytes = 0;

  MRLANG_HD constexpr Shared(const List &a, int kind, int own_bytes, int threads, size_t enough,
                             size_t most) {
    const bool along = kind != STEP;
    size_t at = (size_t(own_bytes) + 7) & ~size_t(7);
    const auto take = [&](size_t size) {
      const size_t here = at;
      at += size;
      return here;
    };
    int n = 2;
    bool share = false; // the columns of an entry
    for (int i = 0; i < a.count; ++i) {
      const bool later = i + 1 < a.count, earlier = i > 0;
      const size_t size = size_t(a.even(i)) * a.even(i) * sizeof(cx);
      S[i] = later || (kind == BACK && earlier) ? int(take(size)) : -1;
      B[i] = (kind == ALONG && later) || (kind == BACK && earlier) ? int(take(size)) : -1;
      n = a.even(i) > n ? a.even(i) : n;
      share |= threads >= a.rows(i) * (a.rows(i) + 1);
    }
    parts = take(share ? (along ? 2 : 1) * threads * sizeof(cx) : 0);
    line = take((6 * n + 4) * sizeof(float));
    G = take((along ? 2 : 1) * size_t(n) * n * sizeof(cx));
    vectors = held = take(size_t(n) * n * sizeof(cx));
    bytes = at;
    if (at > most)
      return;
    const size_t voxel = (along ? 2 : 1) * size_t(a.count > 1 ? 2 : 1) * a.K * a.L * sizeof(cx);
    // In the place of the eigenvectors, unless that leaves threads without a number to read and
    // there is room elsewhere.
    const bool all = (at - held) / sizeof(cx) >= size_t(along ? 2 : 1) * threads;
    if (a.count == 1 && (all || at + voxel > enough))
      wide = evenly(a.V, (at - held) / voxel);
    if (wide)
      return;
    held = at;
    if (at + voxel > most)
      return;
    wide = evenly(a.V, at + voxel > enough ? 1 : (enough - at) / voxel);
    bytes = at + wide * voxel;
  }

  /// As many of V voxels at a time as fit, but no more than the same number of pieces needs:
  /// what a last piece has too much is worked on as well.
  MRLANG_HD static constexpr int evenly(int V, size_t fit) {
    if (!fit || fit >= size_t(V))
      return fit ? V : 0;
    const int pieces = (V + int(fit) - 1) / int(fit);
    return (V + pieces - 1) / pieces;
  }

  __device__ __forceinline__ static char *base() { return reinterpret_cast<char *>(scratch); }
  /// For matrices with rows of n: the third is behind the first.
  __device__ __forceinline__ Work<float> work(int n) const { return work(n, G, vectors, line); }
  __device__ __forceinline__ static Work<float> work(int n, size_t G, size_t vectors, size_t line) {
    Work<float> w;
    w.G = reinterpret_cast<cx *>(base() + G);
    w.V = reinterpret_cast<cx *>(base() + vectors);
    w.line = reinterpret_cast<float *>(base() + line);
    w.sums = w.line + 5 * n;
    w.bound = w.sums + n;
    w.more = reinterpret_cast<int *>(w.bound + 2);
    return w;
  }
  __device__ __forceinline__ cx *second(int n) const {
    return reinterpret_cast<cx *>(base() + G) + n * n;
  }
};

} // namespace

/// Some voxels of the array as a matrix, a row for each patch or for each joint entry.
struct View {
  int K, L, wide;
  bool along_L;
  __device__ __forceinline__ int rows() const { return along_L ? L : K; }
  __device__ __forceinline__ int columns() const { return (along_L ? K : L) * wide; }
  /// The numbers of a row lie one after the other, `run` at a time, and those of the next
  /// row `step` further.  Loops over them take no division: the compiler then reads two at once.
  __device__ __forceinline__ int run() const { return along_L ? wide : L * wide; }
  __device__ __forceinline__ int step() const { return along_L ? wide : L * wide; }
  __device__ __forceinline__ int from(int column) const {
    return along_L ? column / wide * (L - 1) * wide + column : column;
  }
  __device__ __forceinline__ int at(int row, int column) const {
    return row * step() + from(column);
  }
};

/// The pair (i, j), j <= i, that has the number e.
__device__ __forceinline__ void pair(int e, int &i, int &j) {
  i = (int(sqrtf(8.f * e + 1.f)) - 1) / 2, j = e - i * (i + 1) / 2;
}

template <int KIND, class Where> struct Steps {
  const List &a;
  const Shared &s;
  const Where &where;
  double *const slope;
  const Threads team;
  static constexpr bool along = KIND != STEP;

  __device__ __forceinline__ Steps(const List &a, const Shared &s, const Where &where,
                                   double *slope)
      : a(a), s(s), where(where), slope(slope), team() {}

  __device__ __forceinline__ View view(int i) const {
    return View{a.K, a.L, s.wide, i < 0 || one_of(a.along_L, i)};
  }
  __device__ __forceinline__ cx *held(int field) const {
    return reinterpret_cast<cx *>(s.base() + s.held) + field * a.K * a.L * s.wide;
  }
  __device__ __forceinline__ cx *kept(int at) const {
    return reinterpret_cast<cx *>(s.base() + at);
  }
  // Voxels of the array, and of what a derivative is along; and what the first of two
  // steps makes of them.
  __device__ __forceinline__ cx *M() const { return held(0); }
  __device__ __forceinline__ cx *D() const { return held(1); }
  __device__ __forceinline__ cx *N() const { return held(along ? 2 : 1); }
  __device__ __forceinline__ cx *E() const { return held(3); }

  /// f(e, patch, joint entry, voxel) for every entry held, voxels from v on.
  template <class F> __device__ __forceinline__ void entries(F f) const {
    team.each(a.K * a.L * s.wide,
              [&](int e) { f(e, e / (a.L * s.wide), e / s.wide % a.L, e % s.wide); });
  }
  __device__ __forceinline__ void load(int v) const {
    entries([&](int e, int k, int l, int u) {
      const bool there = v + u < a.V;
      cx x{0.f, 0.f}, d{0.f, 0.f};
      if (there) {
        const auto column = where.column(k, v + u);
        x = column.x(l);
        if (along)
          d = column.d(l);
      }
      M()[e] = x;
      if (along)
        D()[e] = d;
    });
    team.sync();
  }
  template <class F> __device__ __forceinline__ void pieces(F f) const {
    for (int v = 0; v < a.V; v += s.wide)
      load(v), f(v);
  }

  /// Of S d, and with B of S d + B x, the number in this row; `from`: where its column begins.
  __device__ __forceinline__ cx entry(const View &u, int row, int from, const cx *S, const cx *d,
                                      const cx *B, const cx *x) const {
    const int k = u.rows(), n = (k + 1) & ~1;
    const int step = u.step();
    d += from, S += row * n;
    if (B)
      x += from, B += row * n;
    cx sum{0.f, 0.f};
    for (int j = 0; j < k; ++j) {
      sum = sum + S[j] * d[j * step];
      if (B)
        sum = sum + B[j] * x[j * step];
    }
    return sum;
  }
  __device__ __forceinline__ void times(const View &u, const cx *S, const cx *d, const cx *B,
                                        const cx *x, cx *to) const {
    team.each(a.K * a.L * s.wide, [&](int e) {
      const int row = e / u.step() % u.rows();
      to[e] = entry(u, row, e - row * u.step(), S, d, B, x);
    });
    team.sync();
  }

  /// G (+)= x x^H, and with d also Q (+)= d x^H + x d^H.  Few rows leave threads over: then
  /// several share the columns of an entry.
  __device__ __forceinline__ void products(const View &u, const cx *x, const cx *d,
                                           bool more) const {
    const int k = u.rows(), n = (k + 1) & ~1, pairs = k * (k + 1) / 2, columns = u.columns();
    const int threads = blockDim.x;
    int parts = threads / pairs;
    parts = parts < 1 ? 1 : parts > columns ? columns : parts;
    cx *const G = s.work(n).G, *const Q = s.second(n);
    cx *const some = reinterpret_cast<cx *>(s.base() + s.parts);
    const auto put = [&](int e, cx sum, cx cross) {
      int i, j;
      pair(e, i, j);
      const auto add = [&](cx *to, cx part) {
        if (more)
          part = part + to[i * n + j];
        to[i * n + j] = part;
        to[j * n + i] = conj(part);
      };
      add(G, sum);
      if (along && d)
        add(Q, cross);
    };
    team.each(pairs * parts, [&](int one) {
      const int e = one / parts;
      int i, j;
      pair(e, i, j);
      cx sum{0.f, 0.f}, cross{0.f, 0.f};
      const int share = (columns + parts - 1) / parts, first = one % parts * share;
      const int end = first + share < columns ? first + share : columns, run = u.run();
      for (int c = first; c < end;) {
        const int ahead = u.along_L ? c % run : c, left = run - ahead;
        const int many = left < end - c ? left : end - c, p = u.at(i, c), q = u.at(j, c);
        const cx *const y = x + p, *const z = x + q, *const dy = d + p, *const dz = d + q;
        for (int m = 0; m < many; ++m) {
          sum = sum + y[m] * conj(z[m]);
          if (along && d)
            cross = cross + dy[m] * conj(z[m]) + y[m] * conj(dz[m]);
        }
        c += many;
      }
      if (parts == 1)
        return put(e, sum, cross);
      some[one] = sum;
      if (along)
        some[threads + one] = cross;
    });
    team.sync();
    if (parts == 1)
      return;
    team.each(pairs, [&](int e) {
      cx sum{0.f, 0.f}, cross{0.f, 0.f};
      for (int q = 0; q < parts; ++q) {
        sum = sum + some[e * parts + q];
        if (along)
          cross = cross + some[threads + e * parts + q];
      }
      put(e, sum, cross);
    });
    team.sync();
  }

  /// From the products S, and for a derivative B; kept where they are asked for later.
  __device__ __forceinline__ void solve(int i, bool both) const {
    const int k = a.rows(i), n = a.even(i);
    const Work<float> w = s.work(n);
    if (along && both)
      derivative(team, k, one_of(a.t, i), w, s.second(n),
                 [&](int, float part) { EVERY(q, 0, List::MOST) slope[q] += q == i ? part : 0.f; });
    else
      shrinkage(team, k, one_of(a.t, i), w);
    const auto keep = [&](int at, const cx *from) {
      if (at < 0)
        return;
      cx *const to = kept(at);
      team.each(n * n, [&](int e) { to[e] = from[e]; });
      team.sync();
    };
    keep(one_of(s.S, i), w.G);
    if (along && both)
      keep(one_of(s.B, i), s.second(n));
  }

  /// What step i gets of the array: that of the image, or what the step before makes of it.
  __device__ __forceinline__ const cx *point(int i) const {
    if (i <= 0)
      return M();
    times(view(0), kept(s.S[0]), M(), nullptr, nullptr, N());
    return N();
  }
  /// The same for what a derivative is along.  Called after `point` of the later step.
  __device__ __forceinline__ const cx *direction(int i) const {
    if (!along)
      return nullptr;
    if (KIND == ALONG ? i <= 0 : i == a.count - 1)
      return D();
    if (KIND == ALONG)
      times(view(0), kept(s.S[0]), D(), kept(s.B[0]), M(), E());
    else
      times(view(1), kept(s.S[1]), D(), kept(s.B[1]), point(1), E());
    return E();
  }

  /// S d + B x, or S x, goes back.
  __device__ __forceinline__ void give(int i, int v, const cx *x, const cx *d, bool others) const {
    const View u = view(i);
    const int n = (u.rows() + 1) & ~1;
    const cx *const S = i < 0 ? nullptr : s.work(n).G, *const B = s.second(n);
    entries([&](int e, int k, int l, int w) {
      if (v + w >= a.V)
        return;
      const auto column = where.column(k, v + w);
      if (!column.takes(l, others))
        return;
      const int row = u.along_L ? l : k, from = e - row * u.step();
      column.put(l,
                 !S      ? (along ? d : x)[e]
                 : along ? entry(u, row, from, S, d, B, x)
                         : entry(u, row, from, S, x, nullptr, nullptr),
                 others);
    });
    team.sync();
  }

  __device__ __forceinline__ void run() const {
    const int last = a.count - 1;
    for (int i = 0; i < a.count - (KIND == BACK); ++i) {
      pieces([&](int v) {
        const cx *const x = point(i);
        products(view(i), x, KIND == ALONG ? direction(i) : nullptr, v > 0);
      });
      solve(i, KIND == ALONG);
    }
    for (int i = last; i >= 0 && KIND == BACK; --i) {
      pieces([&](int v) {
        const cx *const d = direction(i);
        products(view(i), i == last && i ? point(i) : M(), d, v > 0);
      });
      solve(i, true);
    }
    const int end = KIND == BACK && a.count ? 0 : last;
    for (int others = 0; others <= (along && where.others == AFTER_ALL); ++others)
      pieces([&](int v) {
        const cx *const x = point(end), *const d = direction(end);
        give(end, v, x, d, others);
        if (along && where.others == WITH_EACH)
          give(end, v, x, d, true);
      });
  }

  /// What `run_few` shares.
  MRLANG_HD static constexpr Shared few(int rows) {
    List a(1, rows, 1);
    a.lower(true, 0.f);
    return Shared(a, KIND, Where::own(rows), 0, 0, SIZE_MAX);
  }

  __device__ __forceinline__ auto column_of(int c) const {
    const int k = a.K > 1 ? c / a.V : 0;
    return where.column(k, c - k * a.V);
  }

  /// A single step along few joint entries, with no voxel in shared memory: every thread
  /// has columns of its own, and each entry is read once for the matrix.  The threads' sums
  /// are added within a warp, and then those of the warps.
  template <int R> __device__ __forceinline__ void run_few() const {
    constexpr int N = (R + 1) & ~1, WARPS = along ? 2 : 4, FIELDS = along ? 2 : 1;
    constexpr int ENTRIES = FIELDS * R * R;
    // The places in shared memory are numbers known here, as `few` has them: in registers
    // they make the largest of these kernels spill.
    constexpr size_t MATRICES = few(R).G, VECTORS = few(R).vectors, LINE = few(R).line;
    const Work<float> w = Shared::work(N, MATRICES, VECTORS, LINE);
    cx *const G = w.G, *const Q = G + N * N;
    const int columns = a.K * a.V;
    float sums[ENTRIES] = {};
    const auto add = [&](int field, int i, int j, cx one) {
      float *const to = sums + field * R * R;
      to[i * R + j] += one.x;
      if (j > i)
        to[j * R + i] += one.y;
    };
    team.each(columns, [&](int c) {
      const auto column = column_of(c);
      cx x[R], d[R];
      EVERY(i, 0, R) {
        x[i] = column.x(i);
        if (along)
          d[i] = column.d(i);
      }
      EVERY(i, 0, R)
        EVERY(j, i, R) {
          add(0, i, j, x[i] * conj(x[j]));
          if (along)
            add(1, i, j, d[i] * conj(x[j]) + x[i] * conj(d[j]));
        }
    });
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int apart = 16; apart; apart /= 2)
      EVERY(e, 0, ENTRIES)
        sums[e] += __shfl_xor_sync(~0u, sums[e], apart);
    // Until the matrices are there, the warps' sums lie in the place of two of them.
    float *const all = reinterpret_cast<float *>(G);
    static_assert(WARPS * ENTRIES <= 4 * N * N, "two matrices hold the sums of all warps");
    EVERY(e, 0, ENTRIES)
      if (e % 32 == lane)
        all[warp * ENTRIES + e] = sums[e];
    team.sync();
    if (team.first()) {
      EVERY(e, 0, ENTRIES) {
        float sum = 0.f;
        for (int q = 0; q < WARPS; ++q)
          sum += all[q * ENTRIES + e];
        sums[e] = sum;
      }
      for (int field = 0; field < FIELDS; ++field) {
        const auto at = [&](int e) { return sums[field * R * R + e]; };
        cx *const to = field ? Q : G;
        EVERY(i, 0, R)
          EVERY(j, 0, R)
            to[i * N + j] = hermitian<float>(at, R, i, j);
      }
    }
    team.sync();
    if constexpr (along)
      derivative(team, R, a.t[0], w, Q, [&](int, float part) { slope[0] += part; });
    else
      shrinkage(team, R, a.t[0], w);
    const auto give = [&](auto elsewhere) {
      constexpr bool others = decltype(elsewhere)::value; // where d is zero
      team.each(columns, [&](int c) {
        const auto column = column_of(c);
        if (column.given() == others)
          return;
        cx x[R + 1], d[R + 1];
        EVERY(i, 0, R) {
          x[i] = column.x(i);
          if (along && !others)
            d[i] = column.d(i);
        }
        EVERY(i, 0, R) {
          cx sum{0.f, 0.f};
          EVERY(j, 0, R) {
            if (!others)
              sum = sum + G[i * N + j] * (along ? d : x)[j];
            if (along)
              sum = sum + Q[i * N + j] * x[j];
          }
          column.put(i, sum, others);
        }
      });
    };
    give(std::false_type{});
    if (along && where.others != NEVER) {
      team.sync();
      give(std::true_type{});
    }
  }
};
