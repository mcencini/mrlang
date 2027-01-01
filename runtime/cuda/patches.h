// What is done to groups of patches of an image (docs/design/steps-on-patches.md), on cards:
// ../cpu/patches.h.  A thread block takes a group.  Its array, L entries of K patches of V
// voxels, is in shared memory with the small matrices, where it fits.  Else it is read in
// pieces, once for each step that asks for sums over all of it and once for the result: some
// voxels at a time where no step turns the patches, and one joint entry at a time where none
// lowers singular values along them.
//
// Where the groups lie, and how they go back, is said by a type `Where`:
//
//   column(k, v)    voxel v of patch k, which has
//     x(i), d(i)       joint entry i, and that of what a derivative is along
//     takes(i, others) whether joint entry i goes back by put(i, y, others)
//     put(i, y, others)  takes the result, or with `others` what goes to entries that are
//                      given elsewhere
//     given()          `takes(i, false)`, where it is the same for all i
//   others       when that is done: NEVER, or once each voxel held has its own result, or once
//                all have
//   own(rows)    bytes of shared memory, from its beginning on
//   reads(kind)  numbers that a thread asks for before it waits for the first
//   TABLED       whether a column is found once for all entries of it that are held: then
//                place(k, v) gives a number of 64 bits, and column(place) the column

#pragma once

#include "../block_steps.h"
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

/// LOWER: the singular values, by t, of the array unfolded along the patches or the joint
/// entries.  TURN: by a real matrix along an axis of the patches, or by its transpose.
/// SOFTEN: the size of the numbers, that of all joint entries of a voxel together or of every
/// one alone, by t.  SHAPED: either may have any function of them instead (`Shaped`), whose
/// numbers lie among those of the matrices.
enum What { LOWER = 1, TURN = 2, SOFTEN = 4, SHAPED = 8 };

struct Step {
  int what = 0;
  bool along_L = false;     // LOWER
  float t = 0.f, per = 1.f; // LOWER, SOFTEN: the threshold, and its derivative for the caller's
  bool together = true;     // SOFTEN
  int shape = -1;           // LOWER, SOFTEN: where the numbers of a function begin
  int slope = 0;            // and the number of its derivative for t
  int side = 0, stride = 0; // TURN: the axis, in voxels
  int matrix = 0;           // where its numbers begin
  bool back = false;
  int S = -1, B = -1; // LOWER: where its matrices are kept; -1: where they are worked on
};

struct List {
  static constexpr int MOST = 2 * MAX_AXES + 1, SLOPES = 2;
  int K, L, V, count = 0;
  Step step[MOST] = {};
  MRLANG_HD constexpr List(int K, int L, int V) : K(K), L(L), V(V) {}
  /// The threshold is t times `per`.
  MRLANG_HD constexpr void lower(bool along_L, float t, int slope = 0, float per = 1.f,
                                 int shape = -1) {
    Step &a = step[count++];
    a.what = LOWER, a.along_L = along_L, a.t = t * per, a.per = per, a.slope = slope;
    a.shape = shape;
  }
  MRLANG_HD constexpr void turn(int side, int stride, int matrix, bool back) {
    Step &a = step[count++];
    a.what = TURN, a.side = side, a.stride = stride, a.matrix = matrix, a.back = back;
  }
  MRLANG_HD constexpr void soften(float t, float per, bool together, int shape) {
    Step &a = step[count++];
    a.what = SOFTEN, a.t = t * per, a.per = per, a.together = together, a.shape = shape;
  }
  MRLANG_HD constexpr int rows(int a) const { return step[a].along_L ? L : K; }
  MRLANG_HD constexpr int many(int what) const {
    int n = 0;
    for (int i = 0; i < count; ++i)
      n += (step[i].what & what) != 0;
    return n;
  }
};

/// What a thread block holds in shared memory: what is the caller's own, the steps with the
/// numbers of their matrices, partial sums, the matrices of steps that are done, those of the
/// one under way, sums over joint entries, and the array or a piece of it.
struct Shared {
  int wide = 0, deep = 0; // voxels of a patch and joint entries at a time; 0: not even one fits
  bool whole = false;     // the array stays there from step to step
  size_t steps = 0, matrices = 0, parts = 0, line = 0, G = 0, vectors = 0, sums = 0, held = 0;
  size_t places = 0; // of the columns that are held, where the groups are `TABLED`
  size_t solving = 0; // bytes from `line` on
  size_t after = 0;   // the eigenvectors: their end
  size_t bytes = 0;

  /// `enough`: that leaves room for other thread blocks; `most`: that there is.  Says in `a`
  /// where the matrices are kept.  `numbers`: of the matrices that turn.
  /// `tabled`: with places, which pay where a column is asked for by several threads.
  MRLANG_HD constexpr Shared(List &a, int kind, int own, int threads, size_t enough, size_t most,
                             int numbers = 0, bool tabled = false) {
    fit(a, kind, own, threads, enough, most, numbers);
    // They may lie where the numbers of a solve go, which are free while pieces come and go.
    const size_t table = size_t(a.K) * wide * sizeof(int64_t);
    if (tabled && !whole && table <= solving)
      places = line;
    else if (tabled)
      places = whole_16(bytes), bytes = places + table;
    if (bytes > most)
      wide = 0;
  }
  MRLANG_HD constexpr void fit(List &a, int kind, int own, int threads, size_t enough, size_t most,
                               int numbers) {
    const bool turned = a.many(TURN | SOFTEN);
    if (turned || a.many(LOWER) > 1) {
      whole = true, wide = a.V, deep = a.L;
      lay_out(a, kind, own, threads, numbers);
      if (bytes <= (turned ? most : enough))
        return;
      whole = false;
    }
    wide = turned ? a.V : 0, deep = turned ? 1 : a.L;
    lay_out(a, kind, own, threads, numbers);
    if (turned) {
      if (bytes > most || a.many(LOWER))
        wide = 0;
      return;
    }
    if (bytes > most)
      return;
    // A single step has the voxels where its eigenvectors are at other times, unless that
    // leaves threads without a number to read and there is room elsewhere.
    const size_t fields = kind == STEP ? 1 : 2, voxel = fields * a.K * a.L * sizeof(cx);
    const size_t room = after - vectors;
    const bool all = room / sizeof(cx) >= fields * threads;
    if (a.count == 1 && (all || bytes + voxel > enough))
      wide = evenly(a.V, room / voxel);
    if (wide) {
      held = vectors;
      return;
    }
    if (bytes + voxel > most)
      return;
    wide = evenly(a.V, bytes + voxel > enough ? 1 : (enough - bytes) / voxel);
    held = round_up<LINE>(bytes), bytes = held + wide * voxel;
  }

  static constexpr size_t LINE = 128;
  template <size_t N> MRLANG_HD static constexpr size_t round_up(size_t n) {
    return (n + N - 1) / N * N;
  }
  MRLANG_HD static constexpr size_t whole_16(size_t n) { return round_up<16>(n); }

  /// As many of V voxels at a time as fit, but no more than the same number of pieces needs:
  /// what a last piece has too much is worked on as well.
  MRLANG_HD static constexpr int evenly(int V, size_t fit) {
    if (!fit || fit >= size_t(V))
      return fit ? V : 0;
    const int pieces = (V + int(fit) - 1) / int(fit);
    return (V + pieces - 1) / pieces;
  }

  MRLANG_HD constexpr void lay_out(List &a, int kind, int own, int threads, int numbers) {
    const size_t fields = kind == STEP ? 1 : 2;
    size_t at = 0;
    const auto take = [&](size_t size) {
      const size_t here = at;
      at += whole_16(size);
      return here;
    };
    // The arrays come before all that is short, so that rows of 16 or 32 numbers begin where
    // lines of 128 bytes do, and a warp that reads one asks for no line more than it fills.
    take(own);
    at = round_up<LINE>(at);
    int n = 0, before = 0;
    const int lowers = a.many(LOWER);
    bool share = false; // the columns of an entry
    for (int i = 0; i < a.count; ++i) {
      Step &q = a.step[i];
      if (q.what != LOWER)
        continue;
      const int rows = a.rows(i), even = (rows + 1) & ~1;
      const size_t size = size_t(even) * even * sizeof(cx);
      const bool earlier = before++ > 0, later = before < lowers;
      const bool keep = kind == BACK ? lowers > 1 : later && !whole;
      q.S = keep ? int(take(size)) : -1;
      q.B = keep && (kind == ALONG || (kind == BACK && earlier)) ? int(take(size)) : -1;
      n = even > n ? even : n;
      share |= threads >= rows * (rows + 1);
    }
    G = take(fields * n * n * sizeof(cx));
    vectors = take(size_t(n) * n * sizeof(cx));
    after = at;
    held = take(fields * a.K * deep * wide * sizeof(cx));
    parts = take(share ? fields * threads * sizeof(cx) : 0);
    solving = n ? (6 * n + 4) * sizeof(float) : 0;
    line = take(solving);
    // Of the few kernels that have no list there, all numbers are known when compiled.
    steps = take(threads ? a.count * sizeof(Step) : 0);
    matrices = take(numbers * sizeof(float));
    sums = take(a.many(SOFTEN) && deep < a.L ? fields * a.K * a.V * sizeof(float) : 0);
    bytes = at;
  }

  /// What lies there from byte `at` on.  Every part begins at a whole number of 16 bytes, and only
  /// where nvcc sees that does it read two complex numbers at once.
  template <class T> __device__ __forceinline__ static T *there(size_t at) {
    return reinterpret_cast<T *>(scratch + at / 16 * 2);
  }
  /// For matrices with rows of n: the third is behind the first.
  __device__ __forceinline__ Work<float> work(int n) const { return work(n, G, vectors, line); }
  __device__ __forceinline__ static Work<float> work(int n, size_t G, size_t vectors, size_t line) {
    Work<float> w;
    w.G = Shared::there<cx>(G);
    w.V = Shared::there<cx>(vectors);
    w.sums = Shared::there<float>(line); // read with the rows of V, four at once
    w.line = w.sums + n;
    w.bound = w.line + 5 * n;
    w.more = reinterpret_cast<int *>(w.bound + 2);
    return w;
  }
  __device__ __forceinline__ cx *second(int n) const {
    return Shared::there<cx>(G) + n * n;
  }
};

} // namespace

/// The piece that is held as a matrix, a row for each patch or for each joint entry.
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

/// The list goes into shared memory: a kernel's own copy, asked for by a number that is not
/// known when compiled, would lie on the stack.
#define SHARE_STEPS(a, s)                                                                          \
  do {                                                                                             \
    for (int i = threadIdx.x; i < (a).count; i += blockDim.x)                                      \
      Shared::there<Step>((s).steps)[i] = (a).step[i];                                             \
    __syncthreads();                                                                               \
  } while (0)

/// `DOES`: what the steps do, which decides what the kernel has code for.
template <int KIND, int DOES, class Where> struct Steps {
  const int K, L, V, count;
  const Shared &s;
  const Where &where;
  double *const slope; // List::SLOPES of them
  const Threads team;
  const Step *const step;
  static constexpr bool along = KIND != STEP, lowers = DOES & LOWER, turns = DOES & TURN;
  static constexpr bool softens = DOES & SOFTEN;

  __device__ __forceinline__ Steps(const List &a, const Shared &s, const Where &where,
                                   double *slope)
      : K(a.K), L(a.L), V(a.V), count(a.count), s(s), where(where), slope(slope), team(),
        step(Shared::there<const Step>(s.steps)) {}

  /// A single operation has a known index and can stay in registers.
  __device__ __forceinline__ Steps(int k, int l, int v, const Step &one, const Shared &s,
                                   const Where &where, double *slope)
      : K(k), L(l), V(v), count(1), s(s), where(where), slope(slope), team(), step(&one) {}

  /// The piece of the array, and that of what a derivative is along.
  __device__ __forceinline__ cx *X() const { return Shared::there<cx>(s.held); }
  __device__ __forceinline__ cx *D() const { return X() + size(); }
  __device__ __forceinline__ int size() const { return K * s.deep * s.wide; }
  /// Sums over the joint entries where they come one at a time; then the weights.
  __device__ __forceinline__ float *sums(int field) const {
    return Shared::there<float>(s.sums) + field * K * V;
  }
  __device__ __forceinline__ View view(int i) const {
    return View{K, s.deep, s.wide, i < 0 || step[i].along_L};
  }
  __device__ __forceinline__ bool is(int i, int what) const {
    return (DOES & what) && (DOES == what || step[i].what == what);
  }
  /// Whether it asks for sums over all pieces.
  __device__ __forceinline__ bool sums_up(int i) const {
    return is(i, LOWER) || (is(i, SOFTEN) && s.deep < L && step[i].together);
  }
  __device__ __forceinline__ const cx *matrix(int at, const cx *under_way) const {
    return at < 0 ? under_way : Shared::there<const cx>(at);
  }
  __device__ __forceinline__ const cx *S(int i, int n) const {
    return matrix(step[i].S, s.work(n).G);
  }
  __device__ __forceinline__ const cx *B(int i, int n) const {
    return matrix(step[i].B, s.second(n));
  }
  __device__ __forceinline__ void add_slope(int i, double part) const {
    const int which = step[i].slope;
    part *= step[i].per;
    EVERY(q, 0, List::SLOPES)
      slope[q] += q == which ? part : 0.;
  }

  /// f(e, patch, joint entry, voxel) for every entry held.
  template <class F> __device__ __forceinline__ void entries(F f) const {
    team.each(size(), [&](int e) { entry(e, f); });
  }
  template <class F> __device__ __forceinline__ void entry(int e, F f) const {
    // A division takes some 15 instructions, a product of the sums that follow 9.
    const int row = K * s.deep == 1 ? 0 : e / s.wide, k = K == 1 ? 0 : row / s.deep;
    f(e, k, row - k * s.deep, e - row * s.wide);
  }
  static constexpr int READS = Where::reads(KIND);
  /// Whether voxel u of what is held from v on is one of patch k's, and its column.
  static constexpr int64_t NONE = INT64_MIN;
  __device__ __forceinline__ auto column(int k, int v, int u, bool &there) const {
    if constexpr (Where::TABLED) {
      const int64_t at = Shared::there<const int64_t>(s.places)[k * s.wide + u];
      there = at != NONE;
      return where.column(at);
    } else {
      there = v + u < V;
      return where.column(k, v + u);
    }
  }
  /// Joint entries from l on, voxels from v on.
  __device__ __forceinline__ void load(int l, int v, bool x, bool d) const {
    if constexpr (Where::TABLED) {
      team.each(K, s.wide, [&](int k, int u) {
        const int64_t at = v + u < V ? where.place(k, v + u) : NONE;
        Shared::there<int64_t>(s.places)[k * s.wide + u] = at;
      });
      team.sync();
    }
    // A thread asks for READS numbers before it waits for the first: the card's memory takes
    // about a microsecond for one that is waited for, and most threads have several.
    const int threads = blockDim.x;
    for (int first = threadIdx.x; first < size(); first += READS * threads) {
      cx a[READS], b[READS];
      EVERY(h, 0, READS) {
        const int e = first + h * threads;
        a[h] = b[h] = cx{0.f, 0.f};
        if (e >= size())
          continue;
        entry(e, [&](int, int k, int i, int u) {
          bool there;
          const auto column = this->column(k, v, u, there);
          if (there && x)
            a[h] = column.x(l + i);
          if (there && along && d)
            b[h] = column.d(l + i);
        });
      }
      EVERY(h, 0, READS) if (first + h * threads < size()) {
        if (x)
          X()[first + h * threads] = a[h];
        if (along && d)
          D()[first + h * threads] = b[h];
      }
    }
    team.sync();
  }
  template <class F> __device__ __forceinline__ void pieces(F f) const {
    for (int l = 0; l < L; l += s.deep)
      for (int v = 0; v < V; v += s.wide)
        f(l, v);
  }

  /// The sum of k products of the numbers in `row`, `next` apart, and those in x, `step`
  /// apart; with `more` also of its numbers and those in z.  Addresses that only go on by steps
  /// take half the instructions of those that are worked out for every number.
  template <class T>
  __device__ __forceinline__ static cx product(int k, const T *row, int next, const cx *x, int step,
                                               const T *more = nullptr, const cx *z = nullptr) {
    cx sum{0.f, 0.f};
    for (int j = 0; j < k; ++j) {
      sum = sum + row[j * next] * x[j * step];
      if (more)
        sum = sum + more[j * next] * z[j * step];
    }
    return sum;
  }

  /// Entry i of every line along an axis becomes make(i, entry 0, y, z): y in the array where
  /// `x`, z in that of a derivative where `d`.  Every thread has those of HELD lines in registers
  /// while these are replaced: where lines are short, waiting for one another after each takes
  /// longer than their products.
  template <int HELD, class F>
  __device__ __forceinline__ void lines(int side, int stride, bool x, bool d, F make) const {
    const int all = size() / side, at_once = blockDim.x / side;
    const int mine = threadIdx.x / side, i = threadIdx.x - mine * side;
    const auto entry = [&](int l) {
      const int row = l / stride;
      return row * stride * (side - 1) + l;
    };
    for (int first = 0; first < all; first += HELD * at_once) {
      cx y[HELD], z[HELD];
      int at[HELD];
      EVERY(h, 0, HELD) {
        const int l = first + h * at_once + mine;
        at[h] = mine < at_once && l < all ? entry(l) : -1;
        if (at[h] >= 0)
          make(i, at[h], y[h], z[h]);
      }
      team.sync();
      EVERY(h, 0, HELD) if (at[h] >= 0) {
        if (x)
          X()[at[h] + i * stride] = y[h];
        if (along && d)
          D()[at[h] + i * stride] = z[h];
      }
      team.sync();
    }
  }

  /// Step i on what is held: on the array where `x`, and its derivative there where `d`,
  /// or the adjoint of that with `back`.  `first`: its slope has not been added yet.
  __device__ __forceinline__ void apply(int i, bool x, bool d, bool back, bool first) const {
    const Step &q = step[i];
    if (is(i, TURN)) {
      const float *const M = Shared::there<const float>(s.matrices) + q.matrix;
      const int side = q.side, stride = q.stride;
      // A loop of its own where the numbers of a row lie one after the other: a step that is not
      // known when compiled is one addition more for every product.
      const auto turned = [&](auto across) {
        constexpr bool ACROSS = decltype(across)::value;
        const int next = ACROSS ? side : 1;
        lines<4>(side, stride, x, d, [&](int r, int at, cx &y, cx &z) {
          const float *const row = ACROSS ? M + r : M + r * side;
          if (x)
            y = product(side, row, next, X() + at, stride);
          if (along && d)
            z = product(side, row, next, D() + at, stride);
        });
      };
      if (q.back != back)
        turned(std::true_type{});
      else
        turned(std::false_type{});
    } else if (is(i, LOWER)) {
      const int k = q.along_L ? L : K, n = (k + 1) & ~1;
      const int stride = q.along_L ? s.wide : s.deep * s.wide;
      const cx *const S_ = S(i, n), *const B_ = B(i, n);
      lines<1>(k, stride, x, d, [&](int r, int at, cx &y, cx &z) {
        if (x)
          y = product(k, S_ + r * n, 1, X() + at, stride);
        if (along && d)
          z = product(k, S_ + r * n, 1, D() + at, stride, B_ + r * n, X() + at);
      });
    } else if (softens) {
      soften(i, x, d, first);
    }
  }

  /// f(gain), with what step i makes of a size.
  template <class F> __device__ __forceinline__ void with_gain(int i, F f) const {
    const float t = step[i].t;
    if constexpr (DOES & SHAPED)
      if (step[i].shape >= 0)
        return f(Shaped{Shared::there<const float>(s.matrices) + step[i].shape, t});
    f(Soft{t});
  }
  /// The weights for a size of step i, and the derivative for its threshold.
  __device__ __forceinline__ float weights(int i, float square, float cross, float &keep,
                                           float &bend) const {
    float part = 0.f;
    with_gain(i, [&](auto f) {
      if constexpr (std::is_same_v<decltype(f), Soft>)
        part = mrlang_block_steps::weights(square, cross, f.t, keep, bend);
      else
        part = mrlang_block_steps::weights(square, cross, f, keep, bend);
    });
    return part;
  }

  __device__ __forceinline__ void soften(int i, bool x, bool d, bool first) const {
    const auto change = [&](int e, float keep, float bend) {
      if (along && d)
        D()[e] = keep * D()[e] + bend * X()[e];
      if (x)
        X()[e] = keep * X()[e];
    };
    if (!step[i].together) {
      team.each(size(), [&](int e) {
        float keep, bend;
        const float cross = along && d ? dot<float>(X()[e], D()[e]) : 0.f;
        const float part = weights(i, square<float>(X()[e]), cross, keep, bend);
        if (along && d && first)
          add_slope(i, part);
        change(e, keep, bend);
      });
    } else if (s.deep < L) {
      const float *const keep = sums(0), *const bend = sums(1);
      team.each(size(), [&](int e) { change(e, keep[e], along ? bend[e] : 0.f); });
    } else {
      team.each(K, s.wide, [&](int k, int u) {
        const int at = k * L * s.wide + u;
        float sum = 0.f, cross = 0.f, keep, bend;
        for (int l = 0; l < L; ++l) {
          const int e = at + l * s.wide;
          sum += square<float>(X()[e]);
          if (along && d)
            cross += dot<float>(X()[e], D()[e]);
        }
        const float part = weights(i, sum, cross, keep, bend);
        if (along && d && first)
          add_slope(i, part);
        for (int l = 0; l < L; ++l)
          change(at + l * s.wide, keep, bend);
      });
    }
    team.sync();
  }

  /// The sums that step i asks for, plus those of the piece that is held; with d also those
  /// of its derivative.
  __device__ __forceinline__ void sum_up(int i, bool d, bool more) const {
    if (is(i, LOWER))
      return products(view(i), X(), along && d ? D() : nullptr, more);
    float *const size_ = sums(0), *const cross = sums(1);
    team.each(size(), [&](int e) {
      size_[e] = (more ? size_[e] : 0.f) + square<float>(X()[e]);
      if (along && d)
        cross[e] = (more ? cross[e] : 0.f) + dot<float>(X()[e], D()[e]);
    });
    team.sync();
  }

  /// G (+)= x x^H, and with d also Q (+)= d x^H + x d^H.  Few rows leave threads over: then
  /// several share the columns of an entry.
  __device__ __forceinline__ void products(const View &u, const cx *x, const cx *d,
                                           bool more) const {
    const int k = u.rows(), n = (k + 1) & ~1, pairs = k * (k + 1) / 2, columns = u.columns();
    const int threads = blockDim.x;
    // Divisions are left out where they can be: a piece of 16 x 16 has as few products.
    int parts = threads < 2 * pairs ? 1 : threads / pairs;
    parts = parts > columns ? columns : parts;
    cx *const G = s.work(n).G, *const Q = s.second(n);
    cx *const some = Shared::there<cx>(s.parts);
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
    const int share = parts == 1 ? columns : (columns + parts - 1) / parts, run = u.run();
    const int apart = u.step() * k - run; // from the end of a run to the next
    team.each(pairs * parts, [&](int one) {
      const int e = parts == 1 ? one : one / parts;
      int i, j;
      pair(e, i, j);
      cx sum{0.f, 0.f}, cross{0.f, 0.f};
      const int first = parts == 1 ? 0 : (one - e * parts) * share;
      const int runs = first && u.along_L ? first / run : 0;
      int left = (first < columns ? columns - first : 0), many = run - (first - runs * run);
      left = left < share ? left : share;
      const cx *y = x + i * u.step() + first + runs * apart;
      const int64_t to_z = (j - i) * u.step();
      for (; left > 0; many = run) {
        many = many < left ? many : left;
        const cx *const z = y + to_z, *const dy = y + (d - x), *const dz = dy + to_z;
        for (int m = 0; m < many; ++m) {
          sum = sum + y[m] * conj(z[m]);
          if (along && d)
            cross = cross + dy[m] * conj(z[m]) + y[m] * conj(dz[m]);
        }
        left -= many, y += many + apart;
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

  /// From the sums the matrices of the step, or the weights; with d those of its derivative.
  __device__ __forceinline__ void solve(int i, bool d) const {
    if (!is(i, LOWER)) {
      float *const keep = sums(0), *const bend = sums(1);
      team.each(K * V, [&](int e) {
        float a, b;
        const float part = weights(i, keep[e], along && d ? bend[e] : 0.f, a, b);
        keep[e] = a;
        if (along && d)
          bend[e] = b, add_slope(i, part);
      });
      return team.sync();
    }
    const int k = step[i].along_L ? L : K, n = (k + 1) & ~1;
    const Work<float> w = s.work(n);
    with_gain(i, [&](auto f) {
      if (along && d)
        derivative(team, k, f, w, s.second(n), [&](int, float part) { add_slope(i, part); });
      else
        shrinkage(team, k, f, w);
    });
    const auto keep = [&](int at, const cx *from) {
      if (at < 0)
        return;
      cx *const to = Shared::there<cx>(at);
      team.each(n * n, [&](int e) { to[e] = from[e]; });
      team.sync();
    };
    keep(step[i].S, w.G);
    if (along && d)
      keep(step[i].B, s.second(n));
  }

  /// What is held goes back; `i`: after this last step, a matrix whose result is not put
  /// down before.
  __device__ __forceinline__ void give(int i, int l, int v, bool others) const {
    const View u = view(i);
    const int k = u.rows(), n = (k + 1) & ~1;
    const cx *const S_ = i < 0 ? nullptr : S(i, n), *const B_ = i < 0 ? nullptr : B(i, n);
    entries([&](int e, int p, int j, int w) {
      bool there;
      const auto column = this->column(p, v, w, there);
      if (!there || !column.takes(l + j, others))
        return;
      cx sum{0.f, 0.f};
      if (i < 0) {
        sum = (along ? D() : X())[e];
      } else {
        const int row = u.along_L ? j : p, step = u.step(), from = e - row * step;
        const cx *const x = X() + from;
        if (along)
          sum = product(k, S_ + row * n, 1, D() + from, step, B_ + row * n, x);
        else
          sum = product(k, S_ + row * n, 1, x, step);
      }
      column.put(l + j, sum, others);
    });
    team.sync();
  }
  /// For every piece `make` makes the array before step i, or before the end where i < 0.
  template <class F> __device__ __forceinline__ void finish(int i, F make) const {
    for (int others = 0; others <= (along && where.others == AFTER_ALL); ++others)
      pieces([&](int l, int v) {
        make(l, v, !others);
        give(i, l, v, others);
        if (along && where.others == WITH_EACH)
          give(i, l, v, true);
      });
  }

  __device__ __forceinline__ void run() const {
    int last = count - 1; // where the array itself is asked for
    while (last >= 0 && is(last, TURN))
      --last;
    if (KIND == BACK)
      return run_back(last);
    bool here = false; // the array is held as it is before step `at`
    int at = 0;
    const auto bring = [&](int l, int v, int to, bool first) {
      if (!here)
        load(l, v, true, along), at = 0;
      for (; at < to; ++at)
        apply(at, !along || at < last, along, false, first);
      here = s.whole;
    };
    for (int i = 0; i < count; ++i) {
      if (!sums_up(i))
        continue;
      pieces([&](int l, int v) {
        bring(l, v, i, s.whole);
        sum_up(i, along, l || v);
      });
      solve(i, along);
    }
    const bool lower = count && is(count - 1, LOWER);
    finish(lower ? count - 1 : -1,
           [&](int l, int v, bool first) { bring(l, v, count - lower, first); });
  }

  /// The adjoint of the derivative: its steps in the opposite order, each at the array that
  /// it has got, which is made again from the image.
  __device__ __forceinline__ void run_back(int last) const {
    for (int i = 0; i < last; ++i) {
      if (!sums_up(i))
        continue;
      pieces([&](int l, int v) {
        load(l, v, true, false);
        for (int j = 0; j < i; ++j)
          apply(j, true, false, false, false);
        sum_up(i, false, l || v);
      });
      solve(i, false);
    }
    // What it is along after the steps behind i, and the array before step i.
    const auto bring = [&](int l, int v, int i, bool first) {
      load(l, v, true, true);
      int at = 0;
      for (int j = count - 1; j >= i && j >= 0; --j) {
        if (!is(j, TURN)) {
          if (at > j)
            load(l, v, true, false), at = 0;
          for (; at < j; ++at)
            apply(at, true, false, false, false);
        }
        if (j > i)
          apply(j, false, true, true, first);
      }
    };
    for (int i = last; i >= 0; --i) {
      if (!sums_up(i))
        continue;
      pieces([&](int l, int v) {
        bring(l, v, i, false);
        sum_up(i, true, l || v);
      });
      solve(i, true);
    }
    const bool lower = count && is(0, LOWER);
    finish(lower ? 0 : -1, [&](int l, int v, bool first) { bring(l, v, lower ? 0 : -1, first); });
  }

  /// What `run_few` shares.
  MRLANG_HD static constexpr Shared few(int rows) {
    List a(1, rows, 1);
    a.lower(true, 0.f);
    return Shared(a, KIND, Where::own(rows), 0, 0, SIZE_MAX);
  }

  __device__ __forceinline__ auto column_of(int c) const {
    const int k = K > 1 ? c / V : 0;
    return where.column(k, c - k * V);
  }

  /// A single step along few joint entries, with no voxel in shared memory: every thread
  /// has columns of its own, and each entry is read once for the matrix.  The threads' sums
  /// are added within a warp, and then those of the warps.
  template <int R> __device__ __forceinline__ void run_few(float t) const {
    constexpr int N = (R + 1) & ~1, WARPS = along ? 2 : 4, FIELDS = along ? 2 : 1;
    constexpr int ENTRIES = FIELDS * R * R;
    // The places in shared memory are numbers known here, as `few` has them: in registers
    // they make the largest of these kernels spill.
    constexpr size_t MATRICES = few(R).G, VECTORS = few(R).vectors, LINE = few(R).line;
    const Work<float> w = Shared::work(N, MATRICES, VECTORS, LINE);
    cx *const G = w.G, *const Q = G + N * N;
    const int columns = K * V;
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
      derivative(team, R, t, w, Q, [&](int, float part) { slope[0] += part; });
    else
      shrinkage(team, R, t, w);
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
