// ../formula.h on a card: a thread has a voxel and does all steps of it.  All threads do
// the same step at the same time, so finding out what it is costs an instruction or two
// each.  The registers of a program lie in the block's shared memory: a number of a
// register that is known only when the kernel runs would keep them on the thread's stack,
// in the card's memory.

#include <cuda_runtime.h>

#include "../cuda/nearest.h"
#include "../cuda/staged.h"

#include <algorithm>
#include <type_traits>
#include <vector>

using namespace mrlang_formula;

namespace {

/// Where the voxels of a port lie.
struct Place {
  float *data;
  int64_t strides[4], adds;
};
static_assert(sizeof(Place) == 48);

/// A step as one load.
struct alignas(16) Words {
  unsigned op_to, a_b, c, k;
};

struct Card {
  const Words *steps;
  const Place *places;
  const Table *tables;
  int64_t n[4], voxels;
  int count, registers, first; // the first axis with more than one voxel
};

/// What a card's kernel has in `Step::op`: how many steps are done at once, less one, in
/// the bits from COUNT on; and sums and products as one step, +-x y + z, where x is
/// register a, y register b and z register c if nothing else is said.
enum Form : unsigned {
  PRODUCT = 1 << 6,
  LESS_X = 1 << 7,
  Y_ONE = 1 << 8,
  Y_K = 1 << 9,
  Z_NONE = 1 << 10,
  Z_K = 1 << 11,
  COUNT = 12,
  // And readings and writings, where voxels have one axis (`brief`): the address of the
  // first voxel's number is in the step (c and k), and the distance (a and b), so that
  // nothing has to be read before it.  `to` is the register, of a writing, too.
  LAID_OUT = 1 << 7,
  ADDS = 1 << 8,
  OF_OP = (1 << 6) - 1
};

Step for_card(Step s, const Place *places, bool one_axis) {
  if (s.op == LOAD || s.op == STORE) {
    const Place &p = places[s.op == LOAD ? s.a : s.b];
    const int32_t apart = int32_t(p.strides[3]);
    if (!one_axis)
      return s;
    s.to = s.op == LOAD ? s.to : s.a;
    s.op = uint16_t(s.op | LAID_OUT | (p.adds ? ADDS : 0));
    std::memcpy(&s.a, &apart, sizeof apart);
    std::memcpy(&s.c, &p.data, sizeof p.data);
    return s;
  }
  const auto with = [&](unsigned form) { s.op = uint16_t(PRODUCT | form); };
  switch (s.op) {
  case ADD: s.c = s.b, s.b = 0, with(Y_ONE); break;
  case SUB: s.c = s.a, s.a = s.b, s.b = 0, with(LESS_X | Y_ONE); break;
  case MUL: with(Z_NONE); break;
  case MULK: with(Y_K | Z_NONE); break;
  case ADDK: with(Y_ONE | Z_K); break;
  case KSUB: with(LESS_X | Y_ONE | Z_K); break;
  case FMA: with(0); break;
  case FMAK: with(Y_K); break;
  case FNMA: with(LESS_X); break;
  default: break;
  }
  return s;
}

float __device__ __forceinline__ as_float(unsigned bits) {
  float k;
  memcpy(&k, &bits, sizeof k);
  return k;
}

#ifdef MRLANG_CARD_ON_HOST
static float room[TILE / 4];
#else
extern __shared__ __align__(16) float room[];
#endif

/// The function of a table (`Shape`) and its derivative.
template <int SHAPE> __device__ __forceinline__ void shaped(float x, float &value, float &slope) {
  if constexpr (SHAPE == COSINE) {
    value = cospif(2.f * x), slope = -6.283185307179586f * sinpif(2.f * x);
  } else if constexpr (SHAPE == HYPERBOLIC) {
    value = tanhf(x), slope = 1.f - value * value;
  } else if constexpr (SHAPE == EXPONENTIAL) {
    value = slope = expf(x);
  } else {
    value = x > 0.f ? x : 0.f, slope = x > 0.f ? 1.f : 0.f;
  }
}

/// sum += by * the row's numbers, for the voxels of a thread.  All threads read the same.
template <int V, int N>
__device__ __forceinline__ void add(float (&sum)[V][N], const float (&by)[V], const float *row) {
#pragma unroll
  for (int i = 0; i < N; i += SOME) {
    float4 w[SOME / 4]; // all are asked for before the first is waited for
#pragma unroll
    for (int j = 0; j < SOME / 4; ++j)
      w[j] = reinterpret_cast<const float4 *>(row + i)[j];
#pragma unroll
    for (int j = 0; j < SOME / 4; ++j)
#pragma unroll
      for (int v = 0; v < V; ++v) {
        sum[v][i + 4 * j] += by[v] * w[j].x;
        sum[v][i + 4 * j + 1] += by[v] * w[j].y;
        sum[v][i + 4 * j + 2] += by[v] * w[j].z;
        sum[v][i + 4 * j + 3] += by[v] * w[j].w;
      }
  }
}

/// Rows of a table, wherever they lie.  `turns` and `weight` have the numbers of each input
/// and output one after another, `turns_input` and `weight_output` apart; `first` and
/// `values` the same numbers with those of a row together, `wide` apart: what the first
/// results of a step are summed with, and the values behind them.
struct Rows {
  const float *turns, *shift, *weight, *first, *values;
  int64_t turns_input, weight_output;
  int wide, values_wide;
};

/// sum += the N rows from `row` on, `apart` from each other, times `by`: numbers in a
/// thread's own registers, which wait for nothing but the row.
template <int V, int N, int OUT>
__device__ __forceinline__ void gather(float (&sum)[V][OUT], const float (&by)[V][N],
                                       const float *row, int apart) {
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float4 w[OUT / 4];
#pragma unroll
    for (int i = 0; i < OUT / 4; ++i)
      w[i] = reinterpret_cast<const float4 *>(row + j * apart)[i];
#pragma unroll
    for (int i = 0; i < OUT / 4; ++i)
#pragma unroll
      for (int v = 0; v < V; ++v) {
        sum[v][4 * i] += by[v][j] * w[i].x;
        sum[v][4 * i + 1] += by[v][j] * w[i].y;
        sum[v][4 * i + 2] += by[v][j] * w[i].z;
        sum[v][4 * i + 3] += by[v][j] * w[i].w;
      }
  }
}

/// The sums of a step for the voxels of a thread: up to OUT first results and up to MORE
/// values behind them, in registers of the thread; or with OUT 0 any number of them,
/// in those of the program.
template <int V, int OUT, int VALUES> struct Sums {
  float first[V][OUT ? OUT : 4], values[V][VALUES ? VALUES : 4];
};

/// Up to `some` numbers of a voxel, from register `to` on.
template <int V, int OUT, class At>
__device__ __forceinline__ void put(const float (&sum)[V][OUT], int to, int some, At at) {
#pragma unroll
  for (int p = 0; p < OUT; ++p)
#pragma unroll
    for (int v = 0; v < V; ++v)
      if (p < some)
        at(to + p, v) = sum[v][p];
}

/// `gather` for `count` results, some at a time, into the program's registers from `to` on.
template <int V, int N, class At>
__device__ __forceinline__ void gather(const float (&by)[V][N], const float *row, int apart, int to,
                                       int count, At at) {
  for (int p = 0; p < count; p += 4) {
    float sum[V][4] = {};
    gather(sum, by, row + p, apart);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int v = 0; v < V; ++v)
        if (p + i < count)
          at(to + p + i, v) += sum[v][i];
  }
}

/// A step with a table, N rows at a time.  The T threads of the block first copy some rows
/// to `stage`, in shared memory (as BlochSim's kernels do, src/blochsim/_perk_kernels.hpp):
/// the registers of the voxels leave little of the cache, which is the same memory.
/// `at(r, v)`: register r of voxel v of this thread.  `four`: the first value to keep.
/// OUT, MORE: see `Sums`.  STAGED: they fit there, always.
template <int SHAPE, int T, int V, int N, int OUT, int MORE, bool STAGED, class At>
__device__ __forceinline__ void rows(const Table &q, int kind, int from, int to, int four,
                                     float *stage, At at) {
  const int D = q.inputs, P = q.outputs, wide = padded(P), high = padded(D);
  // Of the values behind other results, four are in registers where that is enough.
  const int behind = MORE == 4 ? four : 0, late = MORE == 4 ? 4 : wide;
  const int all_rows = (q.rows + 2 * SOME - 1) / (2 * SOME) * (2 * SOME); // zeros at the end
  const bool also = kind & ALSO;
  kind = N > SOME ? int(VALUES) : kind & 3; // told apart when this is compiled
  const int first = kind == BACK ? D : P;
  // Behind the numbers of one input or output after another are those of one row after another.
  const float *const turns = q.turns + D * q.turns_input, *const weight =
                                                              q.weight + P * q.weight_output;
  const Rows all{q.turns,       q.shift,         q.weight,
                 kind == BACK ? turns : weight,  weight + behind,
                 q.turns_input, q.weight_output, kind == BACK ? high : wide, wide};
  Sums<V, OUT, MORE> sums = {};
  if constexpr (!OUT)
    for (int p = 0; p < first + (also ? P : 0); ++p)
#pragma unroll
      for (int v = 0; v < V; ++v)
        at(to + p, v) = 0.f;
  const auto add_rows = [&](const Rows &some, int count) {
    for (int f = 0; f < count; f += N) {
      float angle[V][N] = {}, by[V][N] = {}, x[V];
      const auto of = [&](int r) {
#pragma unroll
        for (int v = 0; v < V; ++v)
          x[v] = at(from + r, v);
      };
#pragma unroll
      for (int v = 0; v < V; ++v)
        x[v] = 1.f;
      add(angle, x, some.shift + f);
      for (int d = 0; d < D; ++d) {
        const float *const row = some.turns + d * some.turns_input + f;
        of(d);
        add(angle, x, row);
        if (kind == FORTH)
          of(D + d), add(by, x, row);
      }
      if (kind == BACK)
        for (int p = 0; p < P; ++p)
          of(D + p), add(by, x, some.weight + p * some.weight_output + f);
#pragma unroll
      for (int v = 0; v < V; ++v)
#pragma unroll
        for (int j = 0; j < N; ++j) {
          float slope;
          shaped<SHAPE>(angle[v][j], angle[v][j], slope);
          by[v][j] = kind == VALUES ? angle[v][j] : by[v][j] * slope;
        }
      const float *const one = some.first + f * some.wide, *const two =
                                                               some.values + f * some.values_wide;
      if constexpr (OUT != 0) {
        gather(sums.first, by, one, some.wide);
        if (MORE && also)
          gather(sums.values, angle, two, some.values_wide);
      } else {
        gather(by, one, some.wide, to, first, at);
        if (also)
          gather(angle, two, some.values_wide, to + first, P, at);
      }
    }
  };
  // Columns: the shift; turns; for the way back the weights; and by rows what is summed.
  const int columns = 1 + D + (kind == BACK ? P : 0), ends = columns + all.wide;
  const int held = STAGE / (ends + (also && kind == BACK ? late : 0)) / N * N;
  if (!STAGED && !held) {
    add_rows(all, all_rows);
  } else {
    const float *const summed = stage + columns * held;
    const Rows some{stage + held, stage, stage + (1 + D) * held,
                    summed, kind == BACK ? stage + ends * held : summed + behind,
                    held, held, all.wide, kind == BACK ? late : wide};
    for (int f = 0; f < all_rows; f += held) {
      const int count = all_rows - f < held ? all_rows - f : held, each = count / 4;
      const int one = columns * each, two = one + all.wide * each;
      __syncthreads(); // nobody reads the last ones any more
      staged<T>(stage, 4 * (two + (also && kind == BACK ? late * each : 0)),
                [&](int i, int &place) {
                  if (i >= one) {
                    const bool value = i >= two;
                    const int j = 4 * (i - (value ? two : one)), w = value ? wide : all.wide;
                    place = (value ? ends : columns) * held + j;
                    const float *const row = (value ? all.values : all.first) + int64_t(f) * w;
                    return value && MORE == 4 ? row + j / 4 * int64_t(wide) : row + j;
                  }
                  const int c = i / each, j = 4 * (i - c * each);
                  place = c * held + j;
                  return (c == 0   ? q.shift
                          : c <= D ? q.turns + (c - 1) * q.turns_input
                                   : q.weight + (c - 1 - D) * q.weight_output) +
                         f + j;
                });
      __syncthreads();
      add_rows(some, count);
    }
  }
  if constexpr (OUT != 0) {
    put(sums.first, to, first, at);
    if (MORE && also)
      put(sums.values, to + first + behind, P - behind, at);
  }
}

template <int SHAPE, int T, int V, int ROOM, class At>
__device__ __forceinline__ void rows(const Table &q, int kind, int from, int to, int four,
                                     float *stage, At at) {
  if constexpr (ROOM == FEW)
    rows<SHAPE, T, V, 2 * SOME, 4, 0, true>(q, kind, from, to, four, stage, at);
  else if constexpr (ROOM != ANY)
    rows<SHAPE, T, V, SOME, ROOM == EIGHT ? 8 : ROOM == SIXTEEN ? 16 : 24, 4, true>(
        q, kind, from, to, four, stage, at);
  else if (((kind & 3) == BACK ? q.inputs : q.outputs) + (kind & ALSO ? q.outputs : 0) > LATE)
    rows<SHAPE, T, V, SOME, 0, 0, false>(q, kind, from, to, four, stage, at);
  else
    rows<SHAPE, T, V, SOME, LATE, LATE, false>(q, kind, from, to, four, stage, at);
}

/// What a kernel is made for: the function of its tables, NONE or SEVERAL of them, or
/// NEAREST for signals of K numbers, all of whose rows are scored or few (`of_signals`); with
/// K 0 for those of any number, in double precision.
constexpr int NONE = -1, SEVERAL = -2, SIGNALS = 16;

constexpr int of_signals(int K, int shape, bool all) {
  return SIGNALS + 6 * K + 2 * (narrow(shape) - NEAREST) + all;
}

/// Threads of a block for images in double precision, and whether there is shared memory for
/// their voxels, too.
constexpr int DOUBLES = 128;
inline __host__ __device__ bool holds_voxels(const Table &t, int registers) {
  return DOUBLES * (registers + t.inputs) + STAGE <= TILE / 4;
}

/// A step with NEAREST for signals of K numbers, or any with K 0.
/// `x(k, v)`: number k of voxel v's signal.
template <int K, int SHAPE, int T, int V, class R, class X, class At>
__device__ __forceinline__ void nearest(const Table &t, bool all, X x, int to, float *stage,
                                        [[maybe_unused]] int registers, At at) {
  constexpr int PARTS = SHAPE == NEAREST_COMPLEX ? 2 : 1;
  constexpr bool PAIRED = SHAPE != NEAREST;
  if constexpr (sizeof(R) == sizeof(double)) {
    static_assert(V == 1);
    const Twice twice(t);
    float *const held = holds_voxels(t, registers) ? stage + STAGE + threadIdx.x : nullptr;
    at(to, 0) = doubles<PARTS, PAIRED, T>(twice, all, t.turns_row <= 0, stage, STAGE, held,
                                          [&](int k) { return x(k, 0); });
  } else {
    const Cones<float> c(t);
    const auto into = [&](int v) -> float & { return at(to, v); };
    if (all)
      every<K, PARTS, PAIRED, V, T>(c, stage, STAGE, x, into);
    else
      search<K, PARTS, PAIRED, V>(c, x, into);
  }
}

/// Where a voxel is, by its number.
struct Where {
  int64_t number;
  unsigned at[4]; // a division of 64 bits is a function, for which registers are cleared
  __device__ __forceinline__ Where() {}
  __device__ __forceinline__ Where(const Card &q, int64_t number) : number(number) {
    unsigned rest = unsigned(number);
#pragma unroll
    for (int k = 3; k >= 0; --k) {
      at[k] = 0;
      if (q.n[k] > 1) { // some have fewer axes (`brief`), and dividing is slow
        const unsigned next = q.first == k ? 0 : rest / unsigned(q.n[k]);
        at[k] = rest - next * unsigned(q.n[k]), rest = next;
      }
    }
  }
  __device__ __forceinline__ float *in(const Place &p) const {
    return p.data + at[0] * p.strides[0] + at[1] * p.strides[1] + at[2] * p.strides[2] +
           at[3] * p.strides[3];
  }
};

/// What a step looks for the nearest row of, for the voxels of a thread: `(k, v)`.
template <int V, class R, class At> struct Signal {
  const Card &q;
  const At &at;
  const bool laid;
  const int from;
  Where voxel[V];
  __device__ __forceinline__ Signal(const Card &q, const At &at, int64_t first, int apart,
                                    bool laid, int from)
      : q(q), at(at), laid(laid), from(from) {
#pragma unroll
    for (int v = 0; v < V; ++v)
      voxel[v] = Where(q, first + v * apart);
  }
  __device__ __forceinline__ R operator()(int k, int v) const {
    if (!laid)
      return at(from + k, v);
    return voxel[v].number < q.voxels
               ? *reinterpret_cast<const R *>(voxel[v].in(q.places[from + k]))
               : R(0);
  }
};

/// Blocks that a processor is to have room for (`together`), of any kernel.
constexpr int blocks_for(int V, int SHAPE, int ROOM) {
  if (SHAPE >= SIGNALS) { // which has its voxels in registers, and forty more or some
    const int kind = (SHAPE - SIGNALS) % 6, numbers = (SHAPE - SIGNALS) / 6 * (kind < 2 ? 1 : 2);
    return numbers == 0 ? 4 : V == 1 ? 7 : 65536 / (128 * (4 * numbers + (kind < 4 ? 40 : 48)));
  }
  return V == 1 ? 1 : together(ROOM);
}

/// Up to N steps that need nothing of each other (`at_once`), `some` of them, from `w` on:
/// all are asked for before the first is waited for, as is what they read.
template <int N>
__device__ __forceinline__ void words(const Words *steps, int some, Words (&w)[N]) {
#pragma unroll
  for (int i = 1; i < N; ++i)
    w[i] = i < some ? steps[i] : Words{};
}

template <int V, int N, class At>
__device__ __forceinline__ void products(const Words (&w)[N], int some, At held) {
  float to[N][V];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const unsigned form = w[i].op_to;
    const float k = as_float(w[i].k);
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const float x = held(w[i].a_b & 0xffff, v), b = held(w[i].a_b >> 16, v),
                  c = held(w[i].c & 0xffff, v);
      const float y = form & Y_ONE ? 1.f : form & Y_K ? k : b;
      const float z = form & Z_NONE ? -0.f : form & Z_K ? k : c;
      to[i][v] = fmaf(form & LESS_X ? -x : x, y, z);
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i)
    if (i < some)
#pragma unroll
      for (int v = 0; v < V; ++v)
        held(w[i].op_to >> 16, v) = to[i][v];
}

/// Readings and writings of arrays that are LAID_OUT.
template <int V, int N, class At>
__device__ __forceinline__ void arrays(const Card &q, int64_t first, int apart, const Words (&w)[N],
                                       int some, bool writes, At held) {
  const auto there = [&](int i, int v) {
    return reinterpret_cast<float *>(uint64_t(w[i].k) << 32 | w[i].c) +
           (first + v * apart) * int(w[i].a_b);
  };
  float now[N][V];
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int v = 0; v < V; ++v)
      now[i][v] = i < some && first + v * apart < q.voxels && (!writes || w[i].op_to & ADDS)
                      ? *there(i, v)
                      : -0.f;
#pragma unroll
  for (int i = 0; i < N; ++i)
    if (i < some)
#pragma unroll
      for (int v = 0; v < V; ++v)
        if (float &one = held(w[i].op_to >> 16, v); !writes)
          one = now[i][v];
        else if (first + v * apart < q.voxels)
          *there(i, v) = now[i][v] + one;
}

/// And of the others.
template <int V, int N, class At>
__device__ __forceinline__ void arrays(const Card &q, const Where (&mine)[V], const Words (&w)[N],
                                       int some, bool writes, At held) {
  float now[N][V];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    if (i >= some)
      continue;
    const Place &p = q.places[writes ? w[i].a_b >> 16 : w[i].a_b & 0xffff];
    const bool reads = !writes || p.adds;
#pragma unroll
    for (int v = 0; v < V; ++v)
      now[i][v] = reads && mine[v].number < q.voxels ? *mine[v].in(p) : -0.f;
  }
#pragma unroll
  for (int i = 0; i < N; ++i)
    if (i < some)
#pragma unroll
      for (int v = 0; v < V; ++v)
        if (!writes)
          held(w[i].op_to >> 16, v) = now[i][v];
        else if (mine[v].number < q.voxels)
          *mine[v].in(q.places[w[i].a_b >> 16]) = now[i][v] + held(w[i].a_b & 0xffff, v);
}

/// TAKE.
template <int V, int N, class At>
__device__ __forceinline__ void numbers(const Card &q, const Words (&w)[N], int some, At held) {
  float now[N][V];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    if (i >= some)
      continue;
    const Table &t = q.tables[w[i].a_b >> 16];
#pragma unroll
    for (int v = 0; v < V; ++v)
      now[i][v] = t.turns[row_of(t, held(w[i].a_b & 0xffff, v)) * t.turns_row + (w[i].c & 0xffff)];
  }
#pragma unroll
  for (int i = 0; i < N; ++i)
    if (i < some)
#pragma unroll
      for (int v = 0; v < V; ++v)
        held(w[i].op_to >> 16, v) = now[i][v];
}

/// T threads a block with V voxels each.  SHAPE: of the tables, NONE or SEVERAL of them.
template <int T, int V, int SHAPE, int ROOM>
__global__ void __launch_bounds__(T, blocks_for(V, SHAPE, ROOM)) k_formula(Card q) {
  const int64_t first = int64_t(blockIdx.x) * V * T + threadIdx.x;
  if (SHAPE == NONE && first >= q.voxels)
    return; // with a table all threads copy
  static_assert(SHAPE != NONE || V == 1);
  const Where only = SHAPE == NONE ? Where(q, first) : Where();
  const auto held = [mine = room + threadIdx.x](int r, int v) -> float & {
    return mine[(r * V + v) * T];
  };
  constexpr bool DOUBLE = SHAPE >= SIGNALS && SHAPE < SIGNALS + 6;
  using R = std::conditional_t<DOUBLE, double, float>;
  const auto signal = [&](int kind, int from) {
    return Signal<V, R, decltype(held)>(q, held, first, T, kind & LAID, from);
  };
  Words next = q.steps[0]; // asked for while the step before is done
  for (int s = 0; s < q.count; ++s) {
    const Words w = next;
    const unsigned to = w.op_to >> 16, ia = w.a_b & 0xffff, ib = w.a_b >> 16, ic = w.c & 0xffff;
    const float k = as_float(w.k);
    const unsigned op = w.op_to & OF_OP;
    if constexpr (SHAPE != NONE)
      if (op == ROWS) {
        const Table t = q.tables[ib];
        float *const stage = room + q.registers * T * V;
        const int kind = int(ic), from = int(ia), into = int(to);
        const int four = int(w.k & 0xfffc); // of a `Range`
        if constexpr (SHAPE >= SIGNALS)
          nearest<(SHAPE - SIGNALS) / 6, NEAREST + (SHAPE - SIGNALS) % 6 / 2, T, V, R>(
              t, (SHAPE - SIGNALS) % 2, signal(kind, from), into, stage, q.registers,
              held);
        else if constexpr (SHAPE >= 0)
          rows<SHAPE, T, V, ROOM>(t, kind, from, into, four, stage, held);
        else if (t.shape == COSINE)
          rows<COSINE, T, V, ROOM>(t, kind, from, into, four, stage, held);
        else if (t.shape == HYPERBOLIC)
          rows<HYPERBOLIC, T, V, ROOM>(t, kind, from, into, four, stage, held);
        else if (t.shape == EXPONENTIAL)
          rows<EXPONENTIAL, T, V, ROOM>(t, kind, from, into, four, stage, held);
        else if (t.shape == NEAREST)
          nearest<0, NEAREST, T, V, R>(
              t, all_of_them(t, Cones<R>(t)), signal(kind, from), into, stage, q.registers,
              held);
        else if (t.shape == NEAREST_PAIRED)
          nearest<0, NEAREST_PAIRED, T, V, R>(
              t, all_of_them(t, Cones<R>(t)), signal(kind, from), into, stage, q.registers,
              held);
        else if (t.shape == NEAREST_COMPLEX)
          nearest<0, NEAREST_COMPLEX, T, V, R>(
              t, all_of_them(t, Cones<R>(t)), signal(kind, from), into, stage, q.registers,
              held);
        else
          rows<POSITIVE, T, V, ROOM>(t, kind, from, into, four, stage, held);
        if (s + 1 < q.count)
          next = q.steps[s + 1]; // which takes no registers during the rows
        continue;
      }
    const int some = 1 + int(w.op_to >> COUNT & 3);
    const Words *const here = q.steps + s;
    if ((s += some - 1) + 1 < q.count)
      next = q.steps[s + 1];
    // Four voxels of a thread overlap each other's waits, and leave few registers.
    constexpr int N = V > 2 ? 1 : AT_ONCE;
    if (w.op_to & PRODUCT && (some == 1 || N == 1)) {
      for (int i = 0; i < some; ++i) {
        const Words one[1] = {i ? here[i] : w};
        products<V>(one, 1, held);
      }
      continue;
    }
    if (w.op_to & PRODUCT || op == LOAD || op == STORE || op == TAKE) {
      for (int i = 0; i < some; i += N) {
        Words all[N] = {i ? here[i] : w};
        const int count = some - i;
        words(here + i, count, all);
        if (w.op_to & PRODUCT) {
          products<V>(all, count, held);
        } else if (op == TAKE) {
          numbers<V>(q, all, count, held);
        } else if (w.op_to & LAID_OUT) {
          arrays<V>(q, first, T, all, count, op == STORE, held);
        } else {
          // Beside many rows this is nothing, and would else take registers during them.
          Where mine[V];
#pragma unroll
          for (int v = 0; v < V; ++v)
            mine[v] = SHAPE == NONE ? only : Where(q, first + v * T);
          arrays<V>(q, mine, all, count, op == STORE, held);
        }
      }
      continue;
    }
#pragma unroll
    for (int v = 0; v < V; ++v) {
      // What a step does not have is register 0, which is there.
      const float a = held(ia, v), b = held(ib, v), c = held(ic, v);
      float r;
      switch (op) {
      case CONST: r = k; break;
      case DIV: r = a / b; break;
      case MAX: r = a > b ? a : b; break;
      case MIN: r = a < b ? a : b; break;
      case LESS: r = a < b; break;
      case EQUAL: r = a == b; break;
      case SELECT: r = c != 0.f ? a : b; break;
      case KDIV: r = k / a; break;
      case EXP: r = expf(a); break;
      case LOG: r = logf(a); break;
      case SQRT: r = sqrtf(a); break;
      case ABS: r = fabsf(a); break;
      case FLOOR: r = floorf(a); break;
      case TANH: r = tanhf(a); break;
      case ERF: r = erff(a); break;
      case ATAN2: r = atan2f(a, b); break;
      case POW: r = powf(a, b); break;
      default: { // SIN, COS, SINCOS
        float cosine;
        sincosf(a, &r, &cosine);
        if (op == SINCOS)
          held(ic, v) = cosine;
        else if (op == COS)
          r = cosine;
      }
      }
      held(to, v) = r;
    }
  }
}

template <int T, int V, int SHAPE, int ROOM>
void launch_with(const Card &q, int stage, cudaStream_t stream) {
  const unsigned blocks = unsigned((q.voxels + T * V - 1) / (T * V));
  k_formula<T, V, SHAPE, ROOM>
      <<<blocks, T, sizeof(float) * (T * V * q.registers + stage), stream>>>(q);
}

/// Axes whose voxels follow each other in every array become one.
void brief(Card &q, const Place *places, int64_t count) {
  int in = 3;
  for (int k = 2; k >= 0; --k) {
    if (q.n[k] == 1)
      continue;
    bool one = true;
    for (int64_t i = 0; i < count; ++i)
      one = one && places[i].strides[k] == q.n[in] * places[i].strides[in];
    if (one || q.n[in] == 1) {
      if (one)
        q.n[in] *= q.n[k], q.n[k] = 1;
      else
        in = k;
    } else {
      in = k;
    }
  }
  q.first = in;
}

/// As many threads as have room beside the `stage` numbers of a table; false where not even
/// 32 have, or 8 with a table, whose rows take the most time and are read by all threads at
/// once.
template <int SHAPE>
bool launched(const Card &q, [[maybe_unused]] int room, int stage, cudaStream_t stream) {
  if (SHAPE != NONE && (TILE / 4 - stage) / q.registers < 128)
    stage = BLOCK;
  const int fit = (TILE / 4 - stage) / q.registers;
  if constexpr (SHAPE >= 0)
    if (room != ANY && fit >= 128) {
      room == FEW       ? launch_with<64, 2, SHAPE, FEW>(q, stage, stream)
      : room == EIGHT   ? launch_with<64, 2, SHAPE, EIGHT>(q, stage, stream)
      : room == SIXTEEN ? launch_with<64, 2, SHAPE, SIXTEEN>(q, stage, stream)
                        : launch_with<64, 2, SHAPE, MANY>(q, stage, stream);
      return true;
    }
  if constexpr (SHAPE != NONE) {
    if (fit >= 128)
      return launch_with<64, 2, SHAPE, ANY>(q, BLOCK, stream), true;
    if (fit >= 8 && fit < 32) {
      fit >= 16 ? launch_with<16, 1, SHAPE, ANY>(q, BLOCK, stream)
                : launch_with<8, 1, SHAPE, ANY>(q, BLOCK, stream);
      return true;
    }
  } else if (fit >= 128) {
    return launch_with<128, 1, SHAPE, ANY>(q, 0, stream), true;
  }
  if (fit >= 64)
    launch_with<64, 1, SHAPE, ANY>(q, stage, stream);
  else if (fit >= 32)
    launch_with<32, 1, SHAPE, ANY>(q, stage, stream);
  return fit >= 32;
}

/// The kernels for signals of K numbers or more; false where K has none.
template <int K> bool launched_signals(const Card &q, const Table &t, cudaStream_t stream) {
  if constexpr (K > WRITTEN) {
    return false;
  } else {
    const Cones<float> c(t);
    if (c.K != K)
      return launched_signals<K + 1>(q, t, stream);
    const int fit = (TILE / 4 - BLOCK) / q.registers; // the search needs no BLOCK, and has it here
    const auto run = [&](auto shape) {
      constexpr int SHAPE = decltype(shape)::value;
      if (all_of_them(t, c)) { // which more voxels of a thread share
        if (fit >= 512)
          launch_with<128, 4, of_signals(K, SHAPE, true), ANY>(q, BLOCK, stream);
        else if (fit >= 256)
          launch_with<64, 4, of_signals(K, SHAPE, true), ANY>(q, BLOCK, stream);
        else if (fit >= 128)
          launch_with<64, 2, of_signals(K, SHAPE, true), ANY>(q, BLOCK, stream);
        return fit >= 128;
      }
      if (fit >= 128)
        launch_with<128, 1, of_signals(K, SHAPE, false), ANY>(q, 0, stream);
      return fit >= 128;
    };
    return t.shape == NEAREST          ? run(std::integral_constant<int, NEAREST>())
           : t.shape == NEAREST_PAIRED ? run(std::integral_constant<int, NEAREST_PAIRED>())
                                       : run(std::integral_constant<int, NEAREST_COMPLEX>());
  }
}

/// The kernels for images in double precision.
bool launched_doubles(const Card &q, const Table &t, cudaStream_t stream) {
  if ((TILE / 4 - BLOCK) / q.registers < DOUBLES)
    return false;
  const int room = BLOCK + (holds_voxels(t, q.registers) ? DOUBLES * t.inputs : 0);
  const auto run = [&](auto shape) {
    constexpr int SHAPE = decltype(shape)::value;
    if (all_of_them(t, Twice(t).cones))
      launch_with<DOUBLES, 1, of_signals(0, SHAPE, true), ANY>(q, room, stream);
    else
      launch_with<DOUBLES, 1, of_signals(0, SHAPE, false), ANY>(q, room, stream);
    return true;
  };
  const int shape = narrow(t.shape);
  return shape == NEAREST          ? run(std::integral_constant<int, NEAREST>())
         : shape == NEAREST_PAIRED ? run(std::integral_constant<int, NEAREST_PAIRED>())
                                   : run(std::integral_constant<int, NEAREST_COMPLEX>());
}

} // namespace

extern "C" {

/// Registers of the longest program that a card takes, with a table or without.
__attribute__((visibility("default"))) int64_t mrlang_cuda_formula_most(int64_t tables) {
  return tables ? (TILE / 4 - BLOCK) / 8 : TILE / 4 / 32;
}

/// Runs `sizes[0]` steps with `sizes[1]` ports, `sizes[2]` registers and `sizes[3]` tables;
/// `held` is memory of the card for the steps (16
/// bytes each), the ports (48) and the tables (72).
__attribute__((visibility("default"))) int64_t
mrlang_cuda_formula(const void *steps, const void *ports, const int64_t *sizes, const void *task,
                    void *held, void *queue) {
  const Task &t = *static_cast<const Task *>(task);
  const Port *const port = static_cast<const Port *>(ports);
  const auto stream = static_cast<cudaStream_t>(queue);
  const size_t first = sizeof(Step) * sizes[0], last = first + sizeof(Place) * sizes[1];
  const size_t all = last + sizeof(Table) * sizes[3];
  std::vector<char> table(all);
  const Step *const step = static_cast<const Step *>(steps);
  Place *const places = reinterpret_cast<Place *>(table.data() + first);
  for (int64_t i = 0; i < sizes[1]; ++i) {
    const Array &a = t.of(port[i]);
    Place &p = places[i];
    p.data = a.data + port[i].item * a.item + port[i].part * a.part;
    for (int k = 0; k < 4; ++k)
      p.strides[k] = a.strides[k];
    p.adds = a.adds;
  }
  if (sizes[3])
    std::memcpy(table.data() + last, t.tables, sizeof(Table) * sizes[3]);
  Card q;
  q.steps = static_cast<const Words *>(held);
  q.places = reinterpret_cast<const Place *>(static_cast<const char *>(held) + first);
  q.tables = reinterpret_cast<const Table *>(static_cast<const char *>(held) + last);
  q.voxels = 1, q.count = int(sizes[0]);
  q.registers = int(sizes[2]) > 0 ? int(sizes[2]) : 1;
  for (int k = 0; k < 4; ++k)
    q.voxels *= q.n[k] = t.n[k];
  brief(q, places, sizes[1]);
  const bool one_axis =
      q.first == 3 && std::all_of(places, places + sizes[1], [](const Place &p) {
        return p.strides[3] == int32_t(p.strides[3]);
      });
  for (int64_t i = 0; i < sizes[0];)
    for (int some = at_once(step + i, sizes[0] - i), k = 0; k < some; ++k, ++i) {
      Step one = for_card(step[i], places, one_axis);
      one.op = uint16_t(one.op | (k ? 0 : some - 1) << COUNT);
      std::memcpy(table.data() + i * sizeof one, &one, sizeof one);
    }
  // Memory of the host that is not pinned is read before the copy returns.
  cudaMemcpyAsync(held, table.data(), all, cudaMemcpyHostToDevice, stream);
  bool fits = false;
  int shape = NONE; // of tables whose rows are summed or looked at
  const Table *signals = nullptr;
  for (int64_t i = 0; i < sizes[3]; ++i) {
    const int one = t.tables[i].shape;
    if (one == TAKEN)
      continue;
    signals = one >= NEAREST && shape == NONE ? &t.tables[i] : nullptr;
    shape = shape == NONE || (shape == one && one < NEAREST) ? one : SEVERAL;
  }
  if (signals && signals->shape >= WIDE)
    return launched_doubles(q, *signals, stream) && cudaGetLastError() == cudaSuccess ? 0 : 1;
  if (signals && launched_signals<1>(q, *signals, stream))
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
  shape = shape >= TAKEN ? int(SEVERAL) : shape;
  int room = FEW, stage = 0; // for the step that needs the most
  for (int64_t i = 0; i < sizes[0]; ++i)
    if (const Step &s = step[i]; s.op == ROWS && t.tables[s.b].shape < TAKEN)
      room = std::max(room, int(room_for(t.tables[s.b].inputs, t.tables[s.b].outputs, s, stage)));
  if (shape == SEVERAL || room == ANY)
    room = ANY, stage = BLOCK;
  switch (shape) {
  case NONE: fits = launched<NONE>(q, room, stage, stream); break;
  case SEVERAL: fits = launched<SEVERAL>(q, room, stage, stream); break;
  case COSINE: fits = launched<COSINE>(q, room, stage, stream); break;
  case HYPERBOLIC: fits = launched<HYPERBOLIC>(q, room, stage, stream); break;
  case EXPONENTIAL: fits = launched<EXPONENTIAL>(q, room, stage, stream); break;
  default: fits = launched<POSITIVE>(q, room, stage, stream);
  }
  if (!fits && shape == NONE && sizes[3]) // a long program, for the kernels with fewer threads
    fits = launched<SEVERAL>(q, ANY, BLOCK, stream);
  if (!fits)
    return 1;
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
}
