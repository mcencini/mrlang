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
  int count, registers;
};

/// Bytes of shared memory a block may ask for.
constexpr int TILE = 48 << 10;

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

constexpr int SOME = 16;    // rows of a table at a time
constexpr int MORE = 32;    // where only values are asked for; a table has a multiple of it
constexpr int STAGE = 1024; // numbers of a table in shared memory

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

/// And the other way: sum over the rows of `by` times their numbers, to `to(v)`.  In four
/// sums: in one, every product would wait for the one before it.
template <int V, int N, class To>
__device__ __forceinline__ void gather(const float (&by)[V][N], const float *row, To to) {
  float sum[V][4] = {};
#pragma unroll
  for (int i = 0; i < N; i += SOME) {
    float4 w[SOME / 4];
#pragma unroll
    for (int j = 0; j < SOME / 4; ++j)
      w[j] = reinterpret_cast<const float4 *>(row + i)[j];
#pragma unroll
    for (int j = 0; j < SOME / 4; ++j)
#pragma unroll
      for (int v = 0; v < V; ++v) {
        sum[v][0] += by[v][i + 4 * j] * w[j].x;
        sum[v][1] += by[v][i + 4 * j + 1] * w[j].y;
        sum[v][2] += by[v][i + 4 * j + 2] * w[j].z;
        sum[v][3] += by[v][i + 4 * j + 3] * w[j].w;
      }
  }
#pragma unroll
  for (int v = 0; v < V; ++v)
    to(v) += (sum[v][0] + sum[v][1]) + (sum[v][2] + sum[v][3]);
}

/// Rows of a table, wherever they lie: the numbers of each input and output one after
/// another, `turns_input` and `weight_output` apart.
struct Rows {
  const float *turns, *shift, *weight;
  int64_t turns_input, weight_output;
};

/// Results of the voxels of a thread: OUT of them in registers of its own, which no
/// other step has to wait for, or with OUT 0 those of the program.
template <int OUT, int V> struct Sums {
  float held[V][OUT ? OUT : 1];

  /// `add(to)` for the numbers [from, to) of them, where `to(v)` is a sum.
  template <class At, class F>
  __device__ __forceinline__ void each(int first, int from, int to, At at, int into, F add) {
    if constexpr (OUT != 0) {
#pragma unroll
      for (int p = 0; p < OUT; ++p)
        if (p >= first + from && p < first + to)
          add(p - first, [&](int v) -> float & { return held[v][p]; });
    } else {
      for (int p = from; p < to; ++p)
        add(p, [&](int v) -> float & { return at(into + first + p, v); });
    }
  }
};

/// `count` rows of a table, N at a time, of a step (`Kind`).  `at(r, v)`: register r of
/// voxel v of this thread.
template <int SHAPE, int N, int V, int OUT, class At>
__device__ __forceinline__ void add_rows(const Rows &q, int count, int D, int P, int kind, bool also,
                                         int few, Range wanted, int from, int to, int behind, At at,
                                         Sums<OUT, V> &sums) {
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
    add(angle, x, q.shift + f);
    for (int d = 0; d < D; ++d) {
      const float *const row = q.turns + d * q.turns_input + f;
      of(d);
      add(angle, x, row);
      if (kind == FORTH)
        of(D + d), add(by, x, row);
    }
    if (kind == BACK)
      for (int p = 0; p < P; ++p)
        of(D + p), add(by, x, q.weight + p * q.weight_output + f);
#pragma unroll
    for (int v = 0; v < V; ++v)
#pragma unroll
      for (int j = 0; j < N; ++j) {
        float slope;
        shaped<SHAPE>(angle[v][j], angle[v][j], slope);
        by[v][j] *= slope;
      }
    if (kind == VALUES || also)
      sums.each(behind, wanted.from, wanted.to, at, to, [&](int p, auto sum) {
        gather(angle, q.weight + p * q.weight_output + f, sum);
      });
    if (kind == FORTH)
      sums.each(0, 0, few, at, to, [&](int p, auto sum) {
        gather(by, q.weight + p * q.weight_output + f, sum);
      });
    if (kind == BACK)
      sums.each(0, 0, few, at, to, [&](int d, auto sum) {
        gather(by, q.turns + d * q.turns_input + f, sum);
      });
  }
}

/// A step with a table.  The T threads of the block first copy some rows to `stage`, in
/// shared memory (as BlochSim's kernels do, src/blochsim/_perk_kernels.hpp): the registers
/// of the voxels leave little of the cache, which is the same memory.
/// N rows at a time; OUT: see `Sums`.
template <int SHAPE, int T, int V, int N, int OUT, class At>
__device__ __forceinline__ void rows(const Table &q, int held, int kind, int few, Range wanted,
                                     int from, int to, float *stage, At at) {
  const int D = q.inputs, P = q.outputs, columns = 1 + D + P;
  const bool also = kind & ALSO;
  kind = N == MORE ? int(VALUES) : kind & 3; // told apart when this is compiled
  const int behind = kind == VALUES ? 0 : kind == BACK ? D : P, out = behind + (also ? P : 0);
  if (!also)
    wanted = {0, uint16_t(few)};
  Sums<OUT, V> sums = {};
#pragma unroll
  for (int v = 0; v < V; ++v)
    for (int p = 0; !OUT && p < (out ? out : P); ++p)
      at(to + p, v) = 0.f;
  const auto add_some = [&](const Rows &some, int count) {
    add_rows<SHAPE, N, V>(some, count, D, P, kind, also, few, wanted, from, to, behind, at, sums);
  };
  const auto done = [&] {
#pragma unroll
    for (int p = 0; p < OUT; ++p)
#pragma unroll
      for (int v = 0; v < V; ++v)
        if (p < (out ? out : P))
          at(to + p, v) = sums.held[v][p];
  };
  if (!held) {
    add_some({q.turns, q.shift, q.weight, q.turns_input, q.weight_output}, q.rows);
    return done();
  }
  const Rows some{stage + held, stage, stage + (1 + D) * held, held, held};
  for (int f = 0; f < q.rows; f += held) {
    const int left = (q.rows - f + MORE - 1) / MORE * MORE;
    const int count = left < held ? left : held, each = count / 4;
    __syncthreads(); // nobody reads the last ones any more
    staged<T>(stage, columns * count, [&](int i, int &place) {
      const int c = i / each, j = 4 * (i - c * each);
      place = c * held + j;
      return (c == 0   ? q.shift
              : c <= D ? q.turns + (c - 1) * q.turns_input
                       : q.weight + (c - 1 - D) * q.weight_output) +
             f + j;
    });
    __syncthreads();
    add_some(some, count);
  }
  done();
}

template <int SHAPE, int T, int V, class At>
__device__ __forceinline__ void rows(const Table &q, int kind, int few, Range wanted, int from,
                                     int to, float *stage, At at) {
  constexpr int FEW = 8; // sums over a table have few outputs mostly
  const int first = (kind & 3) == BACK ? q.inputs : q.outputs;
  const int out = first + (kind & ALSO ? q.outputs : 0);
  int held = STAGE / (1 + q.inputs + q.outputs);
  held = held / (held < MORE ? SOME : MORE) * (held < MORE ? SOME : MORE);
  if (kind == VALUES && held % MORE == 0 && out <= FEW)
    rows<SHAPE, T, V, MORE, FEW>(q, held, kind, few, wanted, from, to, stage, at);
  else if (out <= LATE)
    rows<SHAPE, T, V, SOME, LATE>(q, held, kind, few, wanted, from, to, stage, at);
  else
    rows<SHAPE, T, V, SOME, 0>(q, held, kind, few, wanted, from, to, stage, at);
}

/// What a kernel is made for: the function of its tables, NONE or SEVERAL of them, or
/// NEAREST for signals of K numbers, all of whose rows are scored or few (`of_signals`).
constexpr int NONE = -1, SEVERAL = -2, SIGNALS = 16;

constexpr int of_signals(int K, int shape, bool all) {
  return SIGNALS + 6 * K + 2 * (shape - NEAREST) + all;
}

/// A step with NEAREST for signals of K numbers, or any with K 0.
template <int K, int SHAPE, int T, int V, class At>
__device__ __forceinline__ void nearest(const Table &t, bool all, int from, int to, float *stage,
                                        At at) {
  constexpr int PARTS = SHAPE == NEAREST_COMPLEX ? 2 : 1;
  constexpr bool PAIRED = SHAPE != NEAREST;
  const Cones c(t);
  const auto x = [&](int k, int v) { return at(from + k, v); };
  const auto into = [&](int v) -> float & { return at(to, v); };
  if (all)
    every<K, PARTS, PAIRED, V, T>(c, stage, STAGE, x, into);
  else
    search<K, PARTS, PAIRED, V>(c, x, into);
}

/// T threads a block with V voxels each.  SHAPE: see above.
template <int T, int V, int SHAPE> __global__ void k_formula(Card q) {
  int64_t at[V][4];
  bool in[V];
#pragma unroll
  for (int v = 0; v < V; ++v) {
    int64_t rest = (int64_t(blockIdx.x) * V + v) * T + threadIdx.x;
    in[v] = rest < q.voxels;
    at[v][3] = rest % q.n[3], rest /= q.n[3];
    at[v][2] = rest % q.n[2], rest /= q.n[2];
    at[v][1] = rest % q.n[1], at[v][0] = rest / q.n[1];
  }
  if (SHAPE == NONE && !in[0])
    return; // with a table all threads copy
  const auto held = [mine = room + threadIdx.x](int r, int v) -> float & {
    return mine[(r * V + v) * T];
  };
  for (int s = 0; s < q.count; ++s) {
    const Words w = q.steps[s];
    const unsigned to = w.op_to >> 16, ia = w.a_b & 0xffff, ib = w.a_b >> 16, ic = w.c & 0xffff;
    const float k = as_float(w.k);
    const unsigned op = w.op_to & 0xffff;
    if constexpr (SHAPE != NONE)
      if (op == ROWS) {
        const Table t = q.tables[ib];
        float *const stage = room + q.registers * T * V;
        const int kind = int(ic), few = int(w.c >> 16), from = int(ia), into = int(to);
        const Range wanted{uint16_t(w.k & 0xffff), uint16_t(w.k >> 16)};
        if (t.shape == TAKEN) {
#pragma unroll
          for (int v = 0; v < V; ++v) {
            const float4 *const row =
                reinterpret_cast<const float4 *>(t.turns + row_of(t, held(from, v)) * t.turns_row);
            for (int p = 0; p < few; p += 4) {
              const float4 four = row[p / 4];
              held(into + p, v) = four.x;
              if (p + 1 < few)
                held(into + p + 1, v) = four.y;
              if (p + 2 < few)
                held(into + p + 2, v) = four.z;
              if (p + 3 < few)
                held(into + p + 3, v) = four.w;
            }
          }
          continue;
        }
        if constexpr (SHAPE >= SIGNALS)
          nearest<(SHAPE - SIGNALS) / 6, NEAREST + (SHAPE - SIGNALS) % 6 / 2, T, V>(
              t, (SHAPE - SIGNALS) % 2, from, into, stage, held);
        else if constexpr (SHAPE == TAKEN)
          ;
        else if constexpr (SHAPE >= 0)
          rows<SHAPE, T, V>(t, kind, few, wanted, from, into, stage, held);
        else if (t.shape == COSINE)
          rows<COSINE, T, V>(t, kind, few, wanted, from, into, stage, held);
        else if (t.shape == HYPERBOLIC)
          rows<HYPERBOLIC, T, V>(t, kind, few, wanted, from, into, stage, held);
        else if (t.shape == EXPONENTIAL)
          rows<EXPONENTIAL, T, V>(t, kind, few, wanted, from, into, stage, held);
        else if (t.shape == NEAREST)
          nearest<0, NEAREST, T, V>(t, all_of_them(t, Cones(t)), from, into, stage, held);
        else if (t.shape == NEAREST_PAIRED)
          nearest<0, NEAREST_PAIRED, T, V>(t, all_of_them(t, Cones(t)), from, into, stage, held);
        else if (t.shape == NEAREST_COMPLEX)
          nearest<0, NEAREST_COMPLEX, T, V>(t, all_of_them(t, Cones(t)), from, into, stage, held);
        else
          rows<POSITIVE, T, V>(t, kind, few, wanted, from, into, stage, held);
        continue;
      }
#pragma unroll
    for (int v = 0; v < V; ++v) {
      if (op == LOAD || op == STORE) {
        const Place &p = q.places[op == LOAD ? ia : ib];
        float *const there = p.data + at[v][0] * p.strides[0] + at[v][1] * p.strides[1] +
                             at[v][2] * p.strides[2] + at[v][3] * p.strides[3];
        if (op == LOAD)
          held(to, v) = in[v] ? *there : 0.f;
        else if (in[v])
          *there = p.adds ? *there + held(ia, v) : held(ia, v);
        continue;
      }
      // What a step does not have is register 0, which is there.
      const float a = held(ia, v), b = held(ib, v), c = held(ic, v);
      float r;
      switch (op) {
      case CONST: r = k; break;
      case ADD: r = a + b; break;
      case SUB: r = a - b; break;
      case MUL: r = a * b; break;
      case DIV: r = a / b; break;
      case MAX: r = a > b ? a : b; break;
      case MIN: r = a < b ? a : b; break;
      case LESS: r = a < b; break;
      case EQUAL: r = a == b; break;
      case SELECT: r = c != 0.f ? a : b; break;
      case MULK: r = a * k; break;
      case ADDK: r = a + k; break;
      case KSUB: r = k - a; break;
      case KDIV: r = k / a; break;
      case FMA: r = fmaf(a, b, c); break;
      case FMAK: r = fmaf(a, k, c); break;
      case FNMA: r = fmaf(-a, b, c); break;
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

template <int T, int V, int SHAPE> void launch_with(const Card &q, cudaStream_t stream) {
  const unsigned blocks = unsigned((q.voxels + T * V - 1) / (T * V));
  k_formula<T, V, SHAPE><<<blocks, T, sizeof(float) * (T * V * q.registers + (SHAPE == NONE ? 0 : STAGE)),
                            stream>>>(q);
}

/// As many threads as have room; false where not even 32 have, or 8 with a table, whose
/// rows take the most time and are read by all threads at once.
template <int SHAPE> bool launched(const Card &q, cudaStream_t stream) {
  const int fit = (TILE / 4 - (SHAPE == NONE ? 0 : STAGE)) / q.registers;
  if (SHAPE != NONE && fit >= 128)
    launch_with<64, 2, SHAPE>(q, stream);
  else if (fit >= 128)
    launch_with<128, 1, SHAPE>(q, stream);
  else if (fit >= 64)
    launch_with<64, 1, SHAPE>(q, stream);
  else if (fit >= 32)
    launch_with<32, 1, SHAPE>(q, stream);
  else if (SHAPE != NONE && fit >= 16)
    launch_with<16, 1, SHAPE>(q, stream);
  else if (SHAPE != NONE && fit >= 8)
    launch_with<8, 1, SHAPE>(q, stream);
  else
    return false;
  return true;
}

/// The kernels for signals of K numbers or more; false where K has none.
template <int K> bool launched_signals(const Card &q, const Table &t, cudaStream_t stream) {
  if constexpr (K > WRITTEN) {
    return false;
  } else {
    const Cones c(t);
    if (c.K != K)
      return launched_signals<K + 1>(q, t, stream);
    const int fit = (TILE / 4 - STAGE) / q.registers;
    const auto run = [&](auto shape) {
      constexpr int SHAPE = decltype(shape)::value;
      if (all_of_them(t, c)) { // which more voxels of a thread share
        if (fit >= 512)
          launch_with<128, 4, of_signals(K, SHAPE, true)>(q, stream);
        else if (fit >= 256)
          launch_with<64, 4, of_signals(K, SHAPE, true)>(q, stream);
        else if (fit >= 128)
          launch_with<64, 2, of_signals(K, SHAPE, true)>(q, stream);
        return fit >= 128;
      }
      if (fit >= 128)
        launch_with<128, 1, of_signals(K, SHAPE, false)>(q, stream);
      return fit >= 128;
    };
    return t.shape == NEAREST          ? run(std::integral_constant<int, NEAREST>())
           : t.shape == NEAREST_PAIRED ? run(std::integral_constant<int, NEAREST_PAIRED>())
                                       : run(std::integral_constant<int, NEAREST_COMPLEX>());
  }
}

} // namespace

extern "C" {

/// Registers of the longest program that a card takes, with a table or without.
__attribute__((visibility("default"))) int64_t mrlang_cuda_formula_most(int64_t tables) {
  return tables ? (TILE / 4 - STAGE) / 8 : TILE / 4 / 32;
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
  // Memory of the host that is not pinned is read before the copy returns.
  std::vector<char> table(all);
  std::memcpy(table.data(), steps, first);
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
  cudaMemcpyAsync(held, table.data(), all, cudaMemcpyHostToDevice, stream);
  Card q;
  q.steps = static_cast<const Words *>(held);
  q.places = reinterpret_cast<const Place *>(static_cast<const char *>(held) + first);
  q.tables = reinterpret_cast<const Table *>(static_cast<const char *>(held) + last);
  q.voxels = 1, q.count = int(sizes[0]);
  q.registers = int(sizes[2]) > 0 ? int(sizes[2]) : 1;
  for (int k = 0; k < 4; ++k)
    q.voxels *= q.n[k] = t.n[k];
  bool fits = false;
  int shape = sizes[3] ? int(TAKEN) : NONE; // which all kernels with tables have
  const Table *signals = nullptr;
  for (int64_t i = 0; i < sizes[3]; ++i) {
    const int one = t.tables[i].shape;
    if (one == TAKEN)
      continue;
    signals = one >= NEAREST && shape == TAKEN ? &t.tables[i] : nullptr;
    shape = shape == TAKEN || (shape == one && one < NEAREST) ? one : SEVERAL;
  }
  if (signals)
    fits = launched_signals<1>(q, *signals, stream);
  if (!fits)
    switch (shape) {
    case NONE: fits = launched<NONE>(q, stream); break;
    case TAKEN: fits = launched<TAKEN>(q, stream); break;
    case COSINE: fits = launched<COSINE>(q, stream); break;
    case HYPERBOLIC: fits = launched<HYPERBOLIC>(q, stream); break;
    case EXPONENTIAL: fits = launched<EXPONENTIAL>(q, stream); break;
    case POSITIVE: fits = launched<POSITIVE>(q, stream); break;
    default: fits = launched<SEVERAL>(q, stream);
    }
  if (!fits)
    return 1;
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
}
