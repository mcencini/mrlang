// The solvers of ../solvers.h on NVIDIA cards, in the CUDA context of
// the calling thread (PyTorch's) and on the caller's stream.
//
// A scalar lives on the card as the partial sums of at most PARTS thread
// blocks.  The pass that needs it adds them up, so a scalar costs neither a
// launch nor a transfer of its own, and the split of a sum is fixed by the
// size alone: the same input gives the same bits.

#include <cuda_runtime.h>

#ifndef MRLANG_REAL
#define MRLANG_SINGLE // what there is in single precision only is in this library
#endif

#include <algorithm>
#include <numeric>

#include "../adam.h"
#include "../common/joint.h"
#include "../common/symbol.h"
#include "../layers.h"
#include "../lbfgs.h"
#include "../least_squares.h"
#include "../small.h"
#include "../smooth.h"
#include "../varpro.h"
#include "lines/turned.cuh"
#include "solver_order.cuh"
#include "swept.cuh"

using namespace mrlang_solvers;

namespace {

constexpr int WIDTH = 256; // threads per block
constexpr int PARTS = 256; // thread blocks, at most

int grid(int64_t n) {
  int64_t g = (n + WIDTH - 1) / WIDTH;
  return g < 1 ? 1 : g < PARTS ? static_cast<int>(g) : PARTS;
}

/// The value of a scalar, for every thread of the block.
__device__ double value(const double *parts, double *shared, int count) {
  shared[threadIdx.x] = threadIdx.x < count ? parts[threadIdx.x] : 0.0;
  for (int half = WIDTH / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half)
      shared[threadIdx.x] += shared[threadIdx.x + half];
  }
  __syncthreads();
  double v = shared[0];
  __syncthreads();
  return v;
}

/// The block's part of a sum.
__device__ void keep(double *parts, double *shared, double mine) {
  shared[threadIdx.x] = mine;
  for (int half = WIDTH / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half)
      shared[threadIdx.x] += shared[threadIdx.x + half];
  }
  if (threadIdx.x == 0)
    parts[blockIdx.x] = shared[0];
}

#define EACH(i, n)                                                                                 \
  for (int64_t i = threadIdx.x + int64_t(WIDTH) * blockIdx.x; i < n;                               \
       i += int64_t(WIDTH) * gridDim.x)

template <int N> struct Slots {
  int at[N + 1]; // one more, so that none is an array too
};

/// Any pass.  The sums are in double.
template <class P>
__global__ void k_pass(P pass, int64_t n, double *scalars, Slots<P::In> in, Slots<P::Out> out,
                       bool add) {
  __shared__ double shared[P::In + P::Out > 0 ? WIDTH : 1];
  if constexpr (P::In > 0 || TakesWhole<P>::value) {
    const int parts = TakesWhole<P>::value ? PARTS : gridDim.x;
    double values[P::In + 1];
    for (int k = 0; k < P::In; ++k)
      values[k] = value(scalars + in.at[k] * PARTS, shared, parts);
    pass.prepare(values);
  }
  double s[P::Out + 1] = {};
  EACH(i, n) pass(i, s);
  for (int k = 0; k < P::Out; ++k) {
    double *parts = scalars + out.at[k] * PARTS;
    const double before = add && threadIdx.x == 0 ? parts[blockIdx.x] : 0.0;
    __syncthreads();
    keep(parts, shared, s[k] + before);
    __syncthreads();
  }
}

/// A pass without sums.
template <class P> void every(const P &pass, int64_t n, cudaStream_t stream) {
  static_assert(P::In == 0 && P::Out == 0);
  k_pass<P><<<dim3(unsigned(grid(n))), WIDTH, 0, stream>>>(pass, n, nullptr, {}, {}, false);
}
/// What such a pass is of.
struct Plain {
  static constexpr int In = 0, Out = 0;
};

/// A step on scalars alone, by one block: see Cpu::scalar.
template <class F>
__global__ void k_scalar(F f, const double *scalars, Slots<F::In> in, double *held) {
  __shared__ double shared[WIDTH];
  double values[F::In];
  for (int k = 0; k < F::In; ++k)
    values[k] = value(scalars + in.at[k] * PARTS, shared, PARTS);
  if (threadIdx.x == 0)
    f.on(values, held);
}

#define JOINT(o, l)                                                                                \
  for (int64_t a_ = 0; a_ < (l).joint[0]; ++a_)                                                    \
    for (int64_t b_ = 0, o;                                                                        \
         b_ < (l).joint[1] && (o = a_ * (l).joint_stride[0] + b_ * (l).joint_stride[1], true);     \
         ++b_)

__device__ __forceinline__ int64_t place(const Layout &l, int64_t i) {
  return i / l.kept[1] * l.kept_stride[0] + i % l.kept[1] * l.kept_stride[1];
}

constexpr int64_t CHUNK = 64 * WIDTH; // entries of a group that a block sums

/// Adds a part of a group's sum of squares: that of chunk after chunk of what is joint.
__global__ void k_sums(const cx *z, double *sums, Layout l) {
  __shared__ double shared[WIDTH];
  const int64_t size = l.joint[0] * l.joint[1], chunks = (size + CHUNK - 1) / CHUNK;
  const int64_t all = l.kept[0] * l.kept[1] * chunks;
  for (int64_t c = blockIdx.x; c < all; c += gridDim.x) {
    const int64_t group = c / chunks, from = c % chunks * CHUNK, at = place(l, group);
    const int64_t end = min(from + CHUNK, size);
    double sum = 0;
    for (int64_t j = from + threadIdx.x; j < end; j += WIDTH)
      sum += square<double>(
          z[at + j / l.joint[1] * l.joint_stride[0] + j % l.joint[1] * l.joint_stride[1]]);
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (int half = WIDTH / 2; half > 0; half /= 2) {
      if (threadIdx.x < half)
        shared[threadIdx.x] += shared[threadIdx.x + half];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      atomicAdd(sums + group, shared[0]);
    __syncthreads();
  }
}

/// The same for groups of a few entries, a thread for each.
struct FewSums : Plain {
  const cx *z;
  double *sums;
  Layout l;
  __device__ void operator()(int64_t i, double *) const {
    const int64_t at = place(l, i);
    double sum = 0;
    JOINT(o, l) sum += square<double>(z[at + o]);
    sums[i] = sum;
  }
};

struct Roots : Plain {
  double *sums;
  __device__ void operator()(int64_t i, double *) const {
    sums[i] = sums[i] > 0 ? sqrt(sums[i]) : 1.0;
  }
};

/// Every group times its number, or over it.
struct ByNorms : Plain {
  cx *z;
  const double *norms;
  Layout l;
  bool over;
  __device__ void operator()(int64_t i, double *) const {
    const int64_t size = l.joint[0] * l.joint[1], group = i / size, j = i % size;
    const int64_t at =
        place(l, group) + j / l.joint[1] * l.joint_stride[0] + j % l.joint[1] * l.joint_stride[1];
    z[at] = real(over ? 1.0 / norms[group] : norms[group]) * z[at];
  }
};

/// Any step of common/joint.h, a thread for each group.  `parts`: of its gain, if that is asked
/// for.
template <class G, bool Gains> __global__ void k_grouped(G g, Layout l, double *parts) {
  __shared__ double shared[Gains ? WIDTH : 1];
  double sum = 0;
  EACH(i, l.kept[0] * l.kept[1]) {
    const int64_t at = place(l, i);
    cx s = {0, 0};
    JOINT(o, l) s = g.add(s, at + o, g.point[at + o]);
    const cx by = {l.factor(at), G::Two && l.pairs ? l.factor(at, 1) : real(1)};
    if constexpr (Gains)
      sum += g.gain(s, by);
    const cx c = g.settle(s, by);
    JOINT(o, l) g.put(at + o, c, g.point[at + o]);
  }
  if constexpr (Gains)
    keep(parts, shared, sum);
}

/// A pass of common/differences.h, over fewer than 2^32 entries.
template <class P, bool Pairs> __global__ void k_near(P pass, Grid grid, int64_t n, double *parts) {
  __shared__ double shared[P::Out > 0 ? WIDTH : 1];
  double s[P::Out + 1] = {};
  EACH(i, n) {
    Near<P::Rank, Pairs> beside;
    for (int k = 0; k < P::Rank; ++k)
      beside.set(k, uint32_t(i) / uint32_t(grid.stride[k]) % uint32_t(grid.size[k]), grid);
    pass(i, beside, s);
  }
  if (P::Out)
    keep(parts, shared, s[0]);
}

/// out[i] = in[(i - shift) mod shape]
struct Turn : Plain {
  const cx *in;
  cx *out;
  int rank;
  int64_t shape[MAX_RANK], shift[MAX_RANK]; // shifts within 0 .. shape - 1
  int64_t from[MAX_RANK], into[MAX_RANK];   // strides
  __device__ void operator()(int64_t i, double *) const {
    int64_t rest = i, a = 0, b = 0;
    for (int k = rank - 1; k >= 0; --k) {
      const int64_t j = rest % shape[k], o = j - shift[k];
      rest /= shape[k];
      a += (o < 0 ? o + shape[k] : o) * from[k];
      b += j * into[k];
    }
    out[b] = in[a];
  }
};

/// Arrays into half precision (Stored), each what a step makes of entry i in run k: a block of
/// threads takes one run after the other.  The step reads before any unit is written, so it may
/// read what it writes.
template <class P> __global__ void k_runs(P step, int64_t n) {
  static_assert(Stored::RUN == WIDTH);
  constexpr int N = P::Into;
  __shared__ int32_t shared[N][WIDTH];
  const int me = threadIdx.x;
  for (int64_t k = blockIdx.x; k < Stored::runs(n); k += gridDim.x) {
    const int64_t i = k * WIDTH + me;
    Complex<float> a[N] = {};
    if (i < n)
      step(i, k, a);
    MRLANG_UNROLL
    for (int c = 0; c < N; ++c)
      shared[c][me] = size_of(a[c]);
    for (int half = WIDTH / 2; half > 0; half /= 2) {
      __syncthreads();
      if (me < half) {
        MRLANG_UNROLL
        for (int c = 0; c < N; ++c)
          if (shared[c][me + half] > shared[c][me])
            shared[c][me] = shared[c][me + half];
      }
    }
    __syncthreads();
    float unit[N];
    MRLANG_UNROLL
    for (int c = 0; c < N; ++c)
      unit[c] = unit_of(shared[c][0]);
    __syncthreads();
    MRLANG_UNROLL
    for (int c = 0; c < N; ++c) {
      if (me == 0)
        step.to[c].units[k] = unit[c];
      const float per = 1 / unit[c];
      if (i < n)
        step.to[c].p[i] = {step.half(c, per * a[c].x), step.half(c, per * a[c].y)};
    }
  }
}

/// See Cpu::halved: x and its moments m and v.
template <bool Fit> struct AdamHalved {
  static constexpr int Into = 2;
  Stored to[2];
  Complex<float> *x;
  Gradients<float, Fit> slope;
  Moments<float> by;
  Rounding round;
  __device__ void operator()(int64_t i, int64_t k, Complex<float> *made) const {
    const float um = to[0].units[k], uv = to[1].units[k];
    const Half hm = to[0].p[i], hv = to[1].p[i];
    const float olds[2] = {um * widen(hm.x), um * widen(hm.y)};
    const float roots[2] = {uv * widen(hv.x), uv * widen(hv.y)};
    const Complex<float> at = x[i];
    float a[2], r[2], y[2] = {at.x, at.y};
    MRLANG_UNROLL
    for (int c = 0; c < 2; ++c) {
      const float g = slope(2 * i + c, y[c]);
      a[c] = by.first(olds[c], g);
      r[c] = sqrtf(by.second(roots[c] * roots[c], g * g));
      y[c] = by.moved(y[c], a[c], r[c]);
      r[c] = round.root(r[c], 2 * i + c);
    }
    x[i] = {y[0], y[1]};
    made[0] = {a[0], a[1]}, made[1] = {r[0], r[1]};
  }
  static __device__ uint16_t half(int c, float v) { return c ? Rounding::kept(v) : narrow(v); }
};

struct Halve {
  static constexpr int Into = 1;
  Stored to[1];
  const Complex<float> *x;
  __device__ void operator()(int64_t i, int64_t, Complex<float> *made) const { made[0] = x[i]; }
  static __device__ uint16_t half(int, float v) { return narrow(v); }
};

struct Unhalve : Plain {
  Stored from;
  Complex<float> *x;
  __device__ void operator()(int64_t i, double *) const {
    const float unit = from.units[i / Stored::RUN];
    x[i] = {unit * widen(from.p[i].x), unit * widen(from.p[i].y)};
  }
};

/// See Cpu::tied.
template <class T, int C, bool Fit> __global__ void k_tied(Tied<T, C, Fit> p) {
  const Layout &l = p.at;
  const int64_t n = l.kept[0] * l.kept[1];
  EACH(i, n) {
    const int64_t at = place(l, i);
    T sum = 0;
    JOINT(o, l)
    for (int c = 0; c < C; ++c) {
      const int64_t j = (at + o) * C + c;
      const T g = p.slope(j, p.x[j]);
      sum += g * g;
    }
    const T v = p.by.second(p.v[i], sum), root = sqrt(v);
    p.v[i] = v;
    sum = 0;
    JOINT(o, l)
    for (int c = 0; c < C; ++c) {
      const int64_t j = (at + o) * C + c;
      const T m = p.by.first(p.m[j], p.slope(j, p.x[j])), y = p.by.moved(p.x[j], m, root);
      p.m[j] = m, p.x[j] = y;
      sum += y * y;
    }
    const T f = p.within(sum);
    JOINT(o, l)
    for (int c = 0; c < C; ++c)
      p.x[(at + o) * C + c] *= f;
  }
}

/// Transfers of scalars to the host so far: each one makes the card wait.
int64_t reads = 0;

/// A pass over places from one on, which is told how many are before it in its
/// launch.
template <class P> struct From {
  static constexpr int In = 0, Out = P::Out;
  P pass;
  int64_t from;
  __device__ void operator()(int64_t i, double *sums) const { pass(from + i, i, sums); }
};

struct Cuda : Passes<Cuda> {
  double *scalars; // PARTS of each slot
  cudaStream_t stream;

  // A buffer move has no reduction and needs no scalar workspace.
  explicit Cuda(void *q) : scalars(nullptr), stream(static_cast<cudaStream_t>(q)) {}

  Cuda(void *s, void *q) : scalars(static_cast<double *>(s)), stream(static_cast<cudaStream_t>(q)) {
    // Sums over different sizes fill different numbers of parts.
    clear(0, SLOTS);
  }

  // The CPU runs what comes between a few places at a time (cpu/sweep.h).  A
  // card has no cache to gain from that: every pass is a launch at once.
  void together(bool) {}
  void flush() {}
  void shaped(int, const int64_t *) {}
  bool failed = false;
  struct Nothing {
    ~Nothing() {}
  };
  Nothing alone() const { return {}; }
  Nothing trips(const Program &) const { return {}; }
  static constexpr bool Fetches = true;
  static bool joins_leap() { return mrlang_point::trial_on_card(); }
  /// f(a proximal step of one entry), which a kernel is told of as it runs.
  template <class F> static auto with(const mrlang_point::Any<real> &then, F f) { return f(then); }
  // A window of double precision is larger than the memory that a block's threads share.
  static constexpr bool Sweeps = sizeof(real) == 4;
  static bool sweeps(const Grid &grid, int64_t n) {
    return mrlang_swept::fits(grid, n) && mrlang_swept::fills(n);
  }
  template <class P> void sweep(const P &pass, const Grid &grid, int64_t n) {
    mrlang_swept::run(pass, grid, n, stream);
  }
  static constexpr bool joins(const Program &, int32_t, int32_t) { return false; }
  int spread(const Step &, const void *, void *) { return 1; } // the CPU's
  template <class F> int ordered(const Step &s, F run) const {
    return mrlang_order::submit(stream, s.how & DEFAULT_STREAM, run);
  }
  template <class P, class M> bool through(const Program &, int32_t, P, M, int64_t) {
    return false;
  }
  /// A gradient step x + s A x + t b written over x: in the last store of the operator's
  /// kernel where it can, else as the pass behind it.  Of the 40 bytes an entry that the
  /// store and the pass move, 24 are left at most.  With it the proximal step of the sum.
  using Descends = Fused<2, mrlang_point::Any<real>>;
  bool through(const Program &A, int32_t x, Descends pass, const cx *Descends::*, int64_t n) {
    const void *const here = A.buffers[x];
    const int k = pass.rest.in[0] == here ? 0 : 1;
    if (pass.out != here || pass.rest.in[k] != here)
      return false;
    const auto &by = pass.rest;
    void *const made = const_cast<cx *>(pass.made);
    const int did = stepped(A, x, made, by.in[1 - k], by.c[k], pass.c, by.c[1 - k], n, pass.then);
    if (did == PRODUCT)
      run(pass, n, {}, {}, false);
    return did != NOT;
  }
  /// x = of_x x + of_made A x + of_b b by one kernel.  PRODUCT: it left the answer in
  /// `made` instead, and x as it was.  NOT: nothing was done, as A is more than a kernel.
  enum { NOT, PRODUCT, STEPPED };
  int stepped(const Program &A, int32_t x, void *made, const void *b, double of_x, double of_made,
              double of_b, int64_t n, const mrlang_point::Any<real> &then) {
    if (!A.ends || A.count != 1 || A.steps[0].kind != LINES)
      return NOT;
    Step &s = A.steps[0];
    Ends ends = {A.buffers[x], nullptr, 0, 0, 0, 0, b, of_x, of_made, of_b, n, 0, nullptr, 0,
                 then.kind,    then.by, then.high};
    s.args[0] = s.args[1] = reinterpret_cast<int64_t>(A.buffers[x]);
    s.args[s.output_slot] = s.args[s.output_slot + 1] = reinterpret_cast<int64_t>(made);
    const auto &lines = *static_cast<const mrlang_lines_call::Lines *>(s.fn);
    failed |= ordered(s, [&](void *on) {
      return mrlang_lines_call::run(lines, s.args, s.count, on, &ends);
    }) != 0;
    return ends.done || failed ? STEPPED : PRODUCT;
  }

  dim3 blocks(int64_t n) const { return dim3(static_cast<unsigned>(grid(n))); }
  static cx *c(void *p) { return static_cast<cx *>(p); }
  double *at(int slot) const { return scalars + slot * PARTS; }
  /// Where a sum over n entries goes, and in how many parts at most.
  double *parts(int slot, int64_t n, int32_t &count) const {
    count = grid(n);
    return at(slot);
  }

  template <class P>
  void run(P pass, int64_t n, std::array<int, P::In> in, std::array<int, P::Out> out, bool add) {
    Slots<P::In> from = {};
    Slots<P::Out> to = {};
    std::copy(in.begin(), in.end(), from.at);
    std::copy(out.begin(), out.end(), to.at);
    k_pass<P><<<blocks(n), WIDTH, 0, stream>>>(pass, n, scalars, from, to, add);
  }

  // --- many small systems (small.h) ----------------------------------------------------------

  int workers() const { return 0; }
  /// The counts add up over launches of any size, in slots that start at zero.
  template <class P> void places(const P &pass, int64_t from, int64_t to) {
    std::array<int, P::Out> out;
    std::iota(out.begin(), out.end(), int(S0));
    run(From<P>{pass, from}, to - from, {}, out, true);
  }
  void counted(int count, double *to) { read(S0, count, to); }

  // --- Adam (adam.h) -----------------------------------------------------------------------

  template <class P> void numbers(P pass, int64_t n) { run(pass, n, {}, {}, false); }
  template <bool Fit>
  void halved(float *x, void *m, void *v, Gradients<float, Fit> slope, const Moments<float> &by,
              Rounding round, int64_t n) {
    const AdamHalved<Fit> step{
        {Stored(m, n), Stored(v, n)}, reinterpret_cast<Complex<float> *>(x), slope, by, round};
    k_runs<<<blocks(n), WIDTH, 0, stream>>>(step, n);
  }
  template <class T, int C, bool Fit> void tied(const Tied<T, C, Fit> &pass) {
    const Layout &l = pass.at;
    k_tied<T, C, Fit><<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(pass);
  }
  static constexpr bool descends(const Program &, const Unknown &, const Gradients<real, true> &,
                                 const Moments<real> &) {
    return false;
  }

  /// The scalars from `slot` on.  Waits for the card.
  void read(int slot, int count, double *out) {
    double host[SLOTS * PARTS];
    ++reads;
    cudaMemcpyAsync(host, at(slot), count * PARTS * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int k = 0; k < count; ++k)
      out[k] = std::accumulate(host + k * PARTS, host + (k + 1) * PARTS, 0.0);
  }
  void clear(int slot, int count) {
    cudaMemsetAsync(at(slot), 0, count * PARTS * sizeof(double), stream);
  }
  void same(int from, int to) {
    cudaMemcpyAsync(at(to), at(from), PARTS * sizeof(double), cudaMemcpyDeviceToDevice, stream);
  }
  /// See Cpu::held.  Behind the slots.
  double *held() const { return at(SLOTS); }
  void hold(const double *from, int count) {
    cudaMemcpyAsync(held(), from, count * sizeof(double), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream); // `from` may be gone after this
  }
  void look(double *to, int count) {
    ++reads;
    cudaMemcpyAsync(to, held(), count * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
  }
  template <class F> void scalar(F f, std::array<int, F::In> in) {
    Slots<F::In> from = {};
    std::copy(in.begin(), in.end(), from.at);
    k_scalar<F><<<dim3(1), WIDTH, 0, stream>>>(f, scalars, from, held());
  }
  void zero(void *out, int64_t n) { cudaMemsetAsync(out, 0, n * sizeof(cx), stream); }

  void normalize(cx *z, double *norms, const Layout &l) {
    const int64_t n = l.kept[0] * l.kept[1], size = l.joint[0] * l.joint[1];
    if (size <= WIDTH) {
      every(FewSums{{}, z, norms, l}, n, stream);
    } else {
      cudaMemsetAsync(norms, 0, n * sizeof(double), stream);
      const int64_t all = n * ((size + CHUNK - 1) / CHUNK);
      k_sums<<<dim3(unsigned(std::min<int64_t>(all, PARTS))), WIDTH, 0, stream>>>(z, norms, l);
    }
    every(Roots{{}, norms}, n, stream);
    scale(z, norms, l, true);
  }
  void scale(cx *z, const double *norms, const Layout &l, bool over) {
    every(ByNorms{{}, z, norms, l, over}, l.kept[0] * l.kept[1] * l.joint[0] * l.joint[1], stream);
  }

  /// See Cpu::grouped.
  template <bool Gains = false, class G>
  void grouped(const G &g, const Layout &l, double *parts = nullptr) {
    k_grouped<G, Gains><<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(g, l, parts);
  }
  void shrink(void *z_, double t, const Layout &l, bool ball = false) {
    using namespace mrlang_joint;
    auto *const z = static_cast<cx *>(z_);
    const Entry<cx *> w{z};
    if (ball)
      grouped(shrinking(w, Taken{z}, t), l);
    else
      grouped(shrinking(w, Left{z}, t), l);
  }
  template <class W> void shrink(W w, void *z_, void *u_, double t, const Layout &l) {
    using namespace mrlang_joint;
    cx *const z = static_cast<cx *>(z_), *const u = static_cast<cx *>(u_);
    auto put = [&](auto f) {
      const Noted<W> noted{w, u ? u : z};
      if (l.pairs)
        grouped(shrinking_pairs(noted, f, t), l);
      else
        grouped(shrinking(noted, f, t), l);
    };
    if (u)
      put(Apart{z, u});
    else
      put(Left{z});
  }
  template <class W, class F> void shrunk(W w, double t, const Layout &l, F f) {
    using namespace mrlang_joint;
    grouped(shrinking(Entry<W>{w}, Told<F>{f}, t), l);
  }
  template <class W, class F> void shrunk_pairs(W w, double t, const Layout &l, F f) {
    using namespace mrlang_joint;
    grouped(shrinking_pairs(Entry<W>{w}, Told<F>{f}, t), l);
  }
  template <class W, class P, class F>
  void leaning(W w, P p, double t, bool after, const Layout &l, F f) {
    using namespace mrlang_joint;
    grouped(mrlang_joint::leaning(p, Entry<W>{w}, Told<F>{f}, t, after ? t : 0, false), l);
  }
  template <class P> void near(P pass, const Grid &grid, int64_t n, int slot) {
    double *parts = P::Out ? at(slot) : nullptr;
    if constexpr (TakesPairs<P>::value)
      if (grid.pairs) {
        k_near<P, true><<<blocks(n), WIDTH, 0, stream>>>(pass, grid, n, parts);
        return;
      }
    k_near<P, false><<<blocks(n), WIDTH, 0, stream>>>(pass, grid, n, parts);
  }
  template <class P>
  void tangent(void *z_, P point, double t, double lift, const Layout &l, int slot,
               bool rest = false) {
    using namespace mrlang_joint;
    auto *const z = static_cast<cx *>(z_);
    const auto step = mrlang_joint::leaning(point, Entry<cx *>{z}, Leant{z}, t, lift, rest);
    if (slot < 0)
      return grouped(step, l);
    clear(slot, 1); // a sum over another size may have filled more parts
    grouped<true>(step, l, at(slot));
  }
  int low_rank(void *f, void *z, int rank, const int64_t *table, double t, void *room) {
    using Fn = const char *(*)(void *, int, const int64_t *, float, void *, void *);
    return reinterpret_cast<Fn>(f)(z, rank, table, float(t), room, stream) != nullptr;
  }
  int low_rank_back(void *f, void *point, int rank, const int64_t *table, double t, void *z,
                    void *room, int slot) {
    using Fn = const char *(*)(void *, int, const int64_t *, float, void *, double *, void *,
                               void *);
    if (slot >= 0) // it adds to what is there
      clear(slot, 1);
    return reinterpret_cast<Fn>(f)(point, rank, table, float(t), z, slot < 0 ? nullptr : at(slot),
                                   room, stream) != nullptr;
  }
  int wavelet(void *f, void *c, int rank, const int64_t *stride, const void *steps, int64_t count,
              const float *filters, int taps, int mode) {
    using Fn = const char *(*)(void *, int, const int64_t *, const void *, int64_t, const float *,
                               int, int, void *);
    return reinterpret_cast<Fn>(f)(c, rank, stride, steps, count, filters, taps, mode, stream) !=
           nullptr;
  }
  /// See mrlang_cuda_wavelet_levels.  2: not done.
  int levels(const Prox &g, void *a, void *c, const int64_t *shift, double t, bool there,
             bool again, void *room = nullptr) {
    if (!g.levels)
      return 2;
    using Fn = int (*)(void *, void *, int, const int64_t *, const int64_t *, const int64_t *,
                       const void *, int64_t, const float *, int, const int32_t *, float, int, int,
                       void *, void *);
    return reinterpret_cast<Fn>(g.levels)(a, c, g.rank, g.shape, g.whole, shift, g.steps, g.count,
                                          g.filters, g.taps, g.modes, float(t), there, again,
                                          room, stream);
  }
  /// out = in, arrays of one shape and strides of their own.
  void carry(const cx *in, const int64_t *from, void *out, const int64_t *into,
             const int64_t *shape) {
    if (mrlang_turned::turned(in, from, static_cast<cx *>(out), into, shape, stream))
      return;
    const int64_t none[4] = {};
    roll(in, from, out, into, 4, shape, none, 1);
  }
  void roll(const void *in, const int64_t *from, void *out, const int64_t *into, int rank,
            const int64_t *shape, const int64_t *shift, int sign) {
    Turn r;
    r.in = static_cast<const cx *>(in), r.out = static_cast<cx *>(out), r.rank = rank;
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) {
      r.shape[k] = shape[k];
      r.shift[k] = ((sign * shift[k]) % shape[k] + shape[k]) % shape[k];
      r.from[k] = from[k];
      r.into[k] = into[k];
      n *= shape[k];
    }
    every(r, n, stream);
  }
};

template <class T> T checked(T done) { return cudaGetLastError() == cudaSuccess ? done : T(-2); }

} // namespace

// `scalars`: room for mrlang_cuda_solver_scalars() doubles on the card.
#define EXPORT extern "C" __attribute__((visibility("default")))

EXPORT void mrlang_cuda_adam(void *x, void *m, void *v, const void *g, const void *w, int64_t n,
                             int wide, double beta1, double beta2, double step, double eps,
                             int64_t t, void *, void *stream) {
  const dim3 blocks(static_cast<unsigned>(grid(n)));
  auto *const q = static_cast<cudaStream_t>(stream);
  auto go = [&](auto one) {
    using T = decltype(one);
    auto *const gradient = static_cast<const T *>(g);
    k_pass<Adam<T, false, true>><<<blocks, WIDTH, 0, q>>>(
        {static_cast<T *>(x), static_cast<T *>(m), static_cast<T *>(v),
         Gradients<T, false>{gradient, nullptr, 0}, static_cast<const T *>(w),
         moments<T>(beta1, beta2, step, eps, t)},
        n, nullptr, {}, {}, false);
  };
  if (wide)
    go(double(0));
  else
    go(float(0));
}

EXPORT double mrlang_cuda_lanczos(const Program *A, int64_t n, int64_t iters, double most,
                                  void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(lanczos(v, *A, n, iters, most));
}

// out = in for arrays of four axes, with entries of so many bytes, where the fastest axis
// of the one is not that of the other.  0: done; 1: not for this.
EXPORT int mrlang_cuda_turned(const void *in, const int64_t *from, void *out, const int64_t *into,
                              const int64_t *shape, int bytes, void *stream) {
  const auto s = static_cast<cudaStream_t>(stream);
  const bool done =
      bytes == int(sizeof(cx))
          ? mrlang_turned::turned(static_cast<const cx *>(in), from, static_cast<cx *>(out), into,
                                  shape, s)
      : bytes == 4 ? mrlang_turned::turned(static_cast<const uint32_t *>(in), from, static_cast<uint32_t *>(out),
                            into, shape, s)
                   : false;
  return done ? checked(0) : 1;
}

// `items` arrays turned where they lie (turned_within).  0: done; 1: not for this.
EXPORT int mrlang_cuda_turned_within(void *x, int64_t items, const int64_t *from,
                                     const int64_t *into, const int64_t *shape, int bytes,
                                     int back, void *spare, int *state, void *stream) {
  const auto run = [&](auto *of) {
    using T = std::remove_pointer_t<decltype(of)>;
    return mrlang_turned::turned_within(static_cast<T *>(x), items, from, into, shape, back != 0,
                                        static_cast<T *>(spare), state,
                                        static_cast<cudaStream_t>(stream));
  };
  const bool done = bytes == int(sizeof(cx)) ? run((cx *)nullptr)
                    : bytes == 4             ? run((uint32_t *)nullptr)
                                             : false;
  return done ? checked(0) : 1;
}

EXPORT int64_t mrlang_cuda_each(Each *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(each(v, *f));
}

EXPORT int64_t mrlang_cuda_gauss_newton(Newton *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(gauss_newton(v, *f));
}

EXPORT int64_t mrlang_cuda_nmapg(Smooth *f, void **buffers, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(nmapg(v, *f, buffers));
}

EXPORT int64_t mrlang_cuda_downhill(Smooth *f, void **buffers, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(downhill(v, *f, buffers));
}

EXPORT int64_t mrlang_cuda_descent(Descent *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(descent(v, *f));
}

EXPORT int64_t mrlang_cuda_lbfgs(Lbfgs *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(lbfgs(v, *f));
}

EXPORT void mrlang_cuda_halve(const void *in, void *out, int64_t n, void *, void *stream) {
  const Halve step{{Stored(out, n)}, static_cast<const Complex<float> *>(in)};
  k_runs<<<dim3(unsigned(grid(n))), WIDTH, 0, static_cast<cudaStream_t>(stream)>>>(step, n);
}

EXPORT void mrlang_cuda_unhalve(void *in, void *out, int64_t n, void *, void *stream) {
  every(Unhalve{{}, Stored(in, n), static_cast<Complex<float> *>(out)}, n,
        static_cast<cudaStream_t>(stream));
}

/// See mrlang_cpu_solves.
EXPORT void mrlang_cuda_solves(int64_t *out) {
  linear.take(out);
  smooth.take(out + 4);
}

EXPORT int64_t mrlang_cuda_layer(Layer *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(layers(v, *f));
}

#ifdef MRLANG_SINGLE

namespace {

/// A pass of varpro.h, a thread for each voxel.
template <class P> struct EachVoxel : Plain {
  P pass;
  __device__ void operator()(int64_t i, double *) const { pass(mrlang_varpro::One{i}); }
};

struct Voxels {
  cudaStream_t stream;
  template <class P> void voxels(const P &pass, int64_t n) const {
    every(EachVoxel<P>{{}, pass}, n, stream);
  }
};

} // namespace

EXPORT int64_t mrlang_cuda_varpro(mrlang_varpro::Fit *f, void *, void *stream) {
  Voxels v{static_cast<cudaStream_t>(stream)};
  return checked(int64_t(mrlang_varpro::fit(v, *f)));
}

EXPORT int64_t mrlang_cuda_varpro_along(mrlang_varpro::Implicit *f, int back, void *,
                                        void *stream) {
  Voxels v{static_cast<cudaStream_t>(stream)};
  return checked(int64_t(mrlang_varpro::along(v, *f, back)));
}

#endif

/// See `mix`.  1: they moved by less than `tol`.
EXPORT int64_t mrlang_cuda_mix(Mixing *m, void **now, void **before, double tol, void *scalars,
                               void *stream) {
  Cuda v(scalars, stream);
  return checked(int64_t(mix(v, *m, now, before, tol)));
}

/// out = d in, for a `Symbol` d of a kind.
template <int KIND> struct BySymbol : Plain {
  Symbol<real> s;
  const cx *in;
  cx *out;
  __device__ void operator()(int64_t i, double *) const {
    const int64_t n = s.shape[s.rank - 1], row = i / n, j = i - row * n;
    real a, b;
    const real *t = s.row(row, a, b);
    const real d = Symbol<real>::template of<KIND>(a + t[j], b + t[n + j]);
    const cx x = in[i];
    out[i] = {d * x.x, d * x.y};
  }
};


/// Advertise PROX_TENSOR_BOX and TENSOR_BOX to the Python bindings.
EXPORT int64_t mrlang_cuda_tensor_bounds(void) { return sizeof(TensorBounds); }

EXPORT int64_t mrlang_cuda_solver_copy(const cx *in, const cx *, cx *out, cx *,
                                       const SolverCopy *copy, void *queue) {
  Cuda v(queue);
  solver_copy(v, *copy, in, out);
  return checked(int64_t(0));
}

/// A constant shift by the entire axis has no input span. In particular
/// zero times the input would propagate NaNs from samples we must drop.
EXPORT int64_t mrlang_cuda_solver_clear(const cx *, const cx *, cx *out, cx *,
                                       const SolverCopy *copy, void *queue) {
  Cuda v(queue);
  v.zero(out, copy->clear);
  return checked(int64_t(0));
}

/// out = d in, for a `Symbol` d.  Called as a kernel is.
EXPORT int64_t mrlang_cuda_symbol(const cx *in, const cx *, cx *out, cx *, const Symbol<real> *s,
                                  void *queue) {
  int64_t count = 1;
  for (int k = 0; k < s->rank; ++k)
    count *= s->shape[k];
  of_kind(*s, [&](auto kind) {
    every(BySymbol<decltype(kind)::value>{{}, *s, in, out}, count,
          static_cast<cudaStream_t>(queue));
  });
  return cudaSuccess == cudaGetLastError() ? 0 : 2;
}

/// See mrlang_cpu_least_squares.
EXPORT int64_t mrlang_cuda_least_squares(const Program *a, const Program *ah, int64_t n, int64_t m,
                                         int64_t limit, int64_t check, double damp, double tol,
                                         int mr, double *stats, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(least_squares(v, *a, *ah, n, m, limit, check, damp, tol, mr != 0, stats));
}

/// See mrlang_cpu_least_squares_measure.
EXPORT int64_t mrlang_cuda_least_squares_measure(const Program *a, const Program *ah, int64_t n,
                                                 int64_t m, double damp, int end, double *stats,
                                                 void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(measure(v, *a, *ah, n, m, damp, end != 0, stats));
}

/// See mrlang_cpu_least_squares_cg.
EXPORT int64_t mrlang_cuda_least_squares_cg(const Program *normal, int64_t n, int64_t limit,
                                            int64_t check, double lam, double tol, void *scalars,
                                            void *stream) {
  Cuda v(scalars, stream);
  System system{};
  system.normal = normal;
  system.lam = lam;
  return checked(cg(v, system, n, 0, tol, limit, check));
}

#ifdef MRLANG_SINGLE

/// See small.h.
EXPORT int64_t mrlang_cuda_small_room(const mrlang_small::Small *s, int weak, void *scalars,
                                      void *stream) {
  Cuda v(scalars, stream);
  return mrlang_small::room(v, *s, weak);
}

EXPORT int64_t mrlang_cuda_small(const mrlang_small::Small *s, void *room, int weak, double *counts,
                                 void *scalars, void *stream) {
  Cuda v(scalars, stream);
  mrlang_small::solve(v, *s, static_cast<mrlang_small::cz *>(room), weak, counts);
  return checked(0);
}

#endif

EXPORT int64_t mrlang_cuda_solver_orders_driver(void) { return 1; }
EXPORT int64_t mrlang_cuda_solver_scalars(void) { return SLOTS * PARTS + NUMBERS; }

EXPORT int64_t mrlang_cuda_solver_reads(void) { return reads; }
