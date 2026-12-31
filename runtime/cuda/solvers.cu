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
#include "../common/symbol.h"
#include "../layers.h"
#include "../lbfgs.h"
#include "../least_squares.h"
#include "../small.h"
#include "../smooth.h"
#include "../varpro.h"
#include "lines/turned.cuh"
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
__global__ void k_few_sums(const cx *z, double *sums, Layout l) {
  EACH(i, l.kept[0] * l.kept[1]) {
    const int64_t at = place(l, i);
    double sum = 0;
    JOINT(o, l) sum += square<double>(z[at + o]);
    sums[i] = sum;
  }
}

__global__ void k_roots(double *sums, int64_t n) {
  EACH(i, n) sums[i] = sums[i] > 0 ? sqrt(sums[i]) : 1.0;
}

__global__ void k_scale(cx *z, const double *norms, Layout l, bool over) {
  const int64_t size = l.joint[0] * l.joint[1];
  EACH(i, l.kept[0] * l.kept[1] * size) {
    const int64_t group = i / size, j = i % size;
    const int64_t at =
        place(l, group) + j / l.joint[1] * l.joint_stride[0] + j % l.joint[1] * l.joint_stride[1];
    z[at] = real(over ? 1.0 / norms[group] : norms[group]) * z[at];
  }
}

/// c = t / max(|w|, t): shrinking w by t leaves (1 - c) w.
/// The entries are those at `at`, where the threshold may be a part of t.
MRLANG_HD real factor(real m, real t, const Layout &l, int64_t at, int part = 0) {
  if (l.where) {
    t *= l.factor(at, part);
    return t > 0 ? t / fmax(sqrt(m), t) : real(0);
  }
  return t / fmax(sqrt(m), t);
}
MRLANG_HD cx factor(cx m, real t, const Layout &l, int64_t at) {
  return {factor(m.x, t, l, at, 0), factor(m.y, t, l, at, 1)};
}

/// `ball`: c w, what that takes away.
__global__ void k_shrink(cx *z, real t, Layout l, bool ball) {
  const int64_t n = l.kept[0] * l.kept[1];
  EACH(i, n) {
    const int64_t at = place(l, i);
    real m = 0;
    JOINT(o, l) m += square<real>(z[at + o]);
    const real c = factor(m, t, l, at);
    JOINT(o, l) z[at + o] = (ball ? c : 1 - c) * z[at + o];
  }
}

/// The square of an entry, and what a shrinkage by t makes of a sum of them: with pairs
/// of real numbers, each number's.
template <bool Pairs> MRLANG_HD auto squared(cx a) {
  if constexpr (Pairs)
    return each_by(a, a);
  else
    return square<real>(a);
}

/// See Cpu::shrink.
template <bool Pairs, class W>
__global__ void k_shrink_split(W w, cx *z, cx *u, real t, Layout l) {
  const int64_t n = l.kept[0] * l.kept[1];
  cx *const to = u ? u : z;
  EACH(i, n) {
    const int64_t at = place(l, i);
    auto m = squared<Pairs>(cx{0, 0});
    JOINT(o, l) {
      const cx a = w(at + o);
      to[at + o] = a;
      m = m + squared<Pairs>(a);
    }
    const auto c = factor(m, t, l, at);
    JOINT(o, l) {
      const cx a = to[at + o];
      z[at + o] = each_by(less(1, 1, c), a);
      if (u)
        u[at + o] = each_by(c, a);
    }
  }
}

/// See Cpu::shrunk.
template <bool Pairs, class F, class W> __global__ void k_shrunk(F f, W w, real t, Layout l) {
  const int64_t n = l.kept[0] * l.kept[1];
  EACH(i, n) {
    const int64_t at = place(l, i);
    auto m = squared<Pairs>(cx{0, 0});
    JOINT(o, l) m = m + squared<Pairs>(w[at + o]);
    const auto c = factor(m, t, l, at);
    JOINT(o, l) f(at + o, c);
  }
}

/// See Cpu::leaning.
template <class F, class W, class P>
__global__ void k_leaning(F f, W w, P p, real t, bool after, Layout l) {
  const int64_t n = l.kept[0] * l.kept[1];
  EACH(i, n) {
    const int64_t at = place(l, i);
    real m = 0, d = 0;
    JOINT(o, l) {
      const cx a = p[at + o];
      m += square<real>(a);
      d += dot<real>(a, w[at + o]);
    }
    const real length = sqrt(m), own = t * l.factor(at), size = after ? length + own : length;
    const bool on = length > 0 && size > own;
    const cx c = {on ? 1 - own / size : real(0), on ? own / size * d / m : real(0)};
    JOINT(o, l) f(at + o, c);
  }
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

/// See Cpu::tangent.  `parts`: the scalar's, or null.
template <class P>
__global__ void k_tangent(cx *z, P p, real t, real lift, Layout l, bool rest,
                          double *parts) {
  __shared__ double shared[WIDTH];
  const int64_t n = l.kept[0] * l.kept[1];
  double sum = 0;
  EACH(i, n) {
    const int64_t at = place(l, i);
    real m = 0, d = 0;
    JOINT(o, l) {
      cx a = p[at + o], b = z[at + o];
      m += a.x * a.x + a.y * a.y;
      d += a.x * b.x + a.y * b.y;
    }
    const real by = l.factor(at), length = sqrt(m);
    const Bend bend(m, d, length, length + by * lift, by * t, rest);
    sum -= bend.on ? by * d / length : real(0);
    JOINT(o, l) z[at + o] = bend(z[at + o], p[at + o]);
  }
  if (parts)
    keep(parts, shared, sum);
}

struct Turn {
  int rank;
  int64_t shape[MAX_RANK], shift[MAX_RANK]; // shifts within 0 .. shape - 1
  int64_t from[MAX_RANK], into[MAX_RANK];   // strides
};

/// out[i] = in[(i - shift) mod shape]
__global__ void k_roll(const cx *in, cx *out, Turn r, int64_t n) {
  EACH(i, n) {
    int64_t rest = i, a = 0, b = 0;
    for (int k = r.rank - 1; k >= 0; --k) {
      const int64_t j = rest % r.shape[k], o = j - r.shift[k];
      rest /= r.shape[k];
      a += (o < 0 ? o + r.shape[k] : o) * r.from[k];
      b += j * r.into[k];
    }
    out[b] = in[a];
  }
}

/// See Cpu::halved: a block of threads takes one run after the other.
template <bool Fit>
__global__ void k_adam_halved(Complex<float> *x, Stored m, Stored v, Gradients<float, Fit> slope,
                              Moments<float> by, Rounding round, int64_t n) {
  static_assert(Stored::RUN == WIDTH);
  __shared__ int32_t shared[2][WIDTH];
  const int me = threadIdx.x;
  for (int64_t k = blockIdx.x; k < Stored::runs(n); k += gridDim.x) {
    const int64_t i = k * WIDTH + me;
    const float um = m.units[k], uv = v.units[k];
    float a[2] = {}, r[2] = {};
    __syncthreads(); // before one of them writes the units
    if (i < n) {
      const Half hm = m.p[i], hv = v.p[i];
      const float olds[2] = {um * widen(hm.x), um * widen(hm.y)};
      const float roots[2] = {uv * widen(hv.x), uv * widen(hv.y)};
      const Complex<float> at = x[i];
      float to[2] = {at.x, at.y};
      for (int c = 0; c < 2; ++c) {
        const float g = slope(2 * i + c, to[c]);
        a[c] = by.first(olds[c], g);
        r[c] = sqrtf(by.second(roots[c] * roots[c], g * g));
        to[c] = by.moved(to[c], a[c], r[c]);
        r[c] = round.root(r[c], 2 * i + c);
      }
      x[i] = {to[0], to[1]};
    }
    shared[0][me] = size_of(Complex<float>{a[0], a[1]});
    shared[1][me] = size_of(Complex<float>{r[0], r[1]});
    for (int half = WIDTH / 2; half > 0; half /= 2) {
      __syncthreads();
      if (me < half)
        for (int c = 0; c < 2; ++c)
          if (shared[c][me + half] > shared[c][me])
            shared[c][me] = shared[c][me + half];
    }
    __syncthreads();
    const float tm = unit_of(shared[0][0]), tv = unit_of(shared[1][0]);
    const float pm = 1 / tm, pv = 1 / tv;
    __syncthreads();
    if (me == 0)
      m.units[k] = tm, v.units[k] = tv;
    if (i < n) {
      m.p[i] = {narrow(pm * a[0]), narrow(pm * a[1])};
      v.p[i] = {Rounding::kept(pv * r[0]), Rounding::kept(pv * r[1])};
    }
  }
}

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
  void *queue() const { return stream; }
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
    failed |= mrlang_lines_call::run(lines, s.args, s.count, stream, &ends) != 0;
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
    k_adam_halved<Fit><<<blocks(n), WIDTH, 0, stream>>>(
        reinterpret_cast<Complex<float> *>(x), Stored(m, n), Stored(v, n), slope, by, round, n);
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
      k_few_sums<<<blocks(n), WIDTH, 0, stream>>>(z, norms, l);
    } else {
      cudaMemsetAsync(norms, 0, n * sizeof(double), stream);
      const int64_t all = n * ((size + CHUNK - 1) / CHUNK);
      k_sums<<<dim3(unsigned(std::min<int64_t>(all, PARTS))), WIDTH, 0, stream>>>(z, norms, l);
    }
    k_roots<<<blocks(n), WIDTH, 0, stream>>>(norms, n);
    scale(z, norms, l, true);
  }
  void scale(cx *z, const double *norms, const Layout &l, bool over) {
    k_scale<<<blocks(l.kept[0] * l.kept[1] * l.joint[0] * l.joint[1]), WIDTH, 0, stream>>>(
        z, norms, l, over);
  }

  void shrink(void *z, double t, const Layout &l, bool ball = false) {
    k_shrink<<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(static_cast<cx *>(z), real(t), l,
                                                                ball);
  }
  template <class W> void shrink(W w, void *z, void *u, double t, const Layout &l) {
    const int64_t n = l.kept[0] * l.kept[1];
    if (l.pairs)
      k_shrink_split<true, W><<<blocks(n), WIDTH, 0, stream>>>(w, c(z), c(u), real(t), l);
    else
      k_shrink_split<false, W><<<blocks(n), WIDTH, 0, stream>>>(w, c(z), c(u), real(t), l);
  }
  template <class W, class F> void shrunk(W w, double t, const Layout &l, F f) {
    k_shrunk<false, F, W><<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(f, w, real(t), l);
  }
  template <class W, class F> void shrunk_pairs(W w, double t, const Layout &l, F f) {
    k_shrunk<true, F, W>
        <<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(f, w, real(t), l);
  }
  template <class W, class P, class F>
  void leaning(W w, P p, double t, bool after, const Layout &l, F f) {
    k_leaning<<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(f, w, p, real(t), after, l);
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
  void tangent(void *z, P point, double t, double lift, const Layout &l, int slot,
               bool rest = false) {
    if (slot >= 0) // a sum over another size may have filled more parts
      clear(slot, 1);
    k_tangent<<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(
        c(z), point, real(t), real(lift), l, rest, slot < 0 ? nullptr : at(slot));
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
    r.rank = rank;
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) {
      r.shape[k] = shape[k];
      r.shift[k] = ((sign * shift[k]) % shape[k] + shape[k]) % shape[k];
      r.from[k] = from[k];
      r.into[k] = into[k];
      n *= shape[k];
    }
    k_roll<<<blocks(n), WIDTH, 0, stream>>>(static_cast<const cx *>(in), static_cast<cx *>(out), r,
                                            n);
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

/// See Stored: a block of threads takes one run after the other.
__global__ void k_halve(const Complex<float> *x, Stored to, int64_t n) {
  __shared__ int32_t shared[WIDTH];
  for (int64_t k = blockIdx.x; k < Stored::runs(n); k += gridDim.x) {
    const int64_t i = k * WIDTH + threadIdx.x;
    const Complex<float> a = i < n ? x[i] : Complex<float>{0, 0};
    shared[threadIdx.x] = size_of(a);
    for (int half = WIDTH / 2; half > 0; half /= 2) {
      __syncthreads();
      if (threadIdx.x < half && shared[threadIdx.x + half] > shared[threadIdx.x])
        shared[threadIdx.x] = shared[threadIdx.x + half];
    }
    __syncthreads();
    const float unit = unit_of(shared[0]), per = 1 / unit;
    __syncthreads();
    if (threadIdx.x == 0)
      to.units[k] = unit;
    if (i < n)
      to.p[i] = {narrow(per * a.x), narrow(per * a.y)};
  }
}

__global__ void k_unhalve(Stored from, Complex<float> *x, int64_t n) {
  EACH(i, n) {
    const float unit = from.units[i / Stored::RUN];
    x[i] = {unit * widen(from.p[i].x), unit * widen(from.p[i].y)};
  }
}

EXPORT void mrlang_cuda_halve(const void *in, void *out, int64_t n, void *, void *stream) {
  static_assert(Stored::RUN == WIDTH);
  k_halve<<<dim3(unsigned(grid(n))), WIDTH, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const Complex<float> *>(in), Stored(out, n), n);
}

EXPORT void mrlang_cuda_unhalve(void *in, void *out, int64_t n, void *, void *stream) {
  k_unhalve<<<dim3(unsigned(grid(n))), WIDTH, 0, static_cast<cudaStream_t>(stream)>>>(
      Stored(in, n), static_cast<Complex<float> *>(out), n);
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

/// See varpro.h.
template <class P> __global__ void k_voxels(P pass, int64_t n) {
  EACH(i, n) pass(mrlang_varpro::One{i});
}

namespace {

struct Voxels {
  cudaStream_t stream;
  template <class P> void voxels(const P &pass, int64_t n) const {
    k_voxels<P><<<dim3(unsigned(grid(n))), WIDTH, 0, stream>>>(pass, n);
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

template <int KIND>
__global__ void k_symbol(Symbol<real> s, int64_t count, const cx *in, cx *out) {
  const int64_t n = s.shape[s.rank - 1];
  EACH(i, count) {
    real a, b;
    const int64_t row = i / n, j = i - row * n;
    const real *t = s.row(row, a, b);
    const real d = Symbol<real>::template of<KIND>(a + t[j], b + t[n + j]);
    const cx x = in[i];
    out[i] = {d * x.x, d * x.y};
  }
}

/// out = d in, for a `Symbol` d.  Called as a kernel is.
EXPORT int64_t mrlang_cuda_symbol(const cx *in, const cx *, cx *out, cx *, const Symbol<real> *s,
                                  void *queue) {
  int64_t count = 1;
  for (int k = 0; k < s->rank; ++k)
    count *= s->shape[k];
  of_kind(*s, [&](auto kind) {
    k_symbol<decltype(kind)::value>
        <<<dim3(unsigned(grid(count))), WIDTH, 0, static_cast<cudaStream_t>(queue)>>>(*s, count, in,
                                                                                      out);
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

EXPORT int64_t mrlang_cuda_solver_scalars(void) { return SLOTS * PARTS + NUMBERS; }

EXPORT int64_t mrlang_cuda_solver_reads(void) { return reads; }
