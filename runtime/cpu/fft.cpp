// CPU FFT kernels of the mrlang runtime.
//
// The transforms are computed by the library chosen when mrlang loads
// (src/mrlang/_fft.py): on Intel processors oneMKL through DFTI (PyTorch's own
// copy on x86-64 Linux), elsewhere DUCC0, compiled in (BSD-3-Clause,
// third_party/ducc0), whose kernels are vectorized for SSE, AVX and NEON.  The
// user can name Apple's Accelerate, or any library with FFTW's interface (Arm
// Performance Libraries, AMD's AOCL, FFTW).  Nothing is linked: the host
// hands over the entry points.
//
// Adapted from bartorch, src/csrc/substitute/fft.cpp: the DFTI table, one
// loop axis given to DFTI and the others walked here, committed descriptors
// kept, and every library held to one thread.  The difference is that the
// work is split over the host's thread pool here (mrlang_parallel_items), and
// that DUCC0 answers what a library will not take.

#include "ducc0/fft/fftnd_impl.h"

#include "mrlang_runtime.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

// DUCC0's own thread pool stays out: every call here is one thread's share of
// a region of the host's pool.  Its threading.cc is replaced by "run it on this
// thread"; its locks, which guard its tables, are the real ones.
namespace ducc0 {
namespace detail_threading {
namespace {
struct OneThread : Scheduler {
  Range left;
  explicit OneThread(size_t n) : left(0, n) {}
  size_t num_threads() const override { return 1; }
  size_t thread_num() const override { return 0; }
  Range getNext() override {
    Range all = left;
    left.lo = left.hi;
    return all;
  }
};
} // namespace
size_t adjust_nthreads(size_t) { return 1; }
void execStatic(size_t count, size_t, size_t, std::function<void(Scheduler &)> body) {
  OneThread one(count);
  body(one);
}
void execParallel(size_t, std::function<void(Scheduler &)> body) {
  OneThread one(1);
  body(one);
}
} // namespace detail_threading
} // namespace ducc0

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace {

std::atomic<uint64_t> g_calls{0}, g_unfolded{0}, g_builtin{0};

// ---------------------------------------------------------------- libraries

enum Library { BUILTIN = 0, DFTI = 1, FFTW = 2, ACCELERATE = 3 };
std::atomic<int> g_library{BUILTIN};

/// One loop: how often, and how far apart in elements.
struct Loop {
  ptrdiff_t n, stride;
};

/// What one call of a library computes, in place: a transform over `dims`
/// (slowest first), repeated along `batch`.
struct Leaf {
  std::vector<Loop> dims;
  Loop batch{1, 0};
  bool forward = true;
  double scale = 1.0;
  bool builtin = false; // DUCC0's, whichever library was chosen
};

bool operator==(const Loop &a, const Loop &b) { return a.n == b.n && a.stride == b.stride; }
bool operator==(const Leaf &a, const Leaf &b) {
  return a.dims == b.dims && a.batch == b.batch && a.forward == b.forward && a.scale == b.scale &&
         a.builtin == b.builtin;
}

/// A leaf made ready.  run() is called from several threads at once.
struct Plan {
  virtual ~Plan() = default;
  virtual void run(void *data) const = 0;
};

// oneMKL.  MKL_LONG is `long` in the LP64 interface: 64 bits on Linux and
// macOS, 32 on Windows, so what does not fit goes to DUCC0.
using MklLong = long;
struct {
  MklLong (*create_s)(void **, int, MklLong, MklLong *);
  MklLong (*create_d)(void **, int, MklLong, MklLong *);
  MklLong (*set)(void *, int, ...);
  MklLong (*commit)(void *);
  MklLong (*forward)(void *, void *, ...);
  MklLong (*backward)(void *, void *, ...);
  MklLong (*release)(void **);
} g_dfti;
enum {
  DFTI_FORWARD_SCALE = 4,
  DFTI_BACKWARD_SCALE = 5,
  DFTI_NUMBER_OF_TRANSFORMS = 7,
  DFTI_INPUT_STRIDES = 12,
  DFTI_OUTPUT_STRIDES = 13,
  DFTI_INPUT_DISTANCE = 14,
  DFTI_OUTPUT_DISTANCE = 15,
  DFTI_THREAD_LIMIT = 27,
  DFTI_COMPLEX = 32,
};

template <typename R> struct DftiPlan : Plan {
  void *descriptor = nullptr;
  bool forward;

  static bool fits(const Loop &l) {
    auto ok = [](ptrdiff_t v) {
      return v >= std::numeric_limits<MklLong>::min() && v <= std::numeric_limits<MklLong>::max();
    };
    return ok(l.n) && ok(l.stride);
  }
  static std::unique_ptr<Plan> make(const Leaf &leaf) {
    std::vector<MklLong> lengths, strides{0};
    for (const Loop &l : leaf.dims) {
      if (!fits(l))
        return nullptr;
      lengths.push_back(MklLong(l.n));
      strides.push_back(MklLong(l.stride));
    }
    if (!fits(leaf.batch))
      return nullptr;
    auto plan = std::make_unique<DftiPlan>();
    plan->forward = leaf.forward;
    void *&d = plan->descriptor;
    auto create = std::is_same<R, float>::value ? g_dfti.create_s : g_dfti.create_d;
    MklLong bad = create(&d, DFTI_COMPLEX, MklLong(lengths.size()), lengths.data());
    if (bad)
      return nullptr;
    bad |= g_dfti.set(d, DFTI_INPUT_STRIDES, strides.data());
    bad |= g_dfti.set(d, DFTI_OUTPUT_STRIDES, strides.data());
    if (leaf.batch.n > 1) {
      bad |= g_dfti.set(d, DFTI_NUMBER_OF_TRANSFORMS, MklLong(leaf.batch.n));
      bad |= g_dfti.set(d, DFTI_INPUT_DISTANCE, MklLong(leaf.batch.stride));
      bad |= g_dfti.set(d, DFTI_OUTPUT_DISTANCE, MklLong(leaf.batch.stride));
    }
    if (leaf.scale != 1.0)
      bad |= g_dfti.set(d, leaf.forward ? DFTI_FORWARD_SCALE : DFTI_BACKWARD_SCALE, leaf.scale);
    // One thread: the parallelism is above this, on the host's pool.
    g_dfti.set(d, DFTI_THREAD_LIMIT, MklLong(1));
    bad |= g_dfti.commit(d);
    if (bad)
      return nullptr;
    return plan;
  }
  ~DftiPlan() override {
    if (descriptor)
      g_dfti.release(&descriptor);
  }
  void run(void *data) const override {
    if (forward)
      g_dfti.forward(descriptor, data);
    else
      g_dfti.backward(descriptor, data);
  }
};

// Any library with FFTW3's interface.
struct FftwDim { // fftw_iodim64
  ptrdiff_t n, is, os;
};
struct FftwTable {
  void *(*plan)(int, const FftwDim *, int, const FftwDim *, void *, void *, int, unsigned);
  void (*execute)(void *, void *, void *);
  void (*destroy)(void *);
} g_fftw[2]; // single, double
std::mutex g_fftw_planner; // FFTW's planner is not thread safe

template <typename R> struct FftwPlan : Plan {
  void *plan = nullptr;
  Leaf leaf;
  static const FftwTable &table() { return g_fftw[std::is_same<R, float>::value ? 0 : 1]; }

  static std::unique_ptr<Plan> make(const Leaf &leaf) {
    std::vector<FftwDim> dims;
    for (const Loop &l : leaf.dims)
      dims.push_back({l.n, l.stride, l.stride});
    FftwDim batch{leaf.batch.n, leaf.batch.stride, leaf.batch.stride};
    auto p = std::make_unique<FftwPlan>();
    p->leaf = leaf;
    std::complex<R> dummy[2];
    const unsigned estimate = 1u << 6, unaligned = 1u << 1; // reads no data
    std::lock_guard<std::mutex> guard(g_fftw_planner);
    p->plan = table().plan(int(dims.size()), dims.data(), leaf.batch.n > 1 ? 1 : 0, &batch, dummy,
                           dummy, leaf.forward ? -1 : 1, estimate | unaligned);
    if (!p->plan)
      return nullptr;
    return p;
  }
  ~FftwPlan() override {
    std::lock_guard<std::mutex> guard(g_fftw_planner);
    if (plan)
      table().destroy(plan);
  }
  void run(void *data) const override {
    table().execute(plan, data, data);
    if (leaf.scale != 1.0)
      scale(static_cast<std::complex<R> *>(data), 0);
  }
  void scale(std::complex<R> *data, size_t level) const {
    const Loop &l = level < leaf.dims.size() ? leaf.dims[level] : leaf.batch;
    for (ptrdiff_t i = 0; i < l.n; ++i)
      if (level < leaf.dims.size())
        scale(data + i * l.stride, level + 1);
      else
        data[i * l.stride] *= R(leaf.scale);
  }
};

// Accelerate: single lines of interleaved complex data (macOS 12), of
// lengths 2^k, 3 2^k, 5 2^k and 15 2^k; the rest is DUCC0's.
struct AccelerateTable {
  void *(*create)(void *, unsigned long, int, int);
  void (*execute)(const void *, const void *, void *);
  void (*destroy)(void *);
} g_accelerate[2]; // single, double

template <typename R> struct AcceleratePlan : Plan {
  Leaf leaf;
  std::vector<void *> setups; // one per axis
  static const AccelerateTable &table() {
    return g_accelerate[std::is_same<R, float>::value ? 0 : 1];
  }

  static std::unique_ptr<Plan> make(const Leaf &leaf) {
    auto p = std::make_unique<AcceleratePlan>();
    p->leaf = leaf;
    for (const Loop &l : leaf.dims) {
      void *setup = table().create(nullptr, (unsigned long)(l.n), leaf.forward ? 1 : -1, 0);
      if (!setup)
        return nullptr;
      p->setups.push_back(setup);
    }
    return p;
  }
  ~AcceleratePlan() override {
    for (void *setup : setups)
      table().destroy(setup);
  }
  void run(void *data) const override {
    std::vector<Loop> loops(leaf.dims);
    loops.push_back(leaf.batch);
    ptrdiff_t longest = 1;
    for (const Loop &l : leaf.dims)
      longest = std::max(longest, l.n);
    // Lines are gathered WIDTH at a time, so that a pass over columns reads
    // whole cache lines.
    std::vector<std::complex<R>> work(size_t(2 * WIDTH * longest));
    for (size_t axis = leaf.dims.size(); axis-- > 0;) {
      std::vector<Loop> rest;
      for (size_t d = 0; d < loops.size(); ++d)
        if (d != axis && loops[d].n > 1)
          rest.push_back(loops[d]);
      // The closest neighbours innermost.
      std::sort(rest.begin(), rest.end(), [](const Loop &a, const Loop &b) {
        return std::abs(a.stride) > std::abs(b.stride);
      });
      if (rest.empty())
        rest.push_back({1, 0});
      walk(static_cast<std::complex<R> *>(data), rest, 0, loops[axis], setups[axis],
           axis == 0 ? R(leaf.scale) : R(1), work.data());
    }
  }

private:
  static constexpr ptrdiff_t WIDTH = 8;
  static void walk(std::complex<R> *data, const std::vector<Loop> &rest, size_t level,
                   const Loop &line, void *setup, R scale, std::complex<R> *work) {
    const Loop &l = rest[level];
    if (level + 1 < rest.size()) {
      for (ptrdiff_t i = 0; i < l.n; ++i)
        walk(data + i * l.stride, rest, level + 1, line, setup, scale, work);
      return;
    }
    std::complex<R> *out = work + WIDTH * line.n;
    for (ptrdiff_t i = 0; i < l.n; i += WIDTH) {
      ptrdiff_t w = std::min(WIDTH, l.n - i);
      std::complex<R> *p = data + i * l.stride;
      if (line.stride == 1) {
        for (ptrdiff_t c = 0; c < w; ++c)
          table().execute(setup, p + c * l.stride, out + c * line.n);
      } else {
        for (ptrdiff_t j = 0; j < line.n; ++j)
          for (ptrdiff_t c = 0; c < w; ++c)
            work[c * line.n + j] = p[c * l.stride + j * line.stride];
        for (ptrdiff_t c = 0; c < w; ++c)
          table().execute(setup, work + c * line.n, out + c * line.n);
      }
      if (line.stride == 1)
        for (ptrdiff_t c = 0; c < w; ++c)
          for (ptrdiff_t j = 0; j < line.n; ++j)
            p[c * l.stride + j] = out[c * line.n + j] * scale;
      else
        for (ptrdiff_t j = 0; j < line.n; ++j)
          for (ptrdiff_t c = 0; c < w; ++c)
            p[c * l.stride + j * line.stride] = out[c * line.n + j] * scale;
    }
  }
};

// DUCC0, compiled in; plans nothing here and keeps its own tables.
template <typename R> struct BuiltinPlan : Plan {
  ducc0::fmav_info::shape_t shape, axes;
  ducc0::fmav_info::stride_t strides;
  bool forward;
  R scale;
  explicit BuiltinPlan(const Leaf &leaf) : forward(leaf.forward), scale(R(leaf.scale)) {
    shape.push_back(size_t(leaf.batch.n));
    strides.push_back(leaf.batch.stride);
    for (const Loop &l : leaf.dims) {
      axes.push_back(shape.size());
      shape.push_back(size_t(l.n));
      strides.push_back(l.stride);
    }
  }
  void run(void *data) const override {
    ducc0::vfmav<std::complex<R>> a(static_cast<std::complex<R> *>(data), shape, strides);
    ducc0::c2c(a, a, axes, forward, scale, 1);
  }
};

// Lengths with a prime factor that no library has a transform of its own for.

/// The largest factor that goes this way.
constexpr size_t PRIME_MOST = 127;

/// The largest prime factor of a length.
inline size_t largest_factor(size_t n) {
  size_t p = 1;
  for (size_t f = 2; f * f <= n; ++f)
    for (; n % f == 0; n /= f)
      p = f;
  return n > 1 ? n : p;
}

/// Whether a length goes by its prime factors here: 13 is the last one that the libraries
/// have a good kernel for.  EPI has such readouts: 248, 310, 496 and 620 hold 31, 708 holds
/// 59.
inline bool by_prime(ptrdiff_t n) {
  const size_t p = n > 0 ? largest_factor(size_t(n)) : 1;
  return p >= 17 && p <= PRIME_MOST;
}

/// As many lines as a register holds numbers for, side by side, through one pass for every
/// factor of their length (Stockham's order, which leaves the frequencies sorted).  An odd
/// factor r takes the cosines and sines themselves: with the sums and differences of the
/// places j and r - j both are real matrices of half the size, and X[k] and X[r - k] differ
/// by a sign, so that an entry costs (r - 1) / 2 products (as in the generic pass of
/// FFTPACK and DUCC0, `pass_all`).
template <typename R> struct PrimePlan : Plan {
  using C = std::complex<R>;
#if defined(__AVX512F__)
  static constexpr size_t BYTES = 64;
#elif defined(__AVX__)
  static constexpr size_t BYTES = 32;
#else
  static constexpr size_t BYTES = 16;
#endif
  typedef R V __attribute__((vector_size(BYTES)));
  static constexpr size_t LANES = BYTES / sizeof(R), WIDE = LANES / 2, SIDE = 4;

  /// One factor: r places, n / r apart, of a transform of n that `apart` others share.
  struct Pass {
    size_t r, n, apart;
    std::vector<R> cosines, sines; // (r / 2, r / 2), of an odd one
    std::vector<R> turns;          // (n / r, r, 2)
  };

  size_t n;
  Loop line, batch;
  R scale;
  V sign; // of -i, or of i on the way back
  std::vector<Pass> passes;

  explicit PrimePlan(const Leaf &leaf)
      : n(size_t(leaf.dims[0].n)), line(leaf.dims[0]), batch(leaf.batch), scale(R(leaf.scale)) {
    for (size_t i = 0; i < LANES; ++i)
      sign[i] = (i % 2 == 0) == leaf.forward ? R(1) : R(-1);
    std::vector<size_t> factors;
    size_t left = n;
    for (; left % 4 == 0; left /= 4)
      factors.push_back(4);
    for (size_t f = 2; left > 1; ++f)
      for (; left % f == 0; left /= f)
        factors.push_back(f);
    size_t whole = n, apart = 1;
    for (size_t r : factors) { // the largest one last, where nothing is left to turn
      Pass pass{r, whole, apart, {}, {}, {}};
      const size_t half = r / 2;
      for (size_t k = 1; r % 2 && k <= half; ++k)
        for (size_t j = 1; j <= half; ++j) {
          const double a = 2. * M_PI * double(j * k % r) / double(r);
          pass.cosines.push_back(R(std::cos(a)));
          pass.sines.push_back(R(std::sin(a)));
        }
      for (size_t q = 0; q < whole / r; ++q)
        for (size_t k = 0; k < r; ++k) {
          const double a = 2. * M_PI * double(q * k) / double(whole);
          pass.turns.push_back(R(std::cos(a)));
          pass.turns.push_back(R(std::sin(a)));
        }
      passes.push_back(std::move(pass));
      whole /= r;
      apart *= r;
    }
  }

  /// The numbers of every pair the other way round.
  template <size_t... I> static V swapped(V a, std::index_sequence<I...>) {
    return __builtin_shufflevector(a, a, (I ^ 1)...);
  }
  /// a times -i, or i on the way back.
  V quarter(V a) const { return swapped(a, std::make_index_sequence<LANES>()) * sign; }

  /// K frequencies of an odd factor and their mirrors, from the sums x and differences y.
  template <size_t K>
  static void some(const Pass &pass, V first, const V *x, const V *y, size_t from, V *out) {
    const size_t half = pass.r / 2;
    const R *c = pass.cosines.data() + from * half, *s = pass.sines.data() + from * half;
    V a[K], b[K];
    for (size_t k = 0; k < K; ++k)
      a[k] = first, b[k] = V{};
    for (size_t j = 0; j < half; ++j)
      for (size_t k = 0; k < K; ++k) {
        a[k] += c[k * half + j] * x[j];
        b[k] += s[k * half + j] * y[j];
      }
    for (size_t k = 0; k < K; ++k) {
      out[from + k + 1] = a[k] + b[k];
      out[pass.r - 1 - from - k] = a[k] - b[k];
    }
  }

  void transform(const Pass &pass, const V *in, size_t step, V *out) const {
    const size_t r = pass.r, half = r / 2;
    if (r == 2) {
      out[0] = in[0] + in[step];
      out[1] = in[0] - in[step];
    } else if (r == 4) {
      const V a = in[0] + in[2 * step], b = in[0] - in[2 * step];
      const V c = in[step] + in[3 * step], d = quarter(in[step] - in[3 * step]);
      out[0] = a + c;
      out[1] = b + d;
      out[2] = a - c;
      out[3] = b - d;
    } else {
      V x[PRIME_MOST / 2], y[PRIME_MOST / 2], sum = in[0];
      for (size_t j = 0; j < half; ++j) {
        const V a = in[(j + 1) * step], b = in[(r - 1 - j) * step];
        x[j] = a + b;
        y[j] = quarter(a - b);
        sum += x[j];
      }
      out[0] = sum;
      size_t k = 0;
      for (; k + SIDE <= half; k += SIDE)
        some<SIDE>(pass, in[0], x, y, k, out);
      for (; k < half; ++k)
        some<1>(pass, in[0], x, y, k, out);
    }
  }

  void step(const Pass &pass, const V *in, V *out) const {
    const size_t r = pass.r, others = pass.n / r;
    V made[PRIME_MOST];
    for (size_t q = 0; q < others; ++q)
      for (size_t i = 0; i < pass.apart; ++i) {
        transform(pass, in + pass.apart * q + i, pass.apart * others, made);
        const R *turn = pass.turns.data() + q * r * 2;
        V *const to = out + pass.apart * r * q + i;
        to[0] = made[0];
        for (size_t k = 1; k < r; ++k)
          to[k * pass.apart] = q ? made[k] * turn[2 * k] + quarter(made[k]) * turn[2 * k + 1] : made[k];
      }
  }

  /// `lines` lines, WIDE at most.
  void tile(C *data, size_t lines, V *room) const {
    const ptrdiff_t S = line.stride, L = batch.stride;
    V *in = room, *out = room + n;
    if (lines < WIDE)
      std::memset(static_cast<void *>(in), 0, n * sizeof(V));
    const bool beside = L == 1 && lines == WIDE;
    for (size_t k = 0; k < n; ++k) {
      C *const to = reinterpret_cast<C *>(in + k), *const from = data + ptrdiff_t(k) * S;
      if (beside)
        std::memcpy(static_cast<void *>(to), from, sizeof(V));
      else
        for (size_t l = 0; l < lines; ++l)
          to[l] = from[ptrdiff_t(l) * L];
    }
    for (const Pass &pass : passes) {
      step(pass, in, out);
      std::swap(in, out);
    }
    for (size_t k = 0; k < n; ++k) {
      const V v = in[k] * scale;
      const C *const from = reinterpret_cast<const C *>(&v);
      C *const to = data + ptrdiff_t(k) * S;
      if (beside)
        std::memcpy(static_cast<void *>(to), from, sizeof(V));
      else
        for (size_t l = 0; l < lines; ++l)
          to[ptrdiff_t(l) * L] = from[l];
    }
  }

  void run(void *data) const override {
    struct alignas(64) Cache {
      char c[64];
    };
    static thread_local std::vector<Cache> held;
    held.resize(std::max(held.size(), 2 * n * sizeof(V) / 64 + 1));
    for (size_t l = 0; l < size_t(batch.n); l += WIDE)
      tile(static_cast<C *>(data) + ptrdiff_t(l) * batch.stride, std::min(WIDE, size_t(batch.n) - l),
           reinterpret_cast<V *>(held.data()));
  }
};

/// The plan of a leaf, from the last few made for this precision.
template <typename R> std::shared_ptr<Plan> planOfAll(const Leaf &leaf, int library) {
  struct Entry {
    int library;
    Leaf leaf;
    std::shared_ptr<Plan> plan;
    uint64_t used;
  };
  constexpr size_t KEEP = 32;
  // Never destroyed: at exit the libraries behind the plans may go first.
  static auto &entries = *new std::vector<Entry>;
  static auto &lock = *new std::mutex;
  static uint64_t clock = 0;
  std::lock_guard<std::mutex> guard(lock);
  for (Entry &e : entries)
    if (e.library == library && e.leaf == leaf) {
      e.used = ++clock;
      return e.plan;
    }
  std::shared_ptr<Plan> plan;
  // One line alone would leave the registers empty.
  if (leaf.dims.size() == 1 && 2 * size_t(leaf.batch.n) >= PrimePlan<R>::WIDE && by_prime(leaf.dims[0].n))
    plan = std::make_shared<PrimePlan<R>>(leaf);
  else if (library == DFTI)
    plan = DftiPlan<R>::make(leaf);
  else if (library == FFTW)
    plan = FftwPlan<R>::make(leaf);
  else if (library == ACCELERATE)
    plan = AcceleratePlan<R>::make(leaf);
  if (!plan) {
    plan = std::make_shared<BuiltinPlan<R>>(leaf);
    if (library != BUILTIN)
      g_builtin.fetch_add(1, std::memory_order_relaxed);
  }
  if (entries.size() >= KEEP)
    entries.erase(std::min_element(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
      return a.used < b.used;
    }));
  entries.push_back({library, leaf, plan, ++clock});
  return plan;
}

/// The same, from the last few this thread had.  A kernel whose threads each transform short
/// lines asks thousands of times, and with one lock for all they wait for one another: four
/// threads spent a third of the time of a small volume there.
template <typename R> std::shared_ptr<Plan> planFor(const Leaf &leaf) {
  struct Entry {
    int library;
    Leaf leaf;
    std::shared_ptr<Plan> plan;
  };
  constexpr size_t KEEP = 4;
  // Never destroyed either.
  static thread_local auto &entries = *new std::vector<Entry>;
  static thread_local size_t oldest = 0;
  const int library = leaf.builtin ? BUILTIN : g_library.load();
  for (const Entry &e : entries)
    if (e.library == library && e.leaf == leaf)
      return e.plan;
  // Counted by itself: threads that count one number wait for one another as well.
  const std::shared_ptr<Plan> of = planOfAll<R>(leaf, library);
  Entry found{library, leaf, std::shared_ptr<Plan>(of.get(), [of](Plan *) {})};
  if (entries.size() < KEEP)
    entries.push_back(found);
  else
    entries[oldest++ % KEEP] = found;
  return found.plan;
}

// ---------------------------------------------------------------- the split

/// How to transform several axes of data whose neighbours in memory lie along an axis
/// that is not transformed (`near`): a grid with its coefficients last, or y and z of a
/// volume that is stored along x.
///
/// One transform after the other, a library gathers each column by itself and leaves the
/// rest of every cache line it reads: y and z of 128 x 128 x 256 take 5 to 7 times what
/// they do one axis at a time, over lines side by side.  Few neighbours do not fill a
/// register that way.  DUCC0 fills it with other lines of the same transform, at half
/// of oneMKL's time for 2 or 3, until a transform's own data leave the core's cache.
/// (Measured with 2 to 64 neighbours, 32^2 to 512^2 and 128^3 on a Xeon with AVX-512.)
enum Way { TOGETHER, TOGETHER_BUILTIN, APART };

template <typename R> Way across(const std::vector<Loop> &dims, const std::vector<Loop> &loops) {
  constexpr int64_t CORE = 1 << 20; // bytes of a core's own cache
  if (dims.size() < 2 || loops.empty())
    return TOGETHER;
  auto closer = [](const Loop &a, const Loop &b) { return std::abs(a.stride) < std::abs(b.stride); };
  const Loop near = *std::min_element(loops.begin(), loops.end(), closer);
  if (near.n < 2 || closer(*std::min_element(dims.begin(), dims.end(), closer), near))
    return TOGETHER;
  int64_t beside = near.n * int64_t(sizeof(std::complex<R>)), all = beside;
  for (const Loop &l : dims)
    all *= l.n;
  if (g_library.load() != DFTI)
    return beside >= 64 && all >= CORE ? APART : TOGETHER;
  if (beside >= 64 || beside == 32 || (beside > 32 && all >= CORE))
    return APART;
  return TOGETHER_BUILTIN;
}

/// Transform `dims`, in place, everywhere along `loops`, over the threads.
template <typename R>
void transform(std::complex<R> *data, const std::vector<Loop> &dims, std::vector<Loop> loops,
               bool forward, double scale, int64_t threads) {
  int64_t count = 1, size = 1;
  for (const Loop &l : loops)
    count *= l.n;
  for (const Loop &l : dims)
    size *= l.n;
  if (count * size < (int64_t(1) << 13))
    threads = 1; // a few microseconds: waking the pool costs more

  // Too few transforms to occupy every thread: one axis at a time instead,
  // each pass split over the lines of the others.
  int64_t rounds = (count + threads - 1) / threads;
  Way way = across<R>(dims, loops);
  for (const Loop &l : dims)
    if (dims.size() > 1 && by_prime(l.n))
      way = APART;
  if (way == APART || (dims.size() > 1 && threads > 1 && 4 * rounds * threads > 5 * count)) {
    std::vector<Loop> inner(dims.begin() + 1, dims.end()), around(loops);
    around.push_back(dims[0]);
    transform(data, inner, around, forward, scale, threads);
    around = loops;
    around.insert(around.end(), inner.begin(), inner.end());
    transform(data, {dims[0]}, around, forward, 1.0, threads);
    return;
  }

  Leaf leaf;
  leaf.dims = dims;
  leaf.forward = forward;
  leaf.scale = scale;
  leaf.builtin = way == TOGETHER_BUILTIN;
  // Lines are handed over many at a time, the closest neighbours together:
  // libraries transform those side by side in vector registers.
  Loop lines{1, 0};
  if (dims.size() == 1 && !loops.empty()) {
    auto closest = std::min_element(loops.begin(), loops.end(), [](const Loop &a, const Loop &b) {
      return std::abs(a.stride) < std::abs(b.stride);
    });
    lines = *closest;
    loops.erase(closest);
  }
  int64_t outer = count / lines.n;
  int64_t chunk = lines.n;
  if (threads > 1 && outer < 4 * threads) {
    int64_t pieces = (4 * threads + outer - 1) / outer;
    chunk = std::min<int64_t>(lines.n, ((lines.n + pieces - 1) / pieces + 15) / 16 * 16);
  }
  int64_t chunks = (lines.n + chunk - 1) / chunk, last = lines.n - (chunks - 1) * chunk;
  leaf.batch = {chunk, lines.stride};
  std::shared_ptr<Plan> whole = planFor<R>(leaf), rest = whole;
  if (last != chunk) {
    leaf.batch.n = last;
    rest = planFor<R>(leaf);
  }

  struct Job {
    std::complex<R> *data;
    const std::vector<Loop> *loops;
    const Plan *whole, *rest;
    int64_t chunks, step;
  } job{data, &loops, whole.get(), rest.get(), chunks, chunk * lines.stride};
  auto body = [](void *context, int64_t begin, int64_t end) {
    auto *j = static_cast<Job *>(context);
    for (int64_t i = begin; i < end; ++i) {
      int64_t c = i % j->chunks, o = i / j->chunks;
      std::complex<R> *p = j->data + c * j->step;
      for (size_t d = j->loops->size(); d-- > 0;) {
        const Loop &l = (*j->loops)[d];
        p += (o % l.n) * l.stride;
        o /= l.n;
      }
      (c + 1 == j->chunks ? j->rest : j->whole)->run(p);
    }
  };
  if (threads > 1)
    mrlang_parallel_items(body, &job, outer * chunks);
  else
    body(&job, 0, outer * chunks);
}

template <typename R>
void transform(std::complex<R> *data, int64_t rank, const int64_t *shape, const int64_t *strides,
               int64_t axes_mask, bool forward, double scale, int64_t threads) {
  std::vector<Loop> dims, loops;
  for (int64_t d = 0; d < rank; ++d) {
    if (shape[d] == 0)
      return;
    if (shape[d] > 1)
      (axes_mask & (int64_t(1) << d) ? dims : loops)
          .push_back({ptrdiff_t(shape[d]), ptrdiff_t(strides[d])});
  }
  if (dims.empty()) { // nothing to transform; the scale still applies
    if (scale == 1.0)
      return;
    dims.push_back({1, 1});
  }
  transform<R>(data, dims, loops, forward, scale, std::max<int64_t>(threads, 1));
}

/// The ranked memref descriptor behind an unranked one.
template <typename T> struct Buffer {
  T *data;
  std::vector<size_t> shape;
  std::vector<ptrdiff_t> strides; // in elements
  const int64_t *sizes, *steps;   // the same, where they lie

  Buffer(int64_t rank, void *descriptor) {
    struct Header {
      T *allocated;
      T *aligned;
      int64_t offset;
      int64_t dims[1]; // sizes[rank] then strides[rank]
    };
    auto *h = static_cast<Header *>(descriptor);
    data = h->aligned + h->offset;
    shape.assign(h->dims, h->dims + rank);
    strides.assign(h->dims + rank, h->dims + 2 * rank);
    sizes = h->dims;
    steps = h->dims + rank;
  }
};

/// Multiply by exp(sign * 2 pi i * j * (n/2) / n) along every listed axis,
/// and by `constant`.  With one such pass before and one after a plain FFT
/// the transform is centered, for even and odd sizes alike.
template <typename R>
void modulate(Buffer<std::complex<R>> &buf, const std::vector<size_t> &axes,
              double sign, std::complex<double> constant) {
  size_t rank = buf.shape.size();
  std::vector<std::vector<std::complex<R>>> tables(rank);
  for (size_t axis : axes) {
    size_t n = buf.shape[axis], s = n / 2;
    tables[axis].resize(n);
    for (size_t j = 0; j < n; ++j) {
      double angle = sign * 2.0 * M_PI * double((j * s) % n) / double(n);
      tables[axis][j] = std::complex<R>(R(std::cos(angle)), R(std::sin(angle)));
    }
  }
  size_t total = 1;
  for (size_t n : buf.shape)
    total *= n;
  if (total == 0)
    return;
  std::vector<size_t> index(rank, 0);
  std::complex<R> c(R(constant.real()), R(constant.imag()));
  for (;;) {
    ptrdiff_t offset = 0;
    std::complex<R> factor = c;
    for (size_t d = 0; d < rank; ++d) {
      offset += ptrdiff_t(index[d]) * buf.strides[d];
      if (!tables[d].empty())
        factor *= tables[d][index[d]];
    }
    buf.data[offset] *= factor;
    size_t d = rank;
    while (d > 0 && ++index[d - 1] == buf.shape[d - 1])
      index[--d] = 0;
    if (d == 0)
      break;
  }
}

template <typename R>
void fft(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  Buffer<std::complex<R>> buf(rank, descriptor);
  bool inverse = flags & MRLANG_FFT_INVERSE;
  bool centered = flags & MRLANG_FFT_CENTERED;
  bool normalized = flags & MRLANG_FFT_NORMALIZED;
  g_calls.fetch_add(1, std::memory_order_relaxed);
  if (centered || normalized)
    g_unfolded.fetch_add(1, std::memory_order_relaxed);

  std::vector<size_t> axes;
  double count = 1.0, phase = 0.0;
  for (int64_t d = 0; d < rank; ++d)
    if (axes_mask & (int64_t(1) << d)) {
      axes.push_back(size_t(d));
      size_t n = buf.shape[d], s = n / 2;
      count *= double(n);
      phase += double((s * s) % n) / double(n);
    }
  for (size_t n : buf.shape)
    if (n == 0)
      return;

  double scale = normalized ? 1.0 / std::sqrt(count) : 1.0;
  // exp(-2 pi i (j-s)(k-s)/n) = exp(-2 pi i s^2/n) exp(2 pi i ks/n)
  //                             exp(2 pi i js/n) exp(-2 pi i jk/n);
  // every sign flips for the inverse.
  double sign = inverse ? -1.0 : 1.0;
  if (centered)
    modulate(buf, axes, sign, 1.0);
  transform<R>(buf.data, rank, buf.sizes, buf.steps, axes_mask, !inverse, scale,
               mrlang_max_threads());
  if (centered)
    modulate(buf, axes, sign, std::polar(1.0, -sign * 2.0 * M_PI * phase));
}

} // namespace

extern "C" {

void mrlang_cpu_fft_c2c_f32(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  fft<float>(rank, descriptor, axes_mask, flags);
}

void mrlang_cpu_fft_c2c_f64(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  fft<double>(rank, descriptor, axes_mask, flags);
}

void mrlang_cpu_fft_strided_f32(void *data, int64_t rank, const int64_t *shape,
                                const int64_t *strides, int64_t axes_mask, int64_t forward,
                                double scale, int64_t threads) {
  transform<float>(static_cast<std::complex<float> *>(data), rank, shape, strides, axes_mask,
                   forward != 0, scale, std::min<int64_t>(threads, mrlang_max_threads()));
}

void mrlang_cpu_fft_strided_f64(void *data, int64_t rank, const int64_t *shape,
                                const int64_t *strides, int64_t axes_mask, int64_t forward,
                                double scale, int64_t threads) {
  transform<double>(static_cast<std::complex<double> *>(data), rank, shape, strides, axes_mask,
                    forward != 0, scale, std::min<int64_t>(threads, mrlang_max_threads()));
}

int mrlang_cpu_fft_use(const char *interface, void *const *entries) {
  auto put = [&](auto &slot, int i) {
    slot = reinterpret_cast<std::decay_t<decltype(slot)>>(entries[i]);
  };
  int library = BUILTIN;
  if (!std::strcmp(interface, "dfti")) {
    put(g_dfti.create_s, 0);
    put(g_dfti.create_d, 1);
    put(g_dfti.set, 2);
    put(g_dfti.commit, 3);
    put(g_dfti.forward, 4);
    put(g_dfti.backward, 5);
    put(g_dfti.release, 6);
    library = DFTI;
  } else if (!std::strcmp(interface, "fftw")) {
    for (int i = 0; i < 2; ++i) {
      put(g_fftw[i].plan, 3 * i);
      put(g_fftw[i].execute, 3 * i + 1);
      put(g_fftw[i].destroy, 3 * i + 2);
    }
    library = FFTW;
  } else if (!std::strcmp(interface, "accelerate")) {
    for (int i = 0; i < 2; ++i) {
      put(g_accelerate[i].create, 3 * i);
      put(g_accelerate[i].execute, 3 * i + 1);
      put(g_accelerate[i].destroy, 3 * i + 2);
    }
    library = ACCELERATE;
  } else if (std::strcmp(interface, "built-in")) {
    return -1;
  }
  g_library.store(library);
  return 0;
}

int mrlang_cpu_is_intel(void) {
#if defined(__x86_64__) || defined(__i386__)
  unsigned a, b, c, d;
  return __get_cpuid(0, &a, &b, &c, &d) && b == 0x756e6547; // "Genu"ineIntel
#else
  return 0;
#endif
}

uint64_t mrlang_cpu_fft_builtin_count(void) { return g_builtin.load(); }
uint64_t mrlang_cpu_fft_call_count(void) { return g_calls.load(); }
uint64_t mrlang_cpu_fft_unfolded_count(void) { return g_unfolded.load(); }

} // extern "C"
