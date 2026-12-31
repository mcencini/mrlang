// The solvers of ../solvers.h on the CPU, on PyTorch's OpenMP threads
// (the library is linked without an OpenMP runtime, as the NUFFT module is).
//
// Generic passes sum short runs in array precision, then double over the runs.
// In the direct path the OpenMP reduction order can change with the thread
// count, so the scalar result need not have identical bits.

#ifndef MRLANG_REAL
#define MRLANG_SINGLE // what there is in single precision only is in this library
#endif

#include "../adam.h"
#include "../common/symbol.h"
#include "../layers.h"
#include "../lbfgs.h"
#include "../least_squares.h"
#include "../small.h"
#include "../smooth.h"
#include "../varpro.h"
#include "../wavelet.h"
#ifdef MRLANG_SINGLE
#include "gmres.h"
#endif
#include "sweep.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <omp.h>
#include <type_traits>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_solvers;

namespace {

constexpr int64_t PART = 1 << 13; // entries
/// Entries summed in single precision before they go to a double.  Over a whole
/// PART the scalars of conjugate gradients were 1e-6 off, which a badly
/// conditioned system (unknown coils on a full 3-D grid) turned into 20 % of x.
constexpr int64_t EXACT = 1 << 8;
constexpr int64_t RUN = 512; // groups shrunk at a time

/// f(i, s) for the entries [from, to), as vector code, and what it adds to s on top
/// of `sums`, of which there are `Out`.  Each has a variable of its own: GCC makes
/// no vector code of a loop that reduces an array, where the entries' arrays could
/// overlap for all it knows.
template <int Out, class F>
inline __attribute__((always_inline)) void entries(int64_t from, int64_t to, double *sums, F f) {
  static_assert(Out <= 3 || Out == 4 || Out == 8);
  if constexpr (Out == 0) {
#pragma omp simd
    for (int64_t i = from; i < to; ++i)
      f(i, nullptr);
  } else if constexpr (Out > 3) {
    real a = 0, b = 0, c = 0, d = 0, e = 0, g = 0, h = 0, k = 0;
#pragma omp simd reduction(+ : a, b, c, d, e, g, h, k)
    for (int64_t i = from; i < to; ++i) {
      real s[8] = {};
      f(i, s);
      a += s[0], b += s[1], c += s[2], d += s[3];
      e += s[4], g += s[5], h += s[6], k += s[7];
    }
    const double all[8] = {a, b, c, d, e, g, h, k};
    for (int o = 0; o < Out; ++o)
      sums[o] += all[o];
  } else {
    real a = 0, b = 0, c = 0;
#pragma omp simd reduction(+ : a, b, c)
    for (int64_t i = from; i < to; ++i) {
      real s[3] = {};
      f(i, s);
      a += s[0];
      b += s[1];
      c += s[2];
    }
    const double all[3] = {a, b, c};
    for (int o = 0; o < Out; ++o)
      sums[o] += all[o];
  }
}

struct Cpu : Passes<Cpu> {
  int threads;
  double slots[SLOTS] = {};

  explicit Cpu(int count) : threads(count) {}

  // --- operations run together (sweep.h) ------------------------------------------------

  mrlang_sweep::Sweep sweep;
  bool collecting = false;
  int rank = 0; // of the grid that `shrink` walks, where it is known
  mrlang_sweep::Sizes shape{};

  /// From here on passes may wait for others; nobody else reads or writes
  /// the arrays before `flush` or the end.
  void together(bool on) {
    // MRLANG_TOGETHER=0: one after the other, to compare.
    static const char *const said = std::getenv("MRLANG_TOGETHER");
    static const bool never = said && !std::strcmp(said, "0");
    if (!on)
      flush();
    collecting = on && !never;
  }
  void flush() { sweep.run(threads); }

  /// What a solver returned, once all it put off has run too.
  int64_t done(int64_t result) {
    if (result >= 0)
      together(false);
    return failed ? -1 : result;
  }

  /// While one lives, passes run as they come: for a product, whose steps are
  /// in order and each complete.
  class Alone {
    Cpu &v;
    const bool was;

  public:
    explicit Alone(Cpu &v) : v(v), was(v.collecting) {
      v.flush();
      v.collecting = false;
    }
    ~Alone() { v.collecting = was; }
  };
  Alone alone() { return Alone(*this); }

  /// While one lives, passes wait for others if products with A can join them.
  class Trips {
    Cpu &v;
    const bool was;

  public:
    Trips(Cpu &v, const Program &A) : v(v), was(v.collecting) {
      if (!was && v.apart(A))
        v.together(true);
    }
    ~Trips() {
      if (!was)
        v.together(false);
    }
  };
  Trips trips(const Program &A) { return Trips(*this, A); }
  /// The array that `shrink` gets next is contiguous and of this shape.
  void shaped(int count, const int64_t *sizes) {
    rank = count;
    std::copy_n(sizes, count, shape.begin());
  }

  /// A plain walk over n entries put off.
  template <class P> void later(P pass, int64_t n, std::array<int, P::Out> out, bool add) {
    mrlang_sweep::Piece q;
    q.n = n;
    q.bytes = n * int64_t(sizeof(cx)) * 3;
    q.part = [pass](const mrlang_sweep::Piece &q, int axis, int64_t lo, int64_t hi, double *sums) {
      mrlang_sweep::runs_of(q.shape, q.rank, axis, lo, hi, [&](int64_t first, int64_t count) {
        const P mine = pass;
        constexpr int64_t STEP = P::Out > 0 ? EXACT : PART;
        for (int64_t from = first; from < first + count; from += STEP) {
          const int64_t end = std::min(first + count, from + STEP);
          entries<P::Out>(from, end, sums, [&](int64_t i, real *s) { mine(i, s); });
        }
      });
    };
    if (P::Out > 0)
      q.sums = [this, out, add](const double *total) {
        for (int o = 0; o < P::Out; ++o)
          slots[out[o]] = total[o] + (add ? slots[out[o]] : 0.0);
      };
    sweep.add(std::move(q));
  }

  /// Sums are in the precision of the arrays within a run, in double over the runs.
  template <class P>
  void run(P pass, int64_t n, std::array<int, P::In> in, std::array<int, P::Out> out, bool add) {
    if (collecting) {
      if constexpr (P::In == 0 && !TakesWhole<P>::value)
        return later(pass, n, out, add);
      flush(); // the scalars it reads are sums of those before it
    }
    if constexpr (P::In > 0 || TakesWhole<P>::value) {
      double values[P::In + 1];
      for (int k = 0; k < P::In; ++k)
        values[k] = slots[in[k]];
      pass.prepare(values);
      if (collecting)
        return later(pass, n, out, add);
    }
    const int64_t parts = (n + PART - 1) / PART;
    double total[P::Out + 1] = {};
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : total) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k) {
      const P mine = pass; // what the compiler can keep in registers
      const int64_t end = std::min(n, (k + 1) * PART);
      constexpr int64_t STEP = P::Out > 0 ? EXACT : PART;
      for (int64_t from = k * PART; from < end; from += STEP) {
        const int64_t to = std::min(end, from + STEP);
        entries<P::Out>(from, to, total, [&](int64_t i, real *s) { mine(i, s); });
      }
    }
    for (int o = 0; o < P::Out; ++o)
      slots[out[o]] = total[o] + (add ? slots[out[o]] : 0.0);
  }

  /// What the loop holds beside its sums: set by the host, looked at by it, and
  /// changed by f(the sums in the slots `in`, the numbers).
  double numbers_held[NUMBERS] = {};
  const double *held() const { return numbers_held; }
  void hold(const double *from, int count) { std::copy_n(from, count, numbers_held); }
  void look(double *to, int count) const { std::copy_n(numbers_held, count, to); }
  template <class F> void scalar(F f, std::array<int, F::In> in) {
    flush();
    double values[F::In];
    for (int k = 0; k < F::In; ++k)
      values[k] = slots[in[k]];
    f.on(values, numbers_held);
  }

  bool failed = false; // a kernel that was put off

  // --- a product one place at a time ------------------------------------------------------

  /// Places whose weights are gathered at once: a cache line of each row where
  /// the places are what lies side by side in memory, else one.
  static int64_t together_of(const Step &s) {
    if (!s.gather)
      return 1;
    const Gather &g = *s.gather;
    const int64_t apart = s.args[g.at + 3 + g.dims + 1] * g.unit;
    return std::max<int64_t>(1, 64 / std::max(apart, g.bytes));
  }

  /// Copies n[0] x n[1] x ... entries, by steps in bytes; the last loop is the
  /// innermost.
  template <class T>
  static void copied(const char *from, char *to, int rank, const int64_t *n, const int64_t *step,
                     const int64_t *into) {
    if (rank == 1) {
      const int64_t a = step[0], b = into[0];
      if (a == sizeof(T) && b == a) {
        std::memcpy(to, from, n[0] * a);
        return;
      }
      for (int64_t i = 0; i < n[0]; ++i)
        std::memcpy(to + i * b, from + i * a, sizeof(T));
      return;
    }
    for (int64_t i = 0; i < n[0]; ++i)
      copied<T>(from + i * step[0], to + i * into[0], rank - 1, n + 1, step + 1, into + 1);
  }

  static float widened(uint16_t h) {
    const uint32_t bits = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
  /// The nearest bfloat16, of two as near the even one.
  static uint16_t rounded(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    return uint16_t((bits + 0x7fff + (bits >> 16 & 1)) >> 16);
  }

  static void multiply(Complex<float> *w, const Complex<float> *a, int64_t n) {
#pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
      const float x = w[i].x, y = w[i].y;
      w[i].x = x * a[i].x - y * a[i].y;
      w[i].y = x * a[i].y + y * a[i].x;
    }
  }

  /// w[i] *= a[i] for `n` weights in single precision or in bfloat16, of `bytes` each.
  static void weigh(char *weights, int64_t bytes, const Complex<float> *a, int64_t n) {
    if (bytes == 4) {
      auto *w = reinterpret_cast<uint16_t *>(weights);
      // Some at a time as floats: compilers make vector code of each of the three loops,
      // and not of one that converts and multiplies.
      constexpr int64_t SOME = 256;
      Complex<float> z[SOME];
      float *const f = &z[0].x;
      for (int64_t at = 0; at < n; at += SOME, w += 2 * SOME, a += SOME) {
        const int64_t some = std::min(SOME, n - at);
#pragma omp simd
        for (int64_t i = 0; i < 2 * some; ++i)
          f[i] = widened(w[i]);
        multiply(z, a, some);
#pragma omp simd
        for (int64_t i = 0; i < 2 * some; ++i)
          w[i] = rounded(f[i]);
      }
      return;
    }
    multiply(reinterpret_cast<Complex<float> *>(weights), a, n);
  }

  /// The weights of the places around `p`, in the kernel's order: this
  /// thread's own, kept until it asks for others.
  const char *gathered(const Step &s, int64_t p) const {
    static thread_local struct {
      uint64_t solve = 0;
      const Step *step = nullptr;
      int64_t from = -1;
      std::vector<char> data;
      std::vector<Complex<float>> times;
    } own;
    const Gather &g = *s.gather;
    const int64_t *a = s.args + g.at, *size = a + 3, *lies = size + g.dims;
    const int64_t few = together_of(s), from = p / few * few;
    int64_t rest = size[0] * g.bytes;
    for (int64_t k = 2; k < g.rank; ++k)
      rest *= size[k];
    if (own.solve != number || own.step != &s || own.from != from) {
      own.data.resize(few * rest);
      // (coils, places, ...) becomes (places, coils, ...), read with the places
      // innermost: a line of memory once.
      int64_t n[MAX_RANK + 2], step[MAX_RANK + 2], into[MAX_RANK + 2], inner = rest;
      int r = 0;
      for (int64_t k = 0; k < g.rank; ++k) {
        if (k == 1)
          continue;
        inner /= size[k];
        n[r] = size[k], step[r] = lies[k] * g.unit, into[r++] = inner;
      }
      const int64_t many = std::min(few, size[1] - from);
      if (few > 1)
        n[r] = many, step[r] = lies[1] * g.unit, into[r++] = rest;
      const char *at =
          reinterpret_cast<const char *>(a[1]) + (a[2] + from * lies[1]) * g.unit;
      if (g.bytes == 8)
        copied<int64_t>(at, own.data.data(), r, n, step, into);
      else
        copied<int32_t>(at, own.data.data(), r, n, step, into);
      if (g.times) { // those places of it in the same way, and then every coil
        const int64_t each = rest / g.bytes / size[0];
        own.times.resize(few * each);
        for (int k = 1; k < g.rank - 1; ++k)
          step[k] = 8 * g.by[k], into[k] = into[k] / g.bytes * 8;
        if (few > 1)
          step[r - 1] = 8 * g.by[0], into[r - 1] = 8 * each;
        copied<int64_t>(reinterpret_cast<const char *>(g.times + from * g.by[0]),
                        reinterpret_cast<char *>(own.times.data()), r - 1, n + 1, step + 1,
                        into + 1);
        for (int64_t q = 0; q < many; ++q)
          for (int64_t c = 0; c < size[0]; ++c)
            weigh(own.data.data() + q * rest + c * each * g.bytes, g.bytes,
                  own.times.data() + q * each, each);
      }
      own.solve = number, own.step = &s, own.from = from;
    }
    return own.data.data() + (p - from) * rest;
  }

  /// Which solve this is, for what threads keep from one place to the next.
  const uint64_t number = next();
  static uint64_t next() {
    static std::atomic<uint64_t> last{0};
    return ++last;
  }

  /// Place p of y = A x for a kernel with the places apart, on this thread.
  bool place(const Step &s, int64_t p, const cx *in, cx *out) const {
    int64_t args[MAX_ARGS];
    for (int k = 0; k < s.count; ++k)
      args[k] = s.moves[k] == PLACES ? 1 : s.args[k] + p * s.moves[k];
    args[0] = args[1] = reinterpret_cast<int64_t>(in);
    args[s.output_slot] = args[s.output_slot + 1] = reinterpret_cast<int64_t>(out);
    if (s.gather) {
      const Gather &g = *s.gather;
      int64_t *a = args + g.at, *size = a + 3, *lies = size + g.dims;
      a[0] = a[1] = reinterpret_cast<int64_t>(gathered(s, p));
      a[2] = 0;
      int64_t inner = g.bytes / g.unit;
      for (int64_t k = g.rank - 1; k > 1; --k) {
        lies[k] = inner;
        inner *= size[k];
      }
      lies[0] = lies[1] = inner; // one place of each coil after the other
    }
    return launch(s, args) == 0;
  }

  /// y = A x, every place of it.
  int spread(const Step &s, const void *in, void *out) {
    const int64_t places = s.shape[0], few = together_of(s);
    int64_t each = 1;
    for (int64_t k = 1; k < s.rank; ++k)
      each *= s.shape[k];
    int bad = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(| : bad)
    for (int64_t t = 0; t < (places + few - 1) / few; ++t)
      for (int64_t p = t * few; p < std::min(places, (t + 1) * few); ++p)
        bad |=
            !place(s, p, static_cast<const cx *>(in) + p * each, static_cast<cx *>(out) + p * each);
    return bad;
  }

  static constexpr void *queue() { return nullptr; } // the card's

  /// A is one kernel that has the places along the image's first axis apart.
  static bool apart(const Program &A) {
    return A.count == 1 && A.steps[0].kind == KERNEL && A.steps[0].moves && !A.ends;
  }

  /// A product as a piece of a trip, without its work.
  static mrlang_sweep::Piece product(const Step &s) {
    mrlang_sweep::Piece q;
    q.rank = int(s.rank);
    std::copy_n(s.shape, s.rank, q.shape.begin());
    q.apart = 1;
    // A place is a trip of its own, or as many as are gathered at once.
    q.bytes = (s.shape[0] << 18) / together_of(s);
    return q;
  }

  /// y = A x put off, to run with the passes around it.  False: it cannot be.
  bool joins(const Program &A, int32_t x, int32_t y) {
    if (!collecting || !apart(A))
      return false;
    const Step &s = A.steps[0];
    mrlang_sweep::Piece q = product(s);
    int64_t each = 1;
    for (int64_t k = 1; k < s.rank; ++k)
      each *= s.shape[k];
    const cx *in = static_cast<const cx *>(A.buffers[x]);
    cx *out = static_cast<cx *>(A.buffers[y]);
    q.part = [=, &s](const mrlang_sweep::Piece &, int, int64_t lo, int64_t hi, double *) {
      for (int64_t p = lo; p < hi; ++p)
        if (!place(s, p, in + p * each, out + p * each)) {
#pragma omp atomic write
          failed = true;
          return;
        }
    };
    sweep.add(std::move(q));
    return true;
  }

  /// `pass` with `y` = A x of buffer x as its input `take`, where A is a kernel
  /// that has the places along the image's first axis apart.  Every thread
  /// takes one after the other from the product through the pass, and y is
  /// never more than a place for each.  False: nothing was done.
  template <class P>
  bool through(const Program &A, int32_t x, P pass, const cx *P::*take, int64_t n) {
    static_assert(P::In == 0 && P::Out == 0);
    return places(A, x, n, [pass, take](const cx *made, int64_t from, int64_t to) {
      P mine = pass;
      mine.*take = made;
      real none[1];
#pragma omp simd
      for (int64_t i = from; i < to; ++i)
        mine(i, none);
    });
  }
  /// The same for f(y, from, to), y[from .. to) being the product at a place.
  template <class F> bool places(const Program &A, int32_t x, int64_t n, F f) {
    static const char *const said = std::getenv("MRLANG_TOGETHER");
    static const bool never = said && !std::strcmp(said, "0");
    if (never || !apart(A))
      return false;
    const Step &s = A.steps[0];
    mrlang_sweep::Piece q = product(s);
    const int64_t each = n / s.shape[0];
    const cx *given = static_cast<const cx *>(A.buffers[x]);
    q.part = [=, &s](const mrlang_sweep::Piece &, int, int64_t lo, int64_t hi, double *) {
      static thread_local std::vector<cx> own;
      own.resize(each);
      for (int64_t p = lo; p < hi; ++p) {
        if (!place(s, p, given + p * each, own.data())) {
#pragma omp atomic write
          failed = true;
          return;
        }
        f(own.data() - p * each, p * each, (p + 1) * each);
      }
    };
    sweep.add(std::move(q));
    if (!collecting)
      flush();
    return true;
  }

  // --- Adam (adam.h) -----------------------------------------------------------------------

  template <class P> void numbers(P pass, int64_t n) { run(pass, n, {}, {}, false); }

  /// The entries [from, to), whole runs of them but for the last.
  template <bool Fit>
  static void halved_run(float *x, Stored m, Stored v, Gradients<float, Fit> slope,
                         const Moments<float> &by, Rounding round, int64_t from, int64_t to) {
    constexpr int64_t N = 2 * Stored::RUN;
    for (int64_t k = from / Stored::RUN; k * Stored::RUN < to; ++k) {
      const int64_t first = k * N, count = std::min(N, 2 * to - first);
      uint16_t *const hm = &m.p[k * Stored::RUN].x, *const hv = &v.p[k * Stored::RUN].x;
      float a[N], r[N];
      const float um = m.units[k], uv = v.units[k];
      float *const at = x + first;
      int32_t most = 0, highest = 0;
#pragma omp simd reduction(max : most, highest)
      for (int64_t i = 0; i < count; ++i) {
        const float g = slope(first + i, at[i]), root = uv * widen(hv[i]);
        a[i] = by.first(um * widen(hm[i]), g);
        r[i] = std::sqrt(by.second(root * root, g * g));
        at[i] = by.moved(at[i], a[i], r[i]);
        r[i] = round.root(r[i], first + i);
        const int32_t s = size_of(a[i]), t = size_of(r[i]);
        most = s > most ? s : most, highest = t > highest ? t : highest;
      }
      const float tm = m.units[k] = unit_of(most), tv = v.units[k] = unit_of(highest);
      const float pm = 1 / tm, pv = 1 / tv;
#pragma omp simd
      for (int64_t i = 0; i < count; ++i)
        hm[i] = narrow(pm * a[i]), hv[i] = Rounding::kept(pv * r[i]);
    }
  }
  template <bool Fit>
  void halved(float *x, void *m, void *v, Gradients<float, Fit> slope, const Moments<float> &by,
              Rounding round, int64_t n) {
    const Stored a(m, n), b(v, n);
    const int64_t parts = (n + PART - 1) / PART;
#pragma omp parallel for num_threads(threads) schedule(static) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k)
      halved_run(x, a, b, slope, by, round, k * PART, std::min(n, (k + 1) * PART));
  }

  template <class T, int C, bool Fit> void tied(const Tied<T, C, Fit> &pass) {
    const Layout &l = pass.at;
    const int64_t pieces = (l.kept[1] + RUN - 1) / RUN, all = l.kept[0] * pieces;
#pragma omp parallel for num_threads(threads) schedule(static) if (all > 1)
    for (int64_t k = 0; k < all; ++k) {
      const Tied<T, C, Fit> p = pass;
      const int64_t from = k % pieces * RUN, count = std::min(RUN, l.kept[1] - from);
      const int64_t at = k / pieces * l.kept_stride[0] + from * l.kept_stride[1];
      const int64_t stride = l.kept_stride[1];
      T *const v = p.v + k / pieces * l.kept[1] + from;
      T sum[RUN] = {}, root[RUN];
      joint(l, [&](int64_t o) {
        for (int c = 0; c < C; ++c)
#pragma omp simd
          for (int64_t i = 0; i < count; ++i) {
            const int64_t j = (at + o + i * stride) * C + c;
            const T g = p.slope(j, p.x[j]);
            sum[i] += g * g;
          }
      });
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        v[i] = p.by.second(v[i], sum[i]);
        root[i] = std::sqrt(v[i]), sum[i] = 0;
      }
      joint(l, [&](int64_t o) {
        for (int c = 0; c < C; ++c)
#pragma omp simd
          for (int64_t i = 0; i < count; ++i) {
            const int64_t j = (at + o + i * stride) * C + c;
            p.m[j] = p.by.first(p.m[j], p.slope(j, p.x[j]));
            const T y = p.x[j] = p.by.moved(p.x[j], p.m[j], root[i]);
            sum[i] += y * y;
          }
      });
#pragma omp simd
      for (int64_t i = 0; i < count; ++i)
        sum[i] = p.within(sum[i]);
      joint(l, [&](int64_t o) {
        for (int c = 0; c < C; ++c)
#pragma omp simd
          for (int64_t i = 0; i < count; ++i)
            p.x[(at + o + i * stride) * C + c] *= sum[i];
      });
    }
  }

  /// The step from the product with N, a place at a time.  False: nothing was done.
  template <class T>
  bool descends(const Program &N, const Unknown &u, Gradients<T, true> slope,
                const Moments<T> &by) {
    const int64_t n = u.n / 2;
    if (u.constraint == BALL || !apart(N) || (u.halves && n / N.steps[0].shape[0] % Stored::RUN))
      return false;
    T *const x = static_cast<T *>(u.x);
    // `places` finds its input in the buffers of N.
    if (u.halves) {
      if constexpr (sizeof(T) == sizeof(float))
        return places(N, 0, n,
                      [=, a = Stored(u.m, n), b = Stored(u.v, n),
                       t = uint32_t(u.t)](const cx *q, int64_t from, int64_t to) {
                        auto mine = slope;
                        mine.q = &q->x;
                        halved_run(x, a, b, mine, by, Rounding{t}, from, to);
                      });
      return false;
    }
    T *const m = static_cast<T *>(u.m), *const v = static_cast<T *>(u.v);
    return places(N, 0, n, [=](const cx *q, int64_t from, int64_t to) {
      Adam<T, true> pass{x, m, v, slope, nullptr, by};
      pass.slope.q = &q->x;
#pragma omp simd
      for (int64_t i = 2 * from; i < 2 * to; ++i)
        pass(i, static_cast<T *>(nullptr));
    });
  }

  void read(int slot, int count, double *out) {
    flush();
    std::copy_n(slots + slot, count, out);
  }
  void clear(int slot, int count) {
    flush();
    std::fill_n(slots + slot, count, 0.0);
  }
  void same(int from, int to) {
    flush();
    slots[to] = slots[from];
  }
  double *parts(int slot, int64_t, int32_t &count) {
    count = 1;
    return slots + slot;
  }
  void zero(void *out, int64_t n) {
    flush();
    const int64_t parts = (n + PART - 1) / PART;
#pragma omp parallel for num_threads(threads) schedule(static) if (parts > 1)
    for (int64_t k = 0; k < parts; ++k)
      std::memset(static_cast<cx *>(out) + k * PART, 0, std::min(PART, n - k * PART) * sizeof(cx));
  }

  // --- norms of parts of an array -----------------------------------------------------

  /// f(first entry, its group, count, stride of both) for runs of entries, a group and an
  /// index of l.joint[0] after the other: that of thread `k` of `of`.
  template <class F> static void groups(const Layout &l, int64_t k, int64_t of, F f) {
    const int64_t all = l.kept[0] * l.joint[0], many = l.kept[1], few = l.joint[1];
    // The longer of the two runs is cut among the threads.
    const int64_t cut = std::max(many, few);
    for (int64_t i = 0; i < all; ++i) {
      const int64_t a = i / l.joint[0], b = i % l.joint[0];
      const int64_t at = a * l.kept_stride[0] + b * l.joint_stride[0];
      const int64_t from = cut * k / of, to = cut * (k + 1) / of;
      if (many >= few)
        for (int64_t j = 0; j < few; ++j)
          f(at + j * l.joint_stride[1] + from * l.kept_stride[1], a * many + from, to - from,
            l.kept_stride[1], int64_t(1));
      else
        for (int64_t j = 0; j < many; ++j)
          f(at + j * l.kept_stride[1] + from * l.joint_stride[1], a * many + j, to - from,
            l.joint_stride[1], int64_t(0));
    }
  }

  /// norms = those of the entries of z that are joint, 1 for none; z is divided by them.
  void normalize(cx *z, double *norms, const Layout &l) {
    flush();
    const int64_t n = l.kept[0] * l.kept[1];
    // Threads that share the groups need no sums of their own.
    const bool shared = l.kept[1] >= l.joint[1];
    const int team = shared || n <= PART ? threads : 1;
    std::vector<double> sums(size_t(shared ? n : n * team));
#pragma omp parallel for num_threads(team) schedule(static)
    for (int k = 0; k < team; ++k) {
      double *const own = sums.data() + (shared ? 0 : k * n);
      groups(l, k, team, [&](int64_t at, int64_t to, int64_t count, int64_t apart, int64_t next) {
        double sum = 0;
        for (int64_t j = 0; j < count; ++j) {
          const double s = square<double>(z[at + j * apart]);
          if (next)
            own[to + j] += s;
          else
            sum += s;
        }
        if (!next)
          own[to] += sum;
      });
    }
    for (int64_t i = 0; i < n; ++i) {
      double sum = 0;
      for (size_t k = size_t(i); k < sums.size(); k += size_t(n))
        sum += sums[k];
      norms[i] = sum > 0 ? std::sqrt(sum) : 1;
    }
    scale(z, norms, l, true);
  }

  /// z times the norms, or over them.
  void scale(cx *z, const double *norms, const Layout &l, bool over) {
    flush();
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int k = 0; k < threads; ++k)
      groups(l, k, threads,
             [&](int64_t at, int64_t to, int64_t count, int64_t apart, int64_t next) {
               for (int64_t j = 0; j < count; ++j) {
                 const real by = real(over ? 1 / norms[to + j * next] : norms[to + j * next]);
                 z[at + j * apart] = by * z[at + j * apart];
               }
             });
  }

  // --- soft thresholding --------------------------------------------------------------

  /// f(first entry, count, stride) on runs of kept indices, in parallel.
  template <class F> void runs(const Layout &l, F f) {
    const int64_t pieces = (l.kept[1] + RUN - 1) / RUN, all = l.kept[0] * pieces;
#pragma omp parallel for num_threads(threads) schedule(static) if (all > 1)
    for (int64_t k = 0; k < all; ++k) {
      const int64_t from = k % pieces * RUN;
      f(k / pieces * l.kept_stride[0] + from * l.kept_stride[1], std::min(RUN, l.kept[1] - from),
        l.kept_stride[1]);
    }
  }

  /// g(offset) for the entries that share a magnitude.
  template <class G> static void joint(const Layout &l, G g) {
    for (int64_t a = 0; a < l.joint[0]; ++a)
      for (int64_t b = 0; b < l.joint[1]; ++b)
        g(a * l.joint_stride[0] + b * l.joint_stride[1]);
  }

  /// f(first entry, count, stride) with a stride of one known to the
  /// compiled code where it is one, as it mostly is.
  template <class F> void strided(const Layout &l, F f) {
    if (l.kept_stride[1] == 1)
      runs(l, [&](int64_t at, int64_t count, int64_t) {
        f(at, count, std::integral_constant<int64_t, 1>{});
      });
    else
      runs(l, f);
  }

  /// f(first entry, count, stride) for places [lo, hi) along `axis` of the grid of a
  /// piece, or what its corner leaves of them, on this thread.  Axes that `l`
  /// joins are walked by f.
  template <class F>
  static void part_of(const Layout &l, const mrlang_sweep::Piece &q, int axis, int64_t lo,
                      int64_t hi, F f) {
    const int rank = q.rank;
    int64_t stride[MAX_RANK];
    for (int k = rank - 1, s = 0; k >= 0; --k, ++s)
      stride[k] = s ? stride[k + 1] * q.shape[k + 1] : 1;
    auto joined = [&](int k) {
      for (int j = 0; j < 2; ++j)
        if (l.joint[j] > 1 && l.joint_stride[j] <= stride[k] &&
            stride[k] < l.joint_stride[j] * l.joint[j])
          return true;
      return false;
    };
    int run = rank - 1; // the last axis that is not joined
    while (run >= 0 && joined(run))
      --run;
    int64_t from[MAX_RANK] = {}, to[MAX_RANK];
    std::copy_n(q.shape.begin(), rank, to);
    from[axis] = lo, to[axis] = hi;
    // One box: `f` has bounds along every axis; joined ones are whole.
    auto box = [&](const int64_t *from, const int64_t *to) {
      for (int k = 0; k < rank; ++k)
        if (from[k] >= to[k])
          return;
      int64_t at[MAX_RANK];
      std::copy_n(from, rank, at);
      for (;;) {
        int64_t first = 0;
        for (int k = 0; k < rank; ++k)
          first += at[k] * stride[k];
        f(first, run < 0 ? 1 : std::min(RUN, to[run] - at[run]), run < 0 ? 1 : stride[run]);
        int k = run;
        for (; k >= 0; --k) {
          if (joined(k))
            continue;
          at[k] += k == run ? RUN : 1;
          if (at[k] < to[k])
            break;
          at[k] = from[k];
        }
        if (k < 0)
          return;
      }
    };
    for (int k = 0; k < rank; ++k)
      if (joined(k))
        from[k] = 0, to[k] = 1; // walked by `joint`
    if (q.corner.size[0] == 0)  // all of it
      return box(from, to);
    if (!q.corner.outside) {
      for (int k = 0; k < rank; ++k)
        if (!joined(k))
          to[k] = std::min(to[k], q.corner.size[k]);
      return box(from, to);
    }
    // What is outside the corner: for each axis the places beyond it, those of
    // the axes before it within.
    for (int k = 0; k < rank; ++k) {
      if (joined(k))
        continue;
      const int64_t inside = q.corner.size[k], start = from[k], end = to[k];
      from[k] = std::max(start, inside);
      box(from, to);
      from[k] = start, to[k] = std::min(end, inside);
    }
  }

  /// The grid of the arrays that `shaped` told of as that of a piece in which
  /// only the axes that `l` joins are tied.  False: it is not known, or every
  /// axis but the last is tied.
  bool placed(const Layout &l, mrlang_sweep::Piece &q) {
    q.rank = rank, q.shape = shape;
    rank = 0; // told anew for the next
    int64_t entries = 1;
    for (int k = q.rank - 1; k >= 0; --k) {
      bool joins = false;
      for (int j = 0; j < 2; ++j)
        joins |= l.joint[j] > 1 && l.joint_stride[j] <= entries &&
                 entries < l.joint_stride[j] * l.joint[j];
      (joins ? q.tied : q.apart) |= 1u << k;
      entries *= q.shape[k];
    }
    q.bytes = entries * int64_t(sizeof(cx)) * 2;
    // Along the last axis alone a trip is none (`Sweep::run`).
    return (q.apart & ((1u << std::max(1, q.rank - 1)) - 1)) != 0;
  }

  /// f(first entry, count, stride, layout) on all runs of kept indices: put
  /// off where that is possible, else now.  `ahead`: it touches the entries of
  /// one array alone, in place.  `more`: so many times the bytes of two arrays.
  template <class F> void walk(const Layout &l, bool ahead, F f, double more = 1) {
    mrlang_sweep::Piece q;
    if (placed(l, q) && collecting) {
      q.pointwise = ahead;
      q.bytes = int64_t(more * double(q.bytes));
      const Layout mine = l;
      q.part = [=](const mrlang_sweep::Piece &q, int axis, int64_t lo, int64_t hi, double *) {
        part_of(mine, q, axis, lo, hi, [&](int64_t at, int64_t count, int64_t stride) {
          if (stride == 1)
            f(at, count, ONE, mine);
          else
            f(at, count, stride, mine);
        });
      };
      sweep.add(std::move(q));
      return;
    }
    flush();
    strided(l, [&](int64_t at, int64_t count, auto stride) { f(at, count, stride, l); });
  }

  /// z = the shrunk z, in place, or what that takes away: z within a ball.
  void shrink(void *z_, double t, const Layout &l, bool ball = false) {
    auto *z = static_cast<cx *>(z_);
    const real tf = static_cast<real>(t);
    walk(l, true, [=](int64_t at, int64_t count, auto stride, const Layout &l) {
      real m[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          m[i] += square<real>(z[at + o + i * stride]);
      });
      kept(m, tf, count, l, at, stride);
      const real whole = ball ? 0 : 1, sign = ball ? 1 : -1;
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          z[at + o + i * stride] = (whole + sign * m[i]) * z[at + o + i * stride];
      });
    });
  }

  /// c = t / max(|w|, t) from |w|^2: shrinking w by t leaves (1 - c) w.  The run begins at
  /// entry `at`; `part`: which number of its pairs.
  template <class S>
  static void kept(real *m, real t, int64_t count, const Layout &l, int64_t at, S stride,
                   int part = 0) {
    if (l.where) {
      real own[RUN];
      thresholds(own, t, count, l, at, stride, part);
#pragma omp simd
      for (int64_t i = 0; i < count; ++i)
        m[i] = own[i] / std::max(std::sqrt(m[i]), std::max(own[i], SMALLEST));
      return;
    }
#pragma omp simd
    for (int64_t i = 0; i < count; ++i)
      m[i] = t / std::max(std::sqrt(m[i]), t);
  }
  static constexpr real SMALLEST = std::numeric_limits<real>::min();

  /// The threshold t at each entry of a run, which lies within one copy of the factors.
  template <class S>
  static void thresholds(real *own, real t, int64_t count, const Layout &l, int64_t at, S stride,
                         int part = 0) {
    const int64_t step = (l.pairs ? 2 : 1) * int64_t(stride);
    const int64_t first = (l.pairs ? 2 : 1) * (at % l.wheres) + part;
    if (l.narrow) {
      const auto *w = static_cast<const uint16_t *>(l.where) + first;
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        const uint32_t bits = uint32_t(w[i * step]) << 16;
        float wide;
        std::memcpy(&wide, &bits, 4);
        own[i] = t * real(wide);
      }
    } else {
      const auto *w = static_cast<const float *>(l.where) + first;
#pragma omp simd
      for (int64_t i = 0; i < count; ++i)
        own[i] = t * real(w[i * step]);
    }
  }

  /// z = the shrunk w and, unless it is null, u = w - z.
  template <class W> void shrink(W w, void *z, void *u, double t, const Layout &l) {
    if (u)
      return split(w, static_cast<cx *>(z), static_cast<cx *>(u), t, l);
    gather(w, static_cast<cx *>(z), t, l,
           [](cx *z, int64_t j, auto c) { z[j] = each_by(less(1, 1, c), z[j]); });
  }

  template <class W> void split(W w, cx *z, cx *u, double t, const Layout &l) {
    gather(w, u, t, l, [=](cx *u, int64_t j, auto c) {
      const cx a = u[j];
      z[j] = each_by(less(1, 1, c), a);
      u[j] = each_by(c, a);
    });
  }

  /// to = w, and then f(to, entry, c) for c = t / max(|w|, t), or with pairs those two.
  template <class W, class F> void gather(W w, cx *to, double t, const Layout &l, F f) {
    if (l.pairs)
      gathered<true>(w, to, t, l, f);
    else
      gathered<false>(w, to, t, l, f);
  }
  template <bool Pairs, class W, class F>
  void gathered(W w, cx *to, double t, const Layout &l, F f) {
    const real tf = static_cast<real>(t);
    walk(l, false, [=](int64_t at, int64_t count, auto stride, const Layout &l) {
      real m[RUN] = {}, q[Pairs ? RUN : 1] = {};
      joint(l, [&](int64_t o) {
        const W mine = w;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const int64_t j = at + o + i * stride;
          const cx a = mine(j);
          to[j] = a;
          if constexpr (Pairs) {
            m[i] += a.x * a.x;
            q[i] += a.y * a.y;
          } else {
            m[i] += square<real>(a);
          }
        }
      });
      kept(m, tf, count, l, at, stride);
      if constexpr (Pairs)
        kept(q, tf, count, l, at, stride, 1);
      joint(l, [&](int64_t o) {
        const F mine = f;
        cx *const out = to;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          if constexpr (Pairs)
            mine(out, at + o + i * stride, cx{m[i], q[i]});
          else
            mine(out, at + o + i * stride, m[i]);
      });
    });
  }

  /// `count` entries, every `s`-th from `at` on: where they are, and how far apart.
  static std::pair<const cx *, int64_t> row(const cx *p, int64_t at, int64_t, int64_t s, cx *) {
    return {p + at, s};
  }
  static std::pair<const cx *, int64_t> row(const Halved &p, int64_t at, int64_t count, int64_t s,
                                            cx *room) {
#pragma omp simd
    for (int64_t i = 0; i < count; ++i)
      room[i] = p[at + i * s];
    return {room, 1};
  }
  static std::pair<const cx *, int64_t> row(const Packed &p, int64_t at, int64_t count, int64_t s,
                                            cx *room) {
    if (s != 1) {
      for (int64_t i = 0; i < count; ++i)
        room[i] = p[at + i * s];
      return {room, 1};
    }
    const int64_t from = p.first + at, to = from + count;
    for (int64_t i = from, end; i < to; i = end) { // of one unit each
      end = std::min(to, (i / Stored::RUN + 1) * Stored::RUN);
      const float unit = p.units[i / Stored::RUN];
      const Half *const h = p.p;
      cx *const into = room - from;
#pragma omp simd
      for (int64_t j = i; j < end; ++j)
        into[j] = {real(unit * widen(h[j].x)), real(unit * widen(h[j].y))};
    }
    return {room, 1};
  }

  /// z = the derivative of the shrinkage by t, applied to z:
  /// (1 - c) z + c p <p, z> / |p|^2 with c = t / |w| where |w| > t, and zero
  /// elsewhere.  p is the shrinkage's argument w, or, with `lift` = t, what it
  /// returned, which is as long as w less t.  To `slot`, unless negative, the
  /// derivative by t of Re <z, the shrunk w>, for z as given.  With `rest`, z less the
  /// derivative applied to it.
  /// `point`: a pointer, or `Packed`.
  template <class P>
  void tangent(void *z_, P point, double t, double lift, const Layout &l, int slot,
               bool rest = false) {
    auto *const z = static_cast<cx *>(z_);
    const real tf = static_cast<real>(t), more = static_cast<real>(lift);
    if (slot < 0)
      return walk(
          l, true,
          [=](int64_t at, int64_t count, auto stride, const Layout &l) {
            lean(z, point, tf, more, l, false, rest, at, count, stride);
          },
          sizeof(P) == sizeof(cx *) ? 1.5 : 1.25);
    flush();
    double total = 0;
    const int64_t pieces = (l.kept[1] + RUN - 1) / RUN, all = l.kept[0] * pieces;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(- : total) if (all > 1)
    for (int64_t k = 0; k < all; ++k) {
      const int64_t from = k % pieces * RUN, s = l.kept_stride[1];
      const int64_t at = k / pieces * l.kept_stride[0] + from * s;
      const int64_t count = std::min(RUN, l.kept[1] - from);
      if (s == 1)
        total -= lean(z, point, tf, more, l, true, rest, at, count, ONE);
      else
        total -= lean(z, point, tf, more, l, true, rest, at, count, s);
    }
    slots[slot] = total;
  }
  static constexpr std::integral_constant<int64_t, 1> ONE{};

  /// ... for `count` places from `at` on, every `s`-th; returns, if `summing`, the sum.
  template <class P, class S>
  static real lean(cx *z, P point, real t, real lift, const Layout &l, bool summing, bool rest,
                   int64_t at, int64_t count, S s) {
    const real whole = rest ? 0 : 1, sign = rest ? 1 : -1;
    real m[RUN] = {}, d[RUN] = {}, own[RUN], sum = 0;
    // What is unpacked for the sums stays for the result, of so many directions.
    constexpr int KEPT = 6;
    cx room[KEPT + 1][RUN];
    int n = 0;
    joint(l, [&](int64_t o) {
      const cx *const q = row(point, at + o, count, s, room[std::min(n++, KEPT)]).first;
      along<P>(s, [&](auto by) {
        const cx *const w = z + at + o;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const cx a = q[i * by], b = w[i * s];
          m[i] += a.x * a.x + a.y * a.y;
          d[i] += a.x * b.x + a.y * b.y;
        }
      });
    });
    if (l.where)
      thresholds(own, 1, count, l, at, s);
    else
      std::fill_n(own, count, real(1));
    if (summing)
#pragma omp simd reduction(+ : sum)
      for (int64_t i = 0; i < count; ++i) {
        const real length = std::sqrt(m[i]);
        const bool on = length > 0 && length + own[i] * lift > own[i] * t;
        sum += on ? own[i] * d[i] / length : real(0);
      }
#pragma omp simd
    for (int64_t i = 0; i < count; ++i) {
      const real length = std::sqrt(m[i]), size = length + own[i] * lift, off = own[i] * t;
      const bool on = length > 0 && size > off;
      const real c = on ? off / size : real(1);
      d[i] = on ? -sign * c * d[i] / m[i] : real(0);
      m[i] = whole + sign * c;
    }
    n = 0;
    joint(l, [&](int64_t o) {
      const bool there = !std::is_pointer_v<P> && n < KEPT;
      cx *const mine = room[std::min(n++, KEPT)];
      const cx *const q = there ? mine : row(point, at + o, count, s, mine).first;
      along<P>(s, [&](auto by) {
        cx *const w = z + at + o;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const cx a = q[i * by], b = w[i * s];
          w[i * s] = {m[i] * b.x + d[i] * a.x, m[i] * b.y + d[i] * a.y};
        }
      });
    });
    return sum;
  }
  /// f(how far apart the entries of a `row` of `point` are)
  template <class P, class S, class F> static void along(S s, F f) {
    if constexpr (std::is_pointer_v<P>)
      f(s);
    else
      f(std::integral_constant<int64_t, 1>{});
  }

  /// f(entry, c) for the shrinkage (1 - c) w of w by t.
  template <class W, class F> void shrunk(W w, double t, const Layout &l, F f) {
    const real tf = static_cast<real>(t);
    walk(l, false, [=](int64_t at, int64_t count, auto stride, const Layout &l) {
      real m[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          m[i] += square<real>(w[at + o + i * stride]);
      });
      kept(m, tf, count, l, at, stride);
      joint(l, [&](int64_t o) {
        const F mine = f;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          mine(at + o + i * stride, m[i]);
      });
    });
  }

  /// ... for pairs of real numbers, each with a magnitude of its own: c is two.
  template <class W, class F> void shrunk_pairs(W w, double t, const Layout &l, F f) {
    const real tf = static_cast<real>(t);
    walk(l, false, [=](int64_t at, int64_t count, auto stride, const Layout &l) {
      real m[RUN] = {}, q[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const cx a = w[at + o + i * stride];
          m[i] += a.x * a.x;
          q[i] += a.y * a.y;
        }
      });
      kept(m, tf, count, l, at, stride);
      kept(q, tf, count, l, at, stride, 1);
      joint(l, [&](int64_t o) {
        const F mine = f;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          mine(at + o + i * stride, cx{m[i], q[i]});
      });
    });
  }

  /// f(entry, {m, e}) for the derivative m w + e p of the shrinkage by t at p,
  /// applied to w: that of `tangent` with nothing written.  `after`: p is what the
  /// shrinkage returned.
  template <class W, class P, class F>
  void leaning(W w, P p, double t, bool after, const Layout &l, F f) {
    flush();
    const real tf = static_cast<real>(t);
    strided(l, [=, &l](int64_t at, int64_t count, auto stride) {
      real m[RUN] = {}, d[RUN] = {};
      joint(l, [&](int64_t o) {
#pragma omp simd
        for (int64_t i = 0; i < count; ++i) {
          const cx a = p[at + o + i * stride];
          m[i] += square<real>(a);
          d[i] += dot<real>(a, w[at + o + i * stride]);
        }
      });
      real own[RUN];
      if (l.where)
        thresholds(own, tf, count, l, at, stride);
      else
        std::fill_n(own, count, tf);
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        const real length = std::sqrt(m[i]), size = after ? length + own[i] : length;
        const bool on = length > 0 && size > own[i];
        d[i] = on ? own[i] / size * d[i] / m[i] : real(0);
        m[i] = on ? 1 - own[i] / size : real(0);
      }
      joint(l, [&](int64_t o) {
        const F mine = f;
#pragma omp simd
        for (int64_t i = 0; i < count; ++i)
          mine(at + o + i * stride, cx{m[i], d[i]});
      });
    });
  }

  /// The entries from `lo` to `hi` of a pass of common/differences.h, on the
  /// calling thread; returns their sum.  Along a row of the innermost
  /// differentiated axis the neighbours stay at the same distance, but for the
  /// first and the last entry of that axis.
  /// A lift and the derivatives behind it, a run of entries after the other for each number.
  template <class L, class P>
  static void lifted(const Derived<L, P> &pass, const Near<L::Rank> &near, int64_t from,
                     int64_t count) {
    constexpr int D = L::Rank, ALL = Derived<L, P>::ALL;
    cx b[ALL][EXACT];
    const L lift = pass.lift;
    entries<0>(0, count, nullptr, [&](int64_t j, real *) {
      lift.made(from + j, near, [&](int k, cx s) { b[k][j] = s; });
    });
    leant(pass.one, from, count, b, D);
    if constexpr (L::Strains)
      leant(pass.two, from, count, b + D, ALL - D);
    for (int k = 0; k < ALL; ++k)
      entries<0>(0, count, nullptr, [&, out = lift.out + (from + k * lift.n)](int64_t j, real *) {
        out.put(j, b[k][j]);
      });
  }
  /// See `Differences`' Tangent: of `many` numbers a place, together or apart.
  template <class P>
  static void leant(const Tangent<P> &t, int64_t from, int64_t count, cx (*b)[EXACT], int many) {
    if (t.t <= 0) {
      for (int k = 0; t.rest && k < many; ++k)
        std::fill_n(b[k], count, cx{0, 0});
      return;
    }
    if (t.apart && many > 1) {
      for (int k = 0; k < many; ++k)
        leant(t, from + k * t.n, count, b + k, 1);
      return;
    }
    cx room[10][EXACT];
    const cx *p[10];
    real m[EXACT] = {}, d[EXACT] = {}, by[EXACT];
    for (int k = 0; k < many; ++k) {
      p[k] = row(t.point, from + k * t.n, count, 1, room[k]).first;
#pragma omp simd
      for (int64_t i = 0; i < count; ++i) {
        m[i] += p[k][i].x * p[k][i].x + p[k][i].y * p[k][i].y;
        d[i] += p[k][i].x * b[k][i].x + p[k][i].y * b[k][i].y;
      }
    }
    if (t.l.where)
      thresholds(by, 1, count, t.l, from, int64_t(1));
    else
      std::fill_n(by, count, real(1));
#pragma omp simd
    for (int64_t i = 0; i < count; ++i) {
      const real length = std::sqrt(m[i]), size = length + by[i] * t.lift, own = by[i] * t.t;
      const bool on = length > 0 && size > own;
      d[i] = on ? own / size * d[i] / m[i] : real(0);
      m[i] = on ? own / size : real(1);
      d[i] = t.rest ? -d[i] : d[i];
      m[i] = t.rest ? m[i] : 1 - m[i];
    }
    for (int k = 0; k < many; ++k)
#pragma omp simd
      for (int64_t i = 0; i < count; ++i)
        b[k][i] = {m[i] * b[k][i].x + d[i] * p[k][i].x, m[i] * b[k][i].y + d[i] * p[k][i].y};
  }

  template <class P> struct Lifts : std::false_type {};
  template <class L, class P> struct Lifts<Derived<L, P>> : std::true_type {};

  template <bool Pairs, class P>
  static double stretch(const P &pass, const Grid &grid, int64_t lo, int64_t hi) {
    constexpr int D = P::Rank;
    const int64_t inner = grid.stride[D - 1], last = grid.size[D - 1], row = inner * last;
    double total = 0;
    for (int64_t i = lo, end; i < hi; i = end) {
      const int64_t place = i % row, at = place / inner;
      const bool edge = at == 0 || at == last - 1;
      end = std::min({hi, i + EXACT, i - place + (edge ? at + 1 : last - 1) * inner});
      Near<D, Pairs> beside;
      for (int k = 0; k < D; ++k)
        beside.set(k, i / grid.stride[k] % grid.size[k], grid);
      const P mine = pass;
      const Near<D, Pairs> known = beside; // unlike `beside`, never passed on by address
      if constexpr (Lifts<P>::value)
        lifted(mine, known, i, end - i);
      else
        entries<P::Out>(i, end, &total, [&](int64_t j, real *s) { mine(j, known, s); });
    }
    return total;
  }

  template <class P> void near(P pass, const Grid &grid, int64_t n, int slot) {
    if constexpr (TakesPairs<P>::value)
      if (grid.pairs)
        return nearby<true>(pass, grid, n, slot);
    nearby<false>(pass, grid, n, slot);
  }
  template <bool Pairs, class P> void nearby(P pass, const Grid &grid, int64_t n, int slot) {
    flush();
    const int64_t parts = (n + PART - 1) / PART;
    double total = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+ : total) if (parts > 1)
    for (int64_t part = 0; part < parts; ++part)
      total += stretch<Pairs>(pass, grid, part * PART, std::min(n, (part + 1) * PART));
    if (P::Out)
      slots[slot] = total;
  }

  // --- the rest -------------------------------------------------------------------------

  int low_rank(void *f, void *z, int rank, const int64_t *table, double t, void *room) {
    flush();
    using Fn = const char *(*)(void *, int, const int64_t *, float, void *, int);
    return reinterpret_cast<Fn>(f)(z, rank, table, static_cast<float>(t), room, threads) != nullptr;
  }

  int low_rank_back(void *f, void *point, int rank, const int64_t *table, double t, void *z,
                    void *room, int slot) {
    flush();
    using Fn = const char *(*)(void *, int, const int64_t *, float, void *, double *, void *, int);
    double slope = 0;
    const bool bad =
        reinterpret_cast<Fn>(f)(point, rank, table, float(t), z, &slope, room, threads);
    if (slot >= 0)
      slots[slot] = slope;
    return bad;
  }

  /// A card's way to do a level (cuda/wavelet.cu).  Here the steps join the trips.
  int levels(const Prox &, void *, void *, const int64_t *, double, bool, bool, void * = nullptr) {
    return 2;
  }
  int wavelet(void *f, void *c, int rank, const int64_t *stride, const void *steps, int64_t count,
              const float *filters, int taps, int mode) {
    using Fn = const char *(*)(void *, int, const int64_t *, const void *, int64_t, const float *,
                               int, int, int);
    if (collecting) {
      // A step along one axis: every other one is apart.
      using mrlang_wavelet::Step;
      const auto *each = static_cast<const Step *>(steps);
      std::array<int64_t, MAX_RANK> strides{};
      std::copy_n(stride, rank, strides.begin());
      const auto fn = reinterpret_cast<Fn>(f);
      for (int64_t i = 0; i < count; ++i) {
        const Step s = each[i];
        mrlang_sweep::Piece q;
        q.rank = rank;
        std::copy_n(s.extent, rank, q.shape.begin());
        q.apart = ((1u << rank) - 1) & ~(1u << s.axis);
        // What it reads or writes beyond its line: both bands.
        q.corner.size[s.axis] = s.high + mrlang_wavelet::band(int(s.n), taps, mode);
        q.bytes = int64_t(sizeof(cx)) * 2;
        for (int k = 0; k < rank; ++k)
          q.bytes *= s.extent[k];
        q.part = [=](const mrlang_sweep::Piece &, int axis, int64_t lo, int64_t hi, double *) {
          Step part = s;
          part.extent[axis] = hi - lo;
          fn(static_cast<cx *>(c) + lo * strides[axis], rank, strides.data(), &part, 1, filters,
             taps, mode, 1);
        };
        const int all = threads;
        q.alone = [=](const mrlang_sweep::Piece &) {
          fn(c, rank, strides.data(), &s, 1, filters, taps, mode, all);
        };
        sweep.add(std::move(q));
      }
      return taps == 2 || taps == 4 || taps == 8 || taps == 10 ? 0 : 1;
    }
    return reinterpret_cast<Fn>(f)(c, rank, stride, steps, count, filters, taps, mode, threads) !=
           nullptr;
  }

  /// out[(i + sign shift) mod shape] = in[i], for arrays whose last axis is
  /// contiguous.
  void roll(const void *in, const int64_t *from, void *out, const int64_t *into, int rank,
            const int64_t *shape, const int64_t *shift, int sign) {
    int64_t rows = 1;
    for (int k = 0; k < rank - 1; ++k)
      rows *= shape[k];
    if (collecting && rank > 1) {
      mrlang_sweep::Piece q;
      q.rank = rank;
      std::array<int64_t, MAX_RANK> a{}, b{}, n{}, by{};
      std::copy_n(from, rank, a.begin());
      std::copy_n(into, rank, b.begin());
      std::copy_n(shape, rank, n.begin());
      std::copy_n(shift, rank, by.begin());
      std::copy_n(shape, rank, q.shape.begin());
      q.apart = (1u << (rank - 1)) - 1;
      for (int k = 0; k < rank; ++k)
        q.turn[k] = sign * by[k];
      q.from = in, q.into = out;
      q.bytes = rows * shape[rank - 1] * int64_t(sizeof(cx)) * 2;
      q.part = [=](const mrlang_sweep::Piece &, int axis, int64_t lo, int64_t hi, double *) {
        std::array<int64_t, MAX_RANK> few = n;
        few[axis] = hi - lo;
        const int64_t some = rows / n[axis] * (hi - lo);
        for (int64_t row = 0; row < some; ++row)
          rolled(in, a.data(), out, b.data(), rank, n.data(), by.data(), sign, few.data(), axis, lo,
                 row);
      };
      sweep.add(std::move(q));
      return;
    }
    flush();
#pragma omp parallel for num_threads(threads)                                                      \
    schedule(static) if (rows * shape[rank - 1] > 2 * PART)
    for (int64_t row = 0; row < rows; ++row)
      rolled(in, from, out, into, rank, shape, shift, sign, shape, 0, 0, row);
  }

  /// out = in, arrays of one shape and strides of their own.  Where another axis
  /// is dense in the one than in the other, eight entries at a time along one of
  /// them, so that a line of the cache is read, and written, all at once.
  void carry(const cx *in, const int64_t *from, void *out, const int64_t *into,
             const int64_t *shape) {
    flush();
    constexpr int64_t LINE = 64 / sizeof(cx);
    // The dense axis of `out` last, that of `in` before it, or one of size one.
    int order[4] = {0, 1, 2, 3};
    const auto last = [&](const int64_t *stride, int end) {
      int least = -1;
      for (int k = 0; k < end; ++k)
        if (shape[order[k]] > 1 && (least < 0 || stride[order[k]] < stride[order[least]]))
          least = k;
      if (least >= 0)
        std::rotate(order + least, order + least + 1, order + end);
    };
    last(into, 4);
    if (from[order[3]] != 1)
      last(from, 3);
    int64_t n[4], a[4], b[4];
    for (int k = 0; k < 4; ++k)
      n[k] = shape[order[k]], a[k] = from[order[k]], b[k] = into[order[k]];
    cx *const to = static_cast<cx *>(out);
    const int64_t blocks = (n[3] + LINE - 1) / LINE;
#pragma omp parallel for num_threads(threads) schedule(static) if (n[0] * n[1] * n[2] * n[3] > PART)
    for (int64_t i = 0; i < n[0] * n[1]; ++i) {
      const cx *x = in + i / n[1] * a[0] + i % n[1] * a[1];
      cx *y = to + i / n[1] * b[0] + i % n[1] * b[1];
      if (a[3] == 1 && b[3] == 1) {
        for (int64_t j = 0; j < n[2]; ++j)
          std::memcpy(y + j * b[2], x + j * a[2], n[3] * sizeof(cx));
        continue;
      }
      for (int64_t k = 0; k < blocks; ++k) {
        const int64_t lo = k * LINE, hi = std::min(lo + LINE, n[3]);
        for (int64_t j = 0; j < n[2]; ++j)
          for (int64_t l = lo; l < hi; ++l)
            y[j * b[2] + l * b[3]] = x[j * a[2] + l * a[3]];
      }
    }
  }

  /// One row of `roll`: the `row`-th of those with `few` places along each
  /// axis, the first at `lo` along `axis`.
  static void rolled(const void *in, const int64_t *from, void *out, const int64_t *into, int rank,
                     const int64_t *shape, const int64_t *shift, int sign, const int64_t *few,
                     int axis, int64_t lo, int64_t row) {
    const int64_t last = shape[rank - 1];
    const int64_t s = ((sign * shift[rank - 1]) % last + last) % last;
    const cx *a = static_cast<const cx *>(in);
    cx *b = static_cast<cx *>(out);
    for (int k = rank - 2; k >= 0; --k) {
      const int64_t i = row % few[k] + (k == axis ? lo : 0);
      row /= few[k];
      a += i * from[k];
      b += ((i + sign * shift[k]) % shape[k] + shape[k]) % shape[k] * into[k];
    }
    std::memcpy(b + s, a, (last - s) * sizeof(cx));
    std::memcpy(b, a + (last - s), s * sizeof(cx));
  }
};

} // namespace

#define EXPORT extern "C" MRLANG_EXPORT

/// A card's generated kernel started from Python (common/lines.h): 0 done, -1 not
/// taken, positive a failure.
EXPORT int mrlang_lines_run(const mrlang_lines_call::Lines *l, const int64_t *args, int count,
                            void *stream, void *ends, int instead) {
  return mrlang_lines_call::run(*l, args, count, stream, ends, instead != 0);
}

/// What it can do beside filling an array nobody reads.
EXPORT int mrlang_lines_able(const mrlang_lines_call::Lines *l, const int64_t *args, int count) {
  return mrlang_lines_call::able(*l, args, count);
}

EXPORT void mrlang_cpu_adam(void *x, void *m, void *v, const void *g, const void *w, int64_t n,
                            int wide, double beta1, double beta2, double step, double eps,
                            int64_t t, int threads) {
  Cpu c{threads};
  const Unknown u{x, m, v, g, w, nullptr, n, t, {}, 0, 0, HOST_SIDE, wide, 0, 0};
  if (wide)
    moved(c, u, Gradients<double, false>{static_cast<const double *>(g), nullptr, 0},
          moments<double>(beta1, beta2, step, eps, t));
  else
    moved(c, u, Gradients<float, false>{static_cast<const float *>(g), nullptr, 0},
          moments<float>(beta1, beta2, step, eps, t));
}

EXPORT double mrlang_cpu_lanczos(const Program *A, int64_t n, int64_t iters, double most,
                                 int threads) {
  Cpu v{threads};
  return lanczos(v, *A, n, iters, most);
}

EXPORT int64_t mrlang_cpu_each(Each *f, int threads) {
  Cpu v{threads};
  return v.done(each(v, *f));
}

EXPORT int64_t mrlang_cpu_gauss_newton(Newton *f, int threads) {
  Cpu v{threads};
  return gauss_newton(v, *f);
}

EXPORT int64_t mrlang_cpu_nmapg(Smooth *f, void **buffers, int threads) {
  Cpu v{threads};
  return nmapg(v, *f, buffers);
}

EXPORT int64_t mrlang_cpu_downhill(Smooth *f, void **buffers, int threads) {
  Cpu v{threads};
  return downhill(v, *f, buffers);
}

EXPORT int64_t mrlang_cpu_descent(Descent *f, int threads) {
  Cpu v{threads};
  return v.done(descent(v, *f));
}

EXPORT int64_t mrlang_cpu_lbfgs(Lbfgs *f, int threads) {
  Cpu v{threads};
  return v.done(lbfgs(v, *f));
}

/// See Stored; arrays of single precision, in either library.
EXPORT void mrlang_cpu_halve(const void *in, void *out, int64_t n, int threads) {
  using Entry = Complex<float>;
  const Stored to(out, n);
  const Entry *x = static_cast<const Entry *>(in);
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t k = 0; k < Stored::runs(n); ++k) {
    const int64_t first = k * Stored::RUN, last = std::min(n, first + Stored::RUN);
    int32_t most = 0;
#pragma omp simd reduction(max : most)
    for (int64_t i = first; i < last; ++i)
      most = std::max(most, size_of(x[i]));
    const float unit = to.units[k] = unit_of(most), per = 1 / unit;
#pragma omp simd
    for (int64_t i = first; i < last; ++i)
      to.p[i] = {narrow(per * x[i].x), narrow(per * x[i].y)};
  }
}

EXPORT void mrlang_cpu_unhalve(void *in, void *out, int64_t n, int threads) {
  using Entry = Complex<float>;
  const Stored from(in, n);
  Entry *x = static_cast<Entry *>(out);
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t k = 0; k < Stored::runs(n); ++k) {
    const int64_t first = k * Stored::RUN, last = std::min(n, first + Stored::RUN);
    const float unit = from.units[k];
#pragma omp simd
    for (int64_t i = first; i < last; ++i)
      x[i] = {unit * widen(from.p[i].x), unit * widen(from.p[i].y)};
  }
}

EXPORT int64_t mrlang_cpu_layer(Layer *f, int threads) {
  Cpu v{threads};
  return layers(v, *f);
}

/// z = z shrunk by t in place, for a step that Python code takes.
EXPORT void mrlang_cpu_shrink(void *z, const Layout *l, double t, int threads) {
  Cpu v{threads};
  v.shrink(z, t, *l);
}

#ifdef MRLANG_SINGLE

EXPORT int64_t mrlang_cpu_gmres(const Program *a, int64_t n, int64_t width, int64_t limit,
                                double tol, Complex<double> *basis, Complex<double> *h,
                                Complex<double> *coeff, GMRESProject project,
                                GMRESStats *stats, int threads) {
  Cpu v{threads};
  return v.done(gmres(v, *a, n, width, limit, tol, basis, h, coeff, project, *stats));
}

namespace {

/// LANES voxels from i on, or `count` if there are no more.
struct Many {
  using T = mrlang::Wide;
  static constexpr int W = mrlang::LANES;
  int64_t i;
  int count;

  T get(const float *p) const {
    T v{};
    if (count == W)
      std::memcpy(&v, p + i, sizeof(v));
    else
      std::memcpy(&v, p + i, sizeof(float) * count);
    return v;
  }
  Complex<T> get(const Complex<float> *p) const {
    const float *at = &p[i].x;
    float re[W] = {}, im[W] = {};
    if (count == W)
      for (int k = 0; k < W; ++k)
        re[k] = at[2 * k], im[k] = at[2 * k + 1];
    else
      for (int k = 0; k < count; ++k)
        re[k] = at[2 * k], im[k] = at[2 * k + 1];
    Complex<T> v;
    std::memcpy(&v.x, re, sizeof(re));
    std::memcpy(&v.y, im, sizeof(im));
    return v;
  }
  void put(float *p, T v) const { std::memcpy(p + i, &v, sizeof(float) * count); }
  void put(Complex<float> *p, Complex<T> v) const {
    for (int k = 0; k < count; ++k)
      p[i + k] = {v.x[k], v.y[k]};
  }
};

struct Voxels {
  int threads;
  template <class P> void voxels(const P &pass, int64_t n) const {
#pragma omp parallel for num_threads(threads) schedule(static) if (n > 1 << 10)
    for (int64_t i = 0; i < n; i += Many::W)
      pass(Many{i, int(std::min<int64_t>(Many::W, n - i))});
  }
};

} // namespace

/// See varpro.h.
EXPORT int64_t mrlang_cpu_varpro(mrlang_varpro::Fit *f, int threads) {
  Voxels v{threads};
  return mrlang_varpro::fit(v, *f);
}

EXPORT int64_t mrlang_cpu_varpro_along(mrlang_varpro::Implicit *f, int back, int threads) {
  Voxels v{threads};
  return mrlang_varpro::along(v, *f, back);
}

#endif

#ifdef MRLANG_SINGLE

namespace {

struct Places {
  int threads;
  double sums[mrlang_small::COUNTS] = {};

  int workers() const { return threads; }
  template <class P> void places(const P &pass, int64_t from, int64_t to) {
#pragma omp parallel for num_threads(threads) schedule(static)                                     \
    reduction(+ : sums) if (to - from > 64)
    for (int64_t i = from; i < to; ++i)
      pass(i, omp_get_thread_num(), sums);
  }
  void counted(int count, double *to) const { std::copy_n(sums, count, to); }
};

} // namespace

/// See small.h.
EXPORT int64_t mrlang_cpu_small_room(const mrlang_small::Small *s, int weak, int threads) {
  Places v{threads};
  return mrlang_small::room(v, *s, weak);
}

EXPORT int64_t mrlang_cpu_small(const mrlang_small::Small *s, void *room, int weak, double *counts,
                                int threads) {
  Places v{threads};
  mrlang_small::solve(v, *s, static_cast<mrlang_small::cz *>(room), weak, counts);
  return 0;
}

#endif

/// See `mix`.  1: they moved by less than `tol`.
EXPORT int64_t mrlang_cpu_mix(Mixing *m, void **now, void **before, double tol, int threads) {
  Cpu v{threads};
  return mix(v, *m, now, before, tol);
}

/// A solver's copy between distinct numbered buffers. _native._Copy describes
/// both views in destination order. Reuse the same tiled moves as Parts and
/// wavelets, including the zero extension of an extracted block's adjoint.
struct SolverCopy {
  int64_t shape[4], from[4], into[4], shift[4];
  int64_t read, write, clear, threads;
};

EXPORT int64_t mrlang_cpu_solver_copy(const cx *in, const cx *, cx *out, cx *,
                                      const SolverCopy *copy) {
  const SolverCopy &q = *copy;
  Cpu v{static_cast<int>(q.threads)};
  if (q.clear)
    v.zero(out, q.clear);
  if (q.shift[0] || q.shift[1] || q.shift[2] || q.shift[3])
    v.roll(in, q.from, out, q.into, 4, q.shape, q.shift, 1);
  else
    v.carry(in + q.read, q.from, out + q.write, q.into, q.shape);
  return 0;
}

/// out = d in, for a `Symbol` d.  Called as a kernel is.
EXPORT int64_t mrlang_cpu_symbol(const cx *in, const cx *, cx *out, cx *, const Symbol<real> *q) {
  const Symbol<real> s = *q;
  int64_t rows = 1;
  for (int k = 0; k + 1 < s.rank; ++k)
    rows *= s.shape[k];
  const int64_t n = s.shape[s.rank - 1];
  of_kind(s, [&](auto kind) {
#pragma omp parallel for num_threads(s.threads) schedule(static) if (rows * n > PART)
    for (int64_t i = 0; i < rows; ++i) {
      real a, b;
      const real *t = s.row(i, a, b);
      const real *x = reinterpret_cast<const real *>(in + i * n);
      real *y = reinterpret_cast<real *>(out + i * n);
#pragma omp simd
      for (int64_t j = 0; j < n; ++j) {
        const real d = Symbol<real>::template of<decltype(kind)::value>(a + t[j], b + t[n + j]);
        y[2 * j] = d * x[2 * j], y[2 * j + 1] = d * x[2 * j + 1];
      }
    }
  });
  return 0;
}

/// See `Solves`: of linear systems, then of smooth energies.  Asking clears them.
EXPORT void mrlang_cpu_solves(int64_t *out) {
  linear.take(out);
  smooth.take(out + 4);
}

EXPORT int64_t mrlang_cpu_least_squares(const Program *a, const Program *ah, int64_t n, int64_t m,
                                         int64_t limit, int64_t check, double damp, double tol,
                                         int mr, double *stats, int threads) {
  Cpu v{threads};
  return v.done(least_squares(v, *a, *ah, n, m, limit, check, damp, tol, mr, stats));
}

/// Zero-start CG on a bound adjoint pair. Return this solve's iteration
/// count directly, without consuming the process-wide solver counters.
EXPORT int64_t mrlang_cpu_least_squares_cg(const Program *normal, int64_t n, int64_t limit,
                                            int64_t check, double lam, double tol, int threads) {
  Cpu v{threads};
  System system{};
  system.normal = normal;
  system.lam = lam;
  return v.done(cg(v, system, n, 0, tol, limit, check));
}
