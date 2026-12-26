// ../pulse.h on the CPU: a point per lane in single precision, one at a time
// in double, and the points shared among PyTorch's OpenMP threads.

#include "../pulse.h"

#include <omp.h>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_pulse;

namespace {

/// The points from `first` on; beyond the last one, that one again.
template <class T, class N> struct Points {
  static constexpr int WIDE = sizeof(N) / sizeof(T);
  int64_t first, points, slot, slots;
  double *totals;

  int64_t held() const { return points - first < WIDE ? points - first : WIDE; }
  static N make(const T *v) {
    N out;
    std::memcpy(&out, v, sizeof out);
    return out;
  }
  template <class F> N each(F at) const {
    T v[WIDE];
    const int64_t n = held();
    for (int w = 0; w < WIDE; ++w)
      v[w] = at(first + (w < n ? w : n - 1));
    return make(v);
  }
  N read(const T *row) const {
    if (first + WIDE <= points)
      return make(row + first);
    return each([&](int64_t i) { return row[i]; });
  }
  Complex<N> pair(const T *row) const {
    return {each([&](int64_t i) { return row[2 * i]; }),
            each([&](int64_t i) { return row[2 * i + 1]; })};
  }
  void write(T *row, const N &x) const { std::memcpy(row + first, &x, sizeof(T) * held()); }
  void addPair(T *row, const Complex<N> &x) const {
    T re[WIDE], im[WIDE];
    std::memcpy(re, &x.re, sizeof re), std::memcpy(im, &x.im, sizeof im);
    for (int w = 0; w < held(); ++w)
      row[2 * (first + w)] += re[w], row[2 * (first + w) + 1] += im[w];
  }
  // One block of states per thread, which stays in its cache.
  void keep(T *to, int64_t at, const N &x) const {
    std::memcpy(to + (slot * slots + at) * WIDE, &x, sizeof x);
  }
  N kept(const T *from, int64_t at) const { return make(from + (slot * slots + at) * WIDE); }
  void total(int64_t at, const N &x) {
    T v[WIDE];
    std::memcpy(v, &x, sizeof v);
    for (int w = 0; w < held(); ++w)
      totals[at] += v[w];
  }
};

template <class S, class N, class T> void run(const Problem<T> &p) {
  using Env = Points<T, N>;
  const int64_t slots = (p.samples + SEGMENT - 1) / SEGMENT * S::STATES;
  const int64_t numbers = p.samples * (2 * p.channels + 4);
#pragma omp parallel for schedule(static) if (p.points * p.samples > 4096)
  for (int64_t first = 0; first < p.points; first += Env::WIDE) {
    const int64_t slot = omp_get_thread_num();
    Env env{first, p.points, slot, slots, p.totals + slot * numbers};
    forward<S, N>(p, env);
    if (p.backward)
      backward<S, N>(p, env);
  }
}

template <class N, class T> int64_t pick(const Problem<T> &p) {
  p.magnetization ? run<Magnetization<N>, N>(p) : run<Spinor<N>, N>(p);
  return 0;
}

} // namespace

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_pulse(const void *p,
                                                                           int32_t twice) {
  return twice ? pick<double>(*static_cast<const Problem<double> *>(p))
               : pick<Lanes>(*static_cast<const Problem<float> *>(p));
}
