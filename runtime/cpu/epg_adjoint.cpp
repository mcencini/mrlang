// ../epg_adjoint.h on the CPU: a vector of voxels at a time, on PyTorch's
// OpenMP threads (the library is linked without an OpenMP runtime).

#include "../common/flush.h"
#include "../epg_adjoint_pools.h"

#include <algorithm>
#include <memory>

using namespace mrlang_epg;

namespace {

template <class N> struct Cpu {
  static constexpr bool REMEMBERS = true;
  int64_t voxel;
  int count; // voxels in this vector
  double *totals;
  N *kept;
  int width; // entries of an interval

  static Lanes some(const float *map, int count) {
    Lanes v;
    for (int i = 0; i < LANES; ++i)
      v[i] = map[std::min(i, count - 1)];
    return v;
  }
  template <class> N read(const float *map, const float *direction) const {
    return Traits<N>::make(some(map + voxel, count),
                           direction ? some(direction + voxel, count) : Lanes{});
  }
  // A lane past the last voxel repeats it with a cotangent of zero.
  template <class> void readPair(const Problem &p, int64_t row, N &re, N &im) const {
    Lanes v[2][2] = {};
    const float *from[2] = {p.cotangent, p.cotangent_direction};
    for (int part = 0; part < 2; ++part)
      if (from[part]) {
        const float *at = from[part] + 2 * (row * p.voxels + voxel);
        for (int i = 0; i < count; ++i)
          v[part][0][i] = at[2 * i], v[part][1][i] = at[2 * i + 1];
      }
    re = Traits<N>::make(v[0][0], v[1][0]), im = Traits<N>::make(v[0][1], v[1][1]);
  }
  /// The knots around `place`, which becomes the distance from the first.
  static Lanes gather(const float *table, int64_t knots, Lanes &place, Lanes *near, Lanes *slope0,
                      Lanes *far, Lanes *slope1) {
    Lanes inside;
    Lanes *to[4] = {near, slope0, far, slope1};
    for (int i = 0; i < LANES; ++i) {
      const float last = static_cast<float>(knots - 1);
      inside[i] = place[i] <= last ? 1.0f : 0.0f;
      const float at = std::max(0.0f, std::min(place[i], last));
      const int64_t knot = std::min<int64_t>(static_cast<int64_t>(at), knots - 2);
      place[i] = at - static_cast<float>(knot);
      for (int part = 0; part < 4; ++part)
        for (int c = 0; c < 4; ++c)
          to[part][c][i] = table[8 * knot + 4 * part + c];
    }
    return inside;
  }
  static Lanes gather(const float *table, int64_t knots, Dual<Lanes> &place, Lanes *near,
                      Lanes *slope0, Lanes *far, Lanes *slope1) {
    const Lanes inside = gather(table, knots, place.v, near, slope0, far, slope1);
    place.d = place.d * inside;
    return inside;
  }
  static Lanes nearest(Lanes x) {
    const Lanes half = x - x + 0.5f;
    return __builtin_convertvector(__builtin_convertvector(x + (x < 0.0f ? -half : half), Ints),
                                   Lanes);
  }
  static Lanes wrap(Lanes x) { return x - nearest(x); }
  static Dual<Lanes> wrap(Dual<Lanes> x) { return {wrap(x.v), x.d}; }

  void keep(int64_t slot, const N *x, int components, int64_t states, int64_t held) {
    N *to = kept + slot * components * states;
    for (int c = 0; c < components; ++c)
      std::copy_n(x + c * states, held, to + c * states);
  }
  void fetch(int64_t slot, N *x, int components, int64_t states, int64_t held) {
    const N *from = kept + slot * components * states;
    for (int c = 0; c < components; ++c)
      std::copy_n(from + c * states, held, x + c * states);
  }
  void total(int64_t at, N v) {
    constexpr int PARTS = Traits<N>::PARTS;
    for (int part = 0; part < PARTS; ++part) {
      totals[at * PARTS + part] += sum_(Traits<N>::part(v, part));
    }
  }
  // The pools' operators are padded to whole vectors.
  template <class> N exchange(const Problem &p, int64_t entry) const {
    const int64_t at = entry * p.wide + voxel;
    Lanes v, d = {};
    std::memcpy(&v, p.exchange + at, sizeof v);
    if (p.exchange_direction)
      std::memcpy(&d, p.exchange_direction + at, sizeof d);
    return Traits<N>::make(v, d);
  }
  void give(const Problem &p, int64_t entry, N v) const {
    const int64_t size = p.intervals * width * p.wide;
    for (int part = 0; part < Traits<N>::PARTS; ++part) {
      float *to = p.by_exchange + part * size + entry * p.wide + voxel;
      Lanes sum;
      std::memcpy(&sum, to, sizeof sum);
      sum += Traits<N>::part(v, part);
      std::memcpy(to, &sum, sizeof sum);
    }
  }
  /// Adds to a row of (parts, rows, voxels).
  static void add(float *to, Lanes f, int count) {
    for (int i = 0; i < count; ++i)
      to[i] += f[i];
  }
  void gain(float *to, int64_t rows, int64_t voxels, int64_t row, N v) const {
    for (int part = 0; part < Traits<N>::PARTS; ++part)
      add(to + (part * rows + row) * voxels + voxel, Traits<N>::part(v, part), count);
  }
  void write(const Problem &p, int which, N v) const {
    for (int part = 0; part < Traits<N>::PARTS; ++part) {
      const Lanes f = Traits<N>::part(v, part);
      float *to = p.by_tissue + (part * TISSUE + which) * p.voxels + voxel;
      for (int i = 0; i < count; ++i)
        to[i] = f[i];
    }
  }
};

template <class N, class S>
void adjoint(const Problem &p, int64_t groups, int threads) {
  const int64_t blocks = (p.voxels + LANES - 1) / LANES;
  const int64_t state = components(p) * p.states, kept = slots(p);
  const int64_t known = S::REMEMBERED * p.rows;
  const int64_t size = 2 * state + 4 * p.states + 2 * p.coefficients + known + kept;
  const int64_t totals = (PER_ROW * p.rows + PER_SAMPLE * p.samples) * Traits<N>::PARTS;
#pragma omp parallel num_threads(threads)
  {
    const Flush flush;
    std::unique_ptr<char[]> memory(new char[size * sizeof(N) + 64]);
    N *x = reinterpret_cast<N *>((reinterpret_cast<uintptr_t>(memory.get()) + 63) & ~uintptr_t(63));
#pragma omp for schedule(dynamic)
    for (int64_t g = 0; g < groups; ++g)
      for (int64_t b = blocks * g / groups; b < blocks * (g + 1) / groups; ++b) {
        const int64_t voxel = b * LANES;
        Cpu<N> env{voxel, static_cast<int>(std::min<int64_t>(LANES, p.voxels - voxel)),
                   p.by_train + g * totals, x + size - kept, entries(p)};
        S sweep{p, env, x, x + state, x + 2 * state, x + 2 * state + 4 * p.states,
                x + size - kept - known};
        run(sweep);
      }
  }
}

template <class N> auto pick(const Problem &p) {
  using Env = Cpu<N>;
  if (p.pools == 5) // these two always with a semisolid pool
    return adjoint<N, PooledSweep<N, 5, true, Env>>;
  if (p.pools == 3)
    return adjoint<N, PooledSweep<N, 3, true, Env>>;
  if (p.pools == 2)
    return p.semisolid ? adjoint<N, PooledSweep<N, 2, true, Env>>
                       : adjoint<N, PooledSweep<N, 2, false, Env>>;
  if (p.pools == 1)
    return adjoint<N, PooledSweep<N, 1, true, Env>>;
  return p.sets == 1 ? adjoint<N, Sweep<N, 1, false, Env>>
         : p.profile ? adjoint<N, Sweep<N, 2, true, Env>>
                     : adjoint<N, Sweep<N, 2, false, Env>>;
}

} // namespace

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

#define EXPORT extern "C" MRLANG_EXPORT

/// The gradient, or with `dual` its derivative along the directions as well.
/// `by_train` is (groups, ...) and starts at zero; its sum over the groups is
/// the result, whatever the number of threads.
EXPORT int64_t mrlang_cpu_epg_adjoint(const Problem *p, int64_t groups, int32_t dual,
                                      int64_t threads) {
  const auto run = dual ? pick<Dual<Lanes>>(*p) : pick<Lanes>(*p);
  run(*p, groups, static_cast<int>(threads));
  return 0;
}
