// ../epg_adjoint.h on the CPU: a vector of voxels at a time, on PyTorch's
// OpenMP threads (the library is linked without an OpenMP runtime).

#include "../common/flush.h"
#include "../epg_adjoint.h"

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
  void write(const Problem &p, int which, N v) const {
    for (int part = 0; part < Traits<N>::PARTS; ++part) {
      const Lanes f = Traits<N>::part(v, part);
      float *to = p.by_tissue + (part * TISSUE + which) * p.voxels + voxel;
      for (int i = 0; i < count; ++i)
        to[i] = f[i];
    }
  }
};

template <class N, int SETS, bool SHAPED>
void adjoint(const Problem &p, int64_t groups, int threads) {
  const int64_t blocks = (p.voxels + LANES - 1) / LANES;
  const int64_t state = SETS * WHICH * p.states, kept = slots(p);
  const int64_t known = Sweep<N, SETS, SHAPED, Cpu<N>>::REMEMBERED * p.rows;
  const int64_t size = 2 * state + 2 * p.states + 2 * p.coefficients + known + kept;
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
                   p.by_train + g * totals, x + size - kept};
        Sweep<N, SETS, SHAPED, Cpu<N>> sweep{
            p, env, x, x + state, x + 2 * state, x + 2 * state + 2 * p.states,
            x + size - kept - known};
        sweep.run();
      }
  }
}

template <class N> auto pick(const Problem &p) {
  return p.sets == 1 ? adjoint<N, 1, false>
         : p.profile ? adjoint<N, 2, true>
                     : adjoint<N, 2, false>;
}

} // namespace

#define EXPORT extern "C" __attribute__((visibility("default")))

/// The gradient, or with `dual` its derivative along the directions as well.
/// `by_train` is (groups, ...) and starts at zero; its sum over the groups is
/// the result, whatever the number of threads.
EXPORT int64_t mrlang_cpu_epg_adjoint(const Problem *p, int64_t groups, int32_t dual,
                                      int64_t threads) {
  const auto run = dual ? pick<Dual<Lanes>>(*p) : pick<Lanes>(*p);
  run(*p, groups, static_cast<int>(threads));
  return 0;
}
