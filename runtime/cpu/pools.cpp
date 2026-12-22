// ../pools.h on the CPU: a voxel per lane of a vector, and the vectors shared
// among PyTorch's OpenMP threads.

#include "../pools.h"

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_pools;

namespace {

/// The voxels from `first` on; beyond the last one, that one again.
struct Vector {
  int64_t first, voxels;

  Lanes read(const float *row) const {
    float v[LANES];
    if (first + LANES <= voxels)
      std::memcpy(v, row + first, sizeof v);
    else
      for (int w = 0; w < LANES; ++w)
        v[w] = row[first + w < voxels ? first + w : voxels - 1];
    Lanes out;
    std::memcpy(&out, v, sizeof out);
    return out;
  }
  void write(float *row, const Lanes &x) const { std::memcpy(row + first, &x, sizeof x); }
  void write_held(float *row, const Lanes &x) const {
    const int64_t held = voxels - first < LANES ? voxels - first : LANES;
    std::memcpy(row + first, &x, sizeof(float) * held);
  }
};

struct Run {
  const Problem &p;

  template <class F> int64_t over(int64_t voxels, F one) const {
#pragma omp parallel for schedule(static) if (voxels > 256)
    for (int64_t first = 0; first < voxels; first += LANES)
      one(Vector{first, p.voxels});
    return 0;
  }
  template <class N, class P> int64_t operators() const {
    return over(p.padded, [&](Vector v) { mrlang_pools::operators<N, P>(p, v); });
  }
  template <class N, class P> int64_t gradient() const {
    return over(p.voxels, [&](Vector v) { mrlang_pools::gradient<N, P>(p, v); });
  }
};

} // namespace

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_pools(const Problem *p) {
  return pick<Lanes>(*p, Run{*p});
}
