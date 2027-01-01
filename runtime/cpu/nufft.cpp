// Non-uniform FFT on the CPU: FINUFFT, linked in statically.
//
// One handle holds the sample coordinates and the FINUFFT plans made for
// them, one per direction and batch size, so repeated applications pay for
// sorting the points once.  Conventions are those of the rest of mrlang:
// centered images, C order with x the last axis, single precision.
//
//   forward (FINUFFT type 2):  y_j = sum_r x[r] exp(-i k_j . r)
//   adjoint (FINUFFT type 1):  x[r] = sum_j y_j exp(+i k_j . r)
//
// with k_j in radians per pixel.  Scaling is left to the caller.
//
// The FFT is the runtime's (finufft_fft.h): oneMKL or DUCC0, as chosen at load.
//
// A plan's three steps are driven from here rather than by finufft_execute.  Its
// step between the image and the fine grid runs on one thread a transform, and
// clears the grid on one: with a transform at a time, the coils of a volume, that
// was a sixth of the time on 4 cores, and grows with their number.  Here every
// thread has rows of it, and the coil maps are applied in the same pass, so that
// no coil image is stored, as nufft_callbacks.cu does it on a card.
//
// Threads are FINUFFT's own OpenMP regions.  The library is linked without
// an OpenMP runtime and binds to the one the process already has (PyTorch's),
// so the two share one pool.

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <finufft.h>
#include <finufft/plan.hpp>

#include "../cuda/lines/samples.h"
#include "../cuda/nufft_call.h"
#include "finufft_fft.h"

mrlang_fft::Strided mrlang_fft::strided[2] = {nullptr, nullptr};

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

namespace {

struct Handle {
  int dim;
  int64_t modes[3];
  int64_t count;
  double tolerance;
  double upsampling;
  int threads;
  std::vector<float> x, y, z;
  finufftf_plan plan = nullptr; // of both directions and any number of transforms
  std::mutex lock;
};

bool same_setup(const Handle *to, const Handle *from) {
  bool same = to->dim == from->dim && to->count == from->count &&
              to->tolerance == from->tolerance && to->upsampling == from->upsampling &&
              to->threads == from->threads;
  for (int i = 0; i < 3; ++i)
    same = same && to->modes[i] == from->modes[i];
  return same;
}

bool same_points(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() &&
         (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}

thread_local std::string last_error;

// The runtime's temporaries (scratch.cpp), kept from one call to the next.
void *(*take)(uint64_t) = nullptr;
void (*give)(void *) = nullptr;
using Held = std::unique_ptr<float, void (*)(void *)>;
Held hold(int64_t entries) {
  return Held(entries ? static_cast<float *>(take(8 * entries)) : nullptr, give);
}

int point(finufftf_plan plan, Handle &h) {
  return finufftf_setpts(plan, h.count, h.x.data(), h.dim > 1 ? h.y.data() : nullptr,
                         h.dim > 2 ? h.z.data() : nullptr, 0, nullptr, nullptr, nullptr);
}

// Points of the fine grids that are held at once, beyond one grid: 8 MiB.
constexpr int64_t TOGETHER = 1 << 20;

// Entries a thread takes at once: with their factors they stay in its cache.
constexpr int64_t BLOCK = 1 << 13;

// o = s a b or s a conj(b), or added to what o holds.
template <bool CONJ, bool ADD>
void product(float *o, const float *a, const float *b, float s, int64_t n) {
#pragma omp simd
  for (int64_t i = 0; i < 2 * n; i += 2) {
    const float br = s * b[i], bi = (CONJ ? -s : s) * b[i + 1];
    const float re = a[i] * br - a[i + 1] * bi, im = a[i] * bi + a[i + 1] * br;
    o[i] = ADD ? o[i] + re : re;
    o[i + 1] = ADD ? o[i + 1] + im : im;
  }
}

// The same with a real factor for each entry, and `b` or nothing.
template <bool CONJ, bool ADD>
void product(float *o, const float *a, const float *b, const float *f, float s, int64_t n) {
  if (!b) {
#pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
      const float w = s * f[i];
      o[2 * i] = (ADD ? o[2 * i] : 0.f) + w * a[2 * i];
      o[2 * i + 1] = (ADD ? o[2 * i + 1] : 0.f) + w * a[2 * i + 1];
    }
    return;
  }
#pragma omp simd
  for (int64_t i = 0; i < n; ++i) {
    const float w = s * f[i], br = w * b[2 * i], bi = (CONJ ? -w : w) * b[2 * i + 1];
    const float re = a[2 * i] * br - a[2 * i + 1] * bi, im = a[2 * i] * bi + a[2 * i + 1] * br;
    o[2 * i] = ADD ? o[2 * i] + re : re;
    o[2 * i + 1] = ADD ? o[2 * i + 1] + im : im;
  }
}

// A row from a strided map bank. Full precision uses the existing vectorized
// product; pairs widen only the values being used, with no map temporary.
template <bool CONJ, bool ADD>
void mapped(float *o, const float *a, const void *maps, const MrlangMapLayout &layout,
            int c, int j, int64_t at, const float *f, float s, int64_t n) {
  const int64_t first = c * layout.coil + j * layout.set + at;
  if (!layout.pairs) {
    product<CONJ, ADD>(o, a, static_cast<const float *>(maps) + 2 * first, f, s, n);
    return;
  }
  const auto *pairs = static_cast<const uint16_t *>(maps) + 2 * first;
#pragma omp simd
  for (int64_t i = 0; i < n; ++i) {
    const float w = s * f[i];
    const float br = w * mrlang_nufft_maps::widen(pairs[2 * i]);
    const float bi = (CONJ ? -w : w) * mrlang_nufft_maps::widen(pairs[2 * i + 1]);
    const float re = a[2 * i] * br - a[2 * i + 1] * bi;
    const float im = a[2 * i] * bi + a[2 * i + 1] * br;
    o[2 * i] = ADD ? o[2 * i] + re : re;
    o[2 * i + 1] = ADD ? o[2 * i + 1] + im : im;
  }
}

// `rows` of `n` samples times their weights and `s`; `o` may be `a`.
void weighted(int threads, bool conj, bool add, float *o, const float *a, const float *w, float s,
              int rows, int64_t n) {
  if (!w && s == 1.f && o == a)
    return;
  const int64_t blocks = (n + BLOCK - 1) / BLOCK;
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
  for (int64_t c = 0; c < rows; ++c)
    for (int64_t k = 0; k < blocks; ++k) {
      const int64_t at = 2 * (c * n + k * BLOCK), m = std::min(BLOCK, n - k * BLOCK);
      const float *v = w ? w + 2 * k * BLOCK : nullptr;
      if (!w) {
#pragma omp simd
        for (int64_t i = 0; i < 2 * m; ++i)
          o[at + i] = (add ? o[at + i] : 0.f) + s * a[at + i];
      } else if (conj)
        add ? product<true, true>(o + at, a + at, v, s, m)
            : product<true, false>(o + at, a + at, v, s, m);
      else
        add ? product<false, true>(o + at, a + at, v, s, m)
            : product<false, false>(o + at, a + at, v, s, m);
    }
}

} // namespace

// Named a friend of FINUFFT's plan by tools/build_nufft.py, as mrlang_sense is of
// cuFINUFFT's.
struct mrlang_steps {
  using Plan = FINUFFT_PLAN_T<float>;
  const Plan &plan;
  int threads;
  int64_t n[3], grid[3], voxels, points;
  std::vector<float> inverse[3]; // of the kernel's transform, by place in the image

  mrlang_steps(const Handle &h)
      : plan(*reinterpret_cast<const Plan *>(h.plan)), threads(h.threads), voxels(plan.N()),
        points(plan.nf()) {
    for (int d = 0; d < 3; ++d) {
      n[d] = h.modes[d], grid[d] = plan.m.nfdim[d];
      inverse[d].assign(n[d], 1.f);
      for (int64_t i = 0; d < h.dim && i < n[d]; ++i)
        inverse[d][i] = 1.f / plan.m.phiHat[d][std::abs(i - n[d] / 2)];
    }
  }

  // Only the spreading.  FINUFFT takes arrays that it does not write to as others.
  static int read(const Handle &h, const void *fine, void *samples) {
    return reinterpret_cast<const Plan *>(h.plan)->interpSorted(
        static_cast<float *>(const_cast<void *>(fine)), static_cast<float *>(samples));
  }
  static int spread(const Handle &h, const void *samples, void *fine) {
    return reinterpret_cast<const Plan *>(h.plan)->spreadSorted(
        static_cast<float *>(fine), static_cast<float *>(const_cast<void *>(samples)));
  }

  // The place in the image of a place on the grid along an axis, or -1.
  int64_t place(int d, int64_t g) const {
    const int64_t half = n[d] / 2;
    return g < n[d] - half ? g + half : g >= grid[d] - half ? g - (grid[d] - half) : -1;
  }

  // The images, or the map contraction, onto cleared grids.
  void spread_out(float *fine, const float *image, const void *maps,
                  const MrlangMapLayout &layout, int count) const {
    const int64_t half = n[0] / 2, low = n[0] - half;
#pragma omp parallel for collapse(3) schedule(static) num_threads(threads)
    for (int c = 0; c < count; ++c)
      for (int64_t z = 0; z < grid[2]; ++z)
        for (int64_t y = 0; y < grid[1]; ++y) {
          float *row = fine + 2 * (grid[0] * (y + grid[1] * z) + c * points);
          const int64_t iy = place(1, y), iz = place(2, z);
          if (iy < 0 || iz < 0) {
            std::fill(row, row + 2 * grid[0], 0.f);
            continue;
          }
          const int64_t at = n[0] * (iy + n[1] * iz);
          const float s = inverse[1][iy] * inverse[2][iz], *f = inverse[0].data();
          float *end = row + 2 * (grid[0] - half);
          std::fill(row + 2 * low, end, 0.f);
          if (!maps) {
            const float *x = image + 2 * (at + c * voxels);
            product<false, false>(row, x + 2 * half, nullptr, f + half, s, low);
            product<false, false>(end, x, nullptr, f, s, half);
            continue;
          }
          const float *x = image + 2 * at;
          mapped<false, false>(row, x + 2 * half, maps, layout, c, 0, at + half, f + half, s, low);
          mapped<false, false>(end, x, maps, layout, c, 0, at, f, s, half);
          for (int j = 1; j < layout.sets; ++j) {
            x = image + 2 * (at + j * layout.image);
            mapped<false, true>(row, x + 2 * half, maps, layout, c, j, at + half, f + half, s, low);
            mapped<false, true>(end, x, maps, layout, c, j, at, f, s, half);
          }
        }
  }

  template <bool ADD> void row_back(float *x, const float *row, const void *maps,
                                    const MrlangMapLayout &layout, int c, int j,
                                    int64_t at, float s) const {
    const int64_t half = n[0] / 2;
    const float *f = inverse[0].data();
    if (!maps) {
      product<true, ADD>(x + 2 * half, row, nullptr, f + half, s, n[0] - half);
      product<true, ADD>(x, row + 2 * (grid[0] - half), nullptr, f, s, half);
      return;
    }
    mapped<true, ADD>(x + 2 * half, row, maps, layout, c, j, at + half, f + half, s, n[0] - half);
    mapped<true, ADD>(x, row + 2 * (grid[0] - half), maps, layout, c, j, at, f, s, half);
  }

  // Back to an image each, or to every input set summed over conjugate maps.
  void gather(const float *fine, float *image, const void *maps, const MrlangMapLayout &layout,
              int count, float scale, bool add) const {
    const int images = maps ? layout.sets : count, sum = maps ? count : 1;
#pragma omp parallel for collapse(3) schedule(static) num_threads(threads)
    for (int j = 0; j < images; ++j)
      for (int64_t iz = 0; iz < n[2]; ++iz)
        for (int64_t iy = 0; iy < n[1]; ++iy) {
          const int64_t at = n[0] * (iy + n[1] * iz);
          const int64_t y = iy < n[1] / 2 ? iy - n[1] / 2 + grid[1] : iy - n[1] / 2;
          const int64_t z = iz < n[2] / 2 ? iz - n[2] / 2 + grid[2] : iz - n[2] / 2;
          const float s = scale * inverse[1][iy] * inverse[2][iz];
          const int first = maps ? 0 : j;
          float *x = image + 2 * (at + j * (maps ? layout.image : voxels));
          for (int k = first; k < first + sum; ++k) {
            const float *row = fine + 2 * (grid[0] * (y + grid[1] * z) + k * points);
            if (add || k > first)
              row_back<true>(x, row, maps, layout, k, j, at, s);
            else
              row_back<false>(x, row, maps, layout, k, j, at, s);
          }
        }
  }

  int run(const MrlangTransform &how) const {
    const int64_t count = plan.m.nj;
    // Several small grids at once keep the threads busy; a large one does alone.
    const int most = int(std::max<int64_t>(1, std::min<int64_t>(threads, TOGETHER / points)));
    const int step = std::min(how.transforms, most);
    const bool adjoint = how.adjoint, weigh = how.weights || how.scale != 1.f;
    // Samples have a place of their own where the caller's must stay as they are.
    const bool apart = adjoint ? how.weights != nullptr : how.add;
    const Held fine = hold(points * step), held = hold(apart ? count * step : 0);
    if (!fine || (apart && !held)) {
      last_error = "not enough memory for the oversampled grid";
      return 1;
    }
    const auto *maps = static_cast<const char *>(how.maps);
    const auto *weights = static_cast<const float *>(how.weights);
    auto *grids = reinterpret_cast<std::complex<float> *>(fine.get());
    for (int c = 0; c < how.transforms; c += step) {
      const int m = std::min(step, how.transforms - c);
      auto *image = static_cast<float *>(how.image) + (maps ? 0 : 2 * voxels * c);
      auto *samples = static_cast<float *>(how.samples) + 2 * count * c;
      const void *map = maps ? maps + how.layout.coil * c * (how.layout.pairs ? 4 : 8) : nullptr;
      float *given = apart ? held.get() : samples;
      if (adjoint) {
        if (apart)
          weighted(threads, true, false, given, samples, weights, 1.f, m, count);
        plan.spreadSorted(fine.get(), given, m);
        plan.do_fft(grids, m, true);
        gather(fine.get(), image, map, how.layout, m, how.scale, how.add || (maps && c));
        continue;
      }
      spread_out(fine.get(), image, map, how.layout, m);
      plan.do_fft(grids, m, false);
      for (int k = 0; k < m; ++k)
        plan.interpSorted(fine.get() + 2 * points * k, given + 2 * count * k);
      if (apart || weigh)
        weighted(threads, false, how.add, samples, given, weights, how.scale, m, count);
    }
    return 0;
  }
};

namespace {

// The plan of a handle whose lock is held, made on first use.
int planned(Handle *h) {
  if (!h->plan) {
    finufft_opts opts;
    finufftf_default_opts(&opts);
    opts.nthreads = h->threads;
    opts.modeord = 0; // centered modes
    opts.showwarn = 0;
    opts.allow_eps_too_small = 1; // plan at what single precision reaches
    if (h->upsampling != 0.)
      opts.upsampfac = h->upsampling;
    int ret = finufftf_makeplan(2, h->dim, h->modes, -1, 1, static_cast<float>(h->tolerance),
                                &h->plan, &opts);
    if (ret > 1) {
      h->plan = nullptr;
      last_error = "FINUFFT could not make a plan (error " + std::to_string(ret) + ")";
      return ret;
    }
    ret = point(h->plan, *h);
    if (ret > 1) {
      finufftf_destroy(h->plan);
      h->plan = nullptr;
      last_error = "FINUFFT rejected the sample coordinates (error " + std::to_string(ret) + ")";
      return ret;
    }
  }
  return 0;
}

// The handle's lock is held.
int transform(Handle *h, const MrlangTransform &how) {
  if (!take) {
    last_error = "no memory was handed over (mrlang_cpu_nufft_set_memory)";
    return 1;
  }
  const int failed = planned(h);
  return failed ? failed : mrlang_steps(*h).run(how);
}

// The samples' side of a product (samples.h): the spreading alone, of one image.  The plan is
// only read, so several threads may each have an image.  Weights, sums and all else are the
// caller's (called.cuh).
int gathered(void *self, const void *weights, const void *row, int64_t, const void *grid,
             void *samples, int add, void *) {
  if (weights || row || add || !static_cast<const Handle *>(self)->plan)
    return 1;
  return mrlang_steps::read(*static_cast<const Handle *>(self), grid, samples);
}

int spread(void *self, const void *weights, const void *row, int64_t, const void *samples,
           void *grid, void *) {
  if (weights || row || !static_cast<const Handle *>(self)->plan)
    return 1;
  return mrlang_steps::spread(*static_cast<const Handle *>(self), samples, grid);
}

} // namespace

extern "C" {

#ifdef MRLANG_FOREIGN_OPENMP
// zig's compiler ends a dynamically scheduled loop with a call that older
// OpenMP runtimes, PyTorch's among them, do not have; it has nothing to do.
void __kmpc_dispatch_deinit(void *, int32_t) {}
#endif

MRLANG_EXPORT
const char *mrlang_cpu_nufft_last_error() { return last_error.c_str(); }

// The runtime's FFT (mrlang_cpu_fft_strided_f32, _f64), which plans run on.
MRLANG_EXPORT
void mrlang_cpu_nufft_set_fft(void *f32, void *f64) {
  mrlang_fft::strided[0] = reinterpret_cast<mrlang_fft::Strided>(f32);
  mrlang_fft::strided[1] = reinterpret_cast<mrlang_fft::Strided>(f64);
}

// The runtime's mrlang_take and mrlang_give.
MRLANG_EXPORT
void mrlang_cpu_nufft_set_memory(void *taker, void *giver) {
  take = reinterpret_cast<void *(*)(uint64_t)>(taker);
  give = reinterpret_cast<void (*)(void *)>(giver);
}

// modes: sizes with x first; kx, ky, kz: `count` coordinates each in radians
// per pixel (ky, kz may be null below their dimension).
MRLANG_EXPORT
void *mrlang_cpu_nufft_create(int dim, const int64_t *modes, int64_t count, const float *kx,
                              const float *ky, const float *kz, double tolerance, double upsampling,
                              int threads) {
  if (dim < 1 || dim > 3) {
    last_error = "a non-uniform FFT has one to three dimensions";
    return nullptr;
  }
  if (!mrlang_fft::strided[0]) {
    last_error = "no FFT was handed over (mrlang_cpu_nufft_set_fft)";
    return nullptr;
  }
  auto *h = new Handle;
  h->dim = dim;
  for (int i = 0; i < 3; ++i)
    h->modes[i] = i < dim ? modes[i] : 1;
  h->count = count;
  h->tolerance = tolerance;
  h->upsampling = upsampling;
  h->threads = threads;
  h->x.assign(kx, kx + count);
  if (dim > 1)
    h->y.assign(ky, ky + count);
  if (dim > 2)
    h->z.assign(kz, kz + count);
  return h;
}

MRLANG_EXPORT
void mrlang_cpu_nufft_destroy(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  if (!h)
    return;
  if (h->plan)
    finufftf_destroy(h->plan);
  delete h;
}

// What a product of passes is told of the samples: how they are read and spread, and the
// grid.  FINUFFT has k = 0 in its middle, where a centred transform has it; the signs that take
// it there from a transform that is not are left out of `lines`, the kernel's transform along
// each axis, z first, at 0 to n / 2 steps from the middle, one axis after the other.
MRLANG_EXPORT
int mrlang_cpu_nufft_samples(void *handle, MrlangSamples *to, float *lines) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (const int failed = planned(h))
    return failed;
  const mrlang_steps steps(*h);
  *to = {h, gathered, spread, h->count, {steps.grid[2], steps.grid[1], steps.grid[0]}, nullptr, nullptr, nullptr};
  for (int d = h->dim - 1; lines && d >= 0; --d)
    for (int64_t i = 0; i <= h->modes[d] / 2; ++i)
      *lines++ = (i & 1 ? -1.f : 1.f) / steps.inverse[d][h->modes[d] / 2 - i];
  return 0;
}

// The plan of `from`, pointed at the samples of `to` and handed to it.
//
// A renewal can keep the earlier plan only if its actual inputs are
// unchanged. Compare the immutable native copies, including through writes
// to the same storage. Unlike take(), this never changes either handle.
MRLANG_EXPORT
int mrlang_cpu_nufft_matches(void *to_handle, void *from_handle) {
  auto *to = static_cast<Handle *>(to_handle);
  auto *from = static_cast<Handle *>(from_handle);
  if (!to || !from || to == from)
    return 0;
  std::scoped_lock guard(to->lock, from->lock);
  return !to->plan && from->plan && same_setup(to, from) &&
         same_points(to->x, from->x) && same_points(to->y, from->y) &&
         same_points(to->z, from->z);
}

// As bartorch's side_retarget (src/csrc/substitute/nufft_finufft.c): making a
// plan is the large allocation, and another trajectory with the same number
// of samples on the same grid is what a plan is made for, so the points are
// replaced and the plan is kept, which is what setpts is for.  Returns 1; or 0
// where the two differ in anything a plan is made from, `from` has none or `to`
// has one of its own.
MRLANG_EXPORT
int mrlang_cpu_nufft_take(void *to_handle, void *from_handle) {
  auto *to = static_cast<Handle *>(to_handle);
  auto *from = static_cast<Handle *>(from_handle);
  if (!to || !from || to == from)
    return 0;
  std::scoped_lock guard(to->lock, from->lock);
  if (!same_setup(to, from) || to->plan || !from->plan)
    return 0;
  std::swap(to->plan, from->plan);
  if (point(to->plan, *to) > 1) {
    finufftf_destroy(to->plan);
    to->plan = nullptr;
    return 0;
  }
  return 1;
}

// image: batch x modes (C order, x last); samples: batch x count.
MRLANG_EXPORT
int mrlang_cpu_nufft_apply(void *handle, int adjoint, int batch, std::complex<float> *image,
                           std::complex<float> *samples) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return transform(h, {adjoint, 0, batch, image, samples, nullptr, nullptr, 1.f, nullptr, nullptr, {}});
}

// Transforms of one image times the maps of the coils, or their adjoint, with the
// weights and the scale, as nufft_sense.cu makes them on a card (`room` and
// `stream` are not used).
MRLANG_EXPORT
int mrlang_cpu_nufft_sense(void *handle, const MrlangTransform *how) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return transform(h, *how);
}

} // extern "C"
