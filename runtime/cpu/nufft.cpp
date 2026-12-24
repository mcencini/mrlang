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
// Threads are FINUFFT's own OpenMP regions.  The library is linked without
// an OpenMP runtime and binds to the one the process already has (PyTorch's),
// so the two share one pool.

#include <algorithm>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <finufft.h>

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
  std::map<std::pair<int, int>, finufftf_plan> plans; // (adjoint, batch)
  std::mutex lock;
};

thread_local std::string last_error;

// The runtime's temporaries (scratch.cpp), kept from one call to the next.
void *(*take)(uint64_t) = nullptr;
void (*give)(void *) = nullptr;
using Held = std::unique_ptr<float, void (*)(void *)>;
Held hold(int64_t entries) {
  return Held(entries ? static_cast<float *>(take(8 * entries)) : nullptr, give);
}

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

void product(bool conj, bool add, float *o, const float *a, const float *b, float s, int64_t n) {
  if (conj)
    add ? product<true, true>(o, a, b, s, n) : product<true, false>(o, a, b, s, n);
  else
    add ? product<false, true>(o, a, b, s, n) : product<false, false>(o, a, b, s, n);
}

// The same with a factor of one.
void scaled(bool add, float *o, const float *a, float s, int64_t n) {
#pragma omp simd
  for (int64_t i = 0; i < 2 * n; ++i)
    o[i] = (add ? o[i] : 0.f) + s * a[i];
}

// `rows` of `n` samples times their weights and `s`; `o` may be `a`.
void weighted(const Handle &h, bool conj, bool add, float *o, const float *a, const float *w,
              float s, int rows, int64_t n) {
  if (!w && s == 1.f && o == a)
    return;
  const int64_t blocks = (n + BLOCK - 1) / BLOCK;
#pragma omp parallel for collapse(2) schedule(static) num_threads(h.threads)
  for (int64_t c = 0; c < rows; ++c)
    for (int64_t k = 0; k < blocks; ++k) {
      const int64_t at = 2 * (c * n + k * BLOCK), m = std::min(BLOCK, n - k * BLOCK);
      if (w)
        product(conj, add, o + at, a + at, w + 2 * k * BLOCK, s, m);
      else
        scaled(add, o + at, a + at, s, m);
    }
}

// image: batch x modes; samples: batch x count.  The handle's lock is held.
int transform(Handle *h, int adjoint, int batch, std::complex<float> *image,
              std::complex<float> *samples) {
  finufftf_plan plan;
  auto key = std::make_pair(adjoint ? 1 : 0, batch);
  auto found = h->plans.find(key);
  if (found != h->plans.end()) {
    plan = found->second;
  } else {
    finufft_opts opts;
    finufftf_default_opts(&opts);
    opts.nthreads = h->threads;
    opts.modeord = 0; // centered modes
    opts.showwarn = 0;
    opts.allow_eps_too_small = 1; // plan at what single precision reaches
    if (h->upsampling != 0.)
      opts.upsampfac = h->upsampling;
    int ret = finufftf_makeplan(adjoint ? 1 : 2, h->dim, h->modes, adjoint ? +1 : -1, batch,
                                static_cast<float>(h->tolerance), &plan, &opts);
    if (ret > 1) {
      last_error = "FINUFFT could not make a plan (error " + std::to_string(ret) + ")";
      return ret;
    }
    ret = finufftf_setpts(plan, h->count, h->x.data(), h->dim > 1 ? h->y.data() : nullptr,
                          h->dim > 2 ? h->z.data() : nullptr, 0, nullptr, nullptr, nullptr);
    if (ret > 1) {
      finufftf_destroy(plan);
      last_error = "FINUFFT rejected the sample coordinates (error " + std::to_string(ret) + ")";
      return ret;
    }
    h->plans.emplace(key, plan);
  }

  int ret = finufftf_execute(plan, samples, image);
  if (ret > 1) {
    last_error = "FINUFFT failed to execute (error " + std::to_string(ret) + ")";
    return ret;
  }
  return 0;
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
  for (auto &entry : h->plans)
    finufftf_destroy(entry.second);
  delete h;
}

// The plans of `from`, pointed at the samples of `to` and handed to it.
//
// As bartorch's side_retarget (src/csrc/substitute/nufft_finufft.c): making a
// plan is the large allocation, and another trajectory with the same number
// of samples on the same grid is what a plan is made for, so the points are
// replaced and the plan is kept, which is what setpts is for.  Returns the
// number of plans handed over; 0 where the two differ in anything a plan is
// made from, or `to` has plans of its own.
MRLANG_EXPORT
int mrlang_cpu_nufft_take(void *to_handle, void *from_handle) {
  auto *to = static_cast<Handle *>(to_handle);
  auto *from = static_cast<Handle *>(from_handle);
  if (!to || !from || to == from)
    return 0;
  std::scoped_lock guard(to->lock, from->lock);
  bool same = to->dim == from->dim && to->count == from->count &&
              to->tolerance == from->tolerance && to->upsampling == from->upsampling &&
              to->threads == from->threads;
  for (int i = 0; i < 3; ++i)
    same = same && to->modes[i] == from->modes[i];
  if (!same || !to->plans.empty())
    return 0;
  int moved = 0;
  for (auto &entry : from->plans) {
    int ret =
        finufftf_setpts(entry.second, to->count, to->x.data(), to->dim > 1 ? to->y.data() : nullptr,
                        to->dim > 2 ? to->z.data() : nullptr, 0, nullptr, nullptr, nullptr);
    if (ret > 1) {
      finufftf_destroy(entry.second);
      continue;
    }
    to->plans.emplace(entry.first, entry.second);
    ++moved;
  }
  from->plans.clear();
  return moved;
}

// image: batch x modes (C order, x last); samples: batch x count.
MRLANG_EXPORT
int mrlang_cpu_nufft_apply(void *handle, int adjoint, int batch, std::complex<float> *image,
                           std::complex<float> *samples) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return transform(h, adjoint, batch, image, samples);
}

// Transforms of one image times the maps of the coils, or their adjoint, with the
// weights and the scale, as nufft_sense.cu makes them on a card (`room` and
// `stream` are not used).  FINUFFT takes images and samples as they are, so those
// of the coils are held for the call, but of no more than these.
MRLANG_EXPORT
int mrlang_cpu_nufft_sense(void *handle, const MrlangTransform *how) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  const int coils = how->transforms;
  const int64_t voxels = h->modes[0] * h->modes[1] * h->modes[2], count = h->count;
  const int64_t blocks = (voxels + BLOCK - 1) / BLOCK;
  const auto *maps = static_cast<const float *>(how->maps);
  const auto *weights = static_cast<const float *>(how->weights);
  auto *image = static_cast<float *>(how->image), *samples = static_cast<float *>(how->samples);
  // Samples have a place of their own where the caller's must stay as they are.
  const bool apart = how->adjoint ? weights || how->scale != 1.f : how->add;
  if (!take) {
    last_error = "no memory was handed over (mrlang_cpu_nufft_set_memory)";
    return 1;
  }
  const Held images = hold(voxels * coils), held = hold(apart ? count * coils : 0);
  if (!images || (apart && !held)) {
    last_error = "not enough memory for the images of the coils";
    return 1;
  }
  float *between = apart ? held.get() : samples;
  auto run = [&] {
    return transform(h, how->adjoint, coils, reinterpret_cast<std::complex<float> *>(images.get()),
                     reinterpret_cast<std::complex<float> *>(between));
  };
  if (how->adjoint) {
    if (apart)
      weighted(*h, true, false, between, samples, weights, how->scale, coils, count);
    if (int failed = run())
      return failed;
#pragma omp parallel for schedule(static) num_threads(h->threads)
    for (int64_t k = 0; k < blocks; ++k)
      for (int c = 0; c < coils; ++c) {
        const int64_t at = 2 * (c * voxels + k * BLOCK), m = std::min(BLOCK, voxels - k * BLOCK);
        product(true, how->add || c, image + 2 * k * BLOCK, images.get() + at, maps + at, 1.f, m);
      }
    return 0;
  }
#pragma omp parallel for collapse(2) schedule(static) num_threads(h->threads)
  for (int64_t c = 0; c < coils; ++c)
    for (int64_t k = 0; k < blocks; ++k) {
      const int64_t at = 2 * (c * voxels + k * BLOCK), m = std::min(BLOCK, voxels - k * BLOCK);
      product(false, false, images.get() + at, image + 2 * k * BLOCK, maps + at, 1.f, m);
    }
  if (int failed = run())
    return failed;
  weighted(*h, false, how->add, samples, between, weights, how->scale, coils, count);
  return 0;
}

} // extern "C"
