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

#include <complex>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <finufft.h>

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

// modes: sizes with x first; kx, ky, kz: `count` coordinates each in radians
// per pixel (ky, kz may be null below their dimension).
MRLANG_EXPORT
void *mrlang_cpu_nufft_create(int dim, const int64_t *modes, int64_t count, const float *kx,
                              const float *ky, const float *kz, double tolerance,
                              double upsampling, int threads) {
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
    int ret = finufftf_setpts(entry.second, to->count, to->x.data(),
                              to->dim > 1 ? to->y.data() : nullptr,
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

  finufftf_plan plan;
  auto key = std::make_pair(adjoint ? 1 : 0, batch);
  auto found = h->plans.find(key);
  if (found != h->plans.end()) {
    plan = found->second;
  } else {
    finufft_opts opts;
    finufftf_default_opts(&opts);
    opts.nthreads = h->threads;
    opts.modeord = 0;             // centered modes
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

} // extern "C"
