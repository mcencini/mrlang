// Non-uniform FFT on NVIDIA cards: cuFINUFFT, linked in statically.
//
// The same interface as runtime/cpu/nufft.cpp, with every pointer a device
// pointer in the calling thread's CUDA context (PyTorch's).  The coordinate
// arrays are borrowed: the caller keeps them alive as long as the handle.
//
// cuFINUFFT allocates its fine grid and sort arrays itself, per plan.  A
// handle therefore keeps at most one plan: applying the other direction, or
// another batch size, releases the previous plan first, so the card never
// holds two fine grids for one operator.  `max_batch` bounds how many
// transforms share one FFT, which is what sets the size of that grid.

#include <cstdint>
#include <mutex>
#include <string>

#include <cufinufft.h>

namespace {

struct Handle {
  int dim;
  int64_t modes[3];
  int64_t count;
  double tolerance;
  double upsampling;
  int device;
  int max_batch;
  const float *x, *y, *z;
  cufinufftf_plan plan = nullptr;
  int plan_adjoint = -1, plan_batch = -1;
  std::mutex lock;
};

thread_local std::string last_error;

} // namespace

extern "C" {

__attribute__((visibility("default")))
const char *mrlang_cuda_nufft_last_error() { return last_error.c_str(); }

__attribute__((visibility("default")))
void *mrlang_cuda_nufft_create(int dim, const int64_t *modes, int64_t count, const float *kx,
                               const float *ky, const float *kz, double tolerance,
                               double upsampling, int device, int max_batch) {
  if (dim < 1 || dim > 3) {
    last_error = "a non-uniform FFT has one to three dimensions";
    return nullptr;
  }
  auto *h = new Handle;
  h->dim = dim;
  for (int i = 0; i < 3; ++i)
    h->modes[i] = i < dim ? modes[i] : 1;
  h->count = count;
  h->tolerance = tolerance;
  h->upsampling = upsampling;
  h->device = device;
  h->max_batch = max_batch;
  h->x = kx;
  h->y = ky;
  h->z = kz;
  return h;
}

__attribute__((visibility("default")))
void mrlang_cuda_nufft_release(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (h->plan)
    cufinufftf_destroy(h->plan);
  h->plan = nullptr;
  h->plan_adjoint = h->plan_batch = -1;
}

__attribute__((visibility("default")))
void mrlang_cuda_nufft_destroy(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  if (!h)
    return;
  mrlang_cuda_nufft_release(h);
  delete h;
}

__attribute__((visibility("default")))
int mrlang_cuda_nufft_apply(void *handle, int adjoint, int batch, void *image, void *samples) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);

  if (h->plan && (h->plan_adjoint != adjoint || h->plan_batch != batch)) {
    cufinufftf_destroy(h->plan);
    h->plan = nullptr;
  }
  if (!h->plan) {
    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    opts.gpu_device_id = h->device;
    opts.modeord = 0;
    if (h->upsampling != 0.)
      opts.upsampfac = h->upsampling;
    if (h->max_batch > 0)
      opts.gpu_maxbatchsize = h->max_batch;
    int ret = cufinufftf_makeplan(adjoint ? 1 : 2, h->dim, h->modes, adjoint ? +1 : -1, batch,
                                  static_cast<float>(h->tolerance), &h->plan, &opts);
    if (ret > 1) {
      h->plan = nullptr;
      last_error = "cuFINUFFT could not make a plan (error " + std::to_string(ret) + ")";
      return ret;
    }
    ret = cufinufftf_setpts(h->plan, h->count, h->x, h->y, h->z, 0, nullptr, nullptr, nullptr);
    if (ret > 1) {
      cufinufftf_destroy(h->plan);
      h->plan = nullptr;
      last_error = "cuFINUFFT rejected the sample coordinates (error " + std::to_string(ret) + ")";
      return ret;
    }
    h->plan_adjoint = adjoint;
    h->plan_batch = batch;
  }
  int ret = cufinufftf_execute(h->plan, static_cast<cuFloatComplex *>(samples),
                               static_cast<cuFloatComplex *>(image));
  if (ret > 1) {
    last_error = "cuFINUFFT failed to execute (error " + std::to_string(ret) + ")";
    return ret;
  }
  return 0;
}

} // extern "C"
