// Non-uniform FFT on NVIDIA cards: cuFINUFFT, linked in statically.
//
// The same interface as runtime/cpu/nufft.cpp, with every pointer a device
// pointer in the calling thread's CUDA context (PyTorch's).  The coordinate
// arrays are borrowed: the caller keeps them alive as long as the handle.
//
// cuFINUFFT allocates its fine grid and sort arrays itself, per plan.  A
// handle keeps one plan per direction, because remaking a plan costs several
// transforms (measured: alternating forward and adjoint took 16.5 ms a pair
// with one plan, 3.6 ms with two).  With `single_plan` it keeps only the
// plan last used, so the card never holds two fine grids for one operator.
// A plan for another batch size replaces the one of its direction.
// `max_batch` bounds how many transforms share one FFT, which is what sets
// the size of the fine grid.

#include <cstdint>
#include <mutex>
#include <string>

#include <cufinufft.h>

int mrlang_sense_execute(void *plan, int adjoint, void *image, void *samples, const void *maps,
                         const void *weights, float scale, std::string &error);

namespace {

struct Handle {
  int dim;
  int64_t modes[3];
  int64_t count;
  double tolerance;
  double upsampling;
  int device;
  int max_batch;
  int single_plan;
  const float *x, *y, *z;
  cufinufftf_plan plans[2] = {nullptr, nullptr}; // forward, adjoint
  int batches[2] = {-1, -1};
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
                               double upsampling, int device, int max_batch,
                               int single_plan) {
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
  h->single_plan = single_plan;
  h->x = kx;
  h->y = ky;
  h->z = kz;
  return h;
}

static void drop(Handle *h, int which) {
  if (h->plans[which])
    cufinufftf_destroy(h->plans[which]);
  h->plans[which] = nullptr;
  h->batches[which] = -1;
}

__attribute__((visibility("default")))
void mrlang_cuda_nufft_release(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  drop(h, 0);
  drop(h, 1);
}

// The plans of `from`, pointed at the samples of `to` and handed to it, so
// that items taking turns on the card keep one plan and its fine grid instead
// of freeing and making one at every turn.  As bartorch's side_retarget
// (src/csrc/substitute/nufft_finufft.c).  Returns the number handed over; 0
// where the two differ in anything a plan is made from, or `to` has its own.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_take(void *to_handle, void *from_handle) {
  auto *to = static_cast<Handle *>(to_handle);
  auto *from = static_cast<Handle *>(from_handle);
  if (!to || !from || to == from)
    return 0;
  std::scoped_lock guard(to->lock, from->lock);
  bool same = to->dim == from->dim && to->count == from->count &&
              to->tolerance == from->tolerance && to->upsampling == from->upsampling &&
              to->device == from->device && to->max_batch == from->max_batch &&
              to->single_plan == from->single_plan;
  for (int i = 0; i < 3; ++i)
    same = same && to->modes[i] == from->modes[i];
  if (!same || to->plans[0] || to->plans[1])
    return 0;
  int moved = 0;
  for (int which = 0; which < 2; ++which) {
    cufinufftf_plan plan = from->plans[which];
    if (!plan)
      continue;
    int ret = cufinufftf_setpts(plan, to->count, to->x, to->y, to->z, 0, nullptr, nullptr, nullptr);
    if (ret > 1) {
      cufinufftf_destroy(plan);
    } else {
      to->plans[which] = plan;
      to->batches[which] = from->batches[which];
      ++moved;
    }
    from->plans[which] = nullptr;
    from->batches[which] = -1;
  }
  return moved;
}

__attribute__((visibility("default")))
void mrlang_cuda_nufft_destroy(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  if (!h)
    return;
  mrlang_cuda_nufft_release(h);
  delete h;
}

} // extern "C"

// The plan of a direction for `batch` transforms, made on first use.
static int ensure(Handle *h, int adjoint, int batch) {
  int which = adjoint ? 1 : 0;
  if (h->single_plan)
    drop(h, 1 - which);
  if (h->plans[which] && h->batches[which] != batch)
    drop(h, which);
  if (!h->plans[which]) {
    cufinufft_opts opts;
    cufinufft_default_opts(&opts);
    opts.gpu_device_id = h->device;
    opts.modeord = 0;
    if (h->upsampling != 0.)
      opts.upsampfac = h->upsampling;
    if (h->max_batch > 0)
      opts.gpu_maxbatchsize = h->max_batch;
    cufinufftf_plan plan = nullptr;
    int ret = cufinufftf_makeplan(adjoint ? 1 : 2, h->dim, h->modes, adjoint ? +1 : -1, batch,
                                  static_cast<float>(h->tolerance), &plan, &opts);
    if (ret > 1) {
      last_error = "cuFINUFFT could not make a plan (error " + std::to_string(ret) + ")";
      return ret;
    }
    ret = cufinufftf_setpts(plan, h->count, h->x, h->y, h->z, 0, nullptr, nullptr, nullptr);
    if (ret > 1) {
      cufinufftf_destroy(plan);
      last_error = "cuFINUFFT rejected the sample coordinates (error " + std::to_string(ret) + ")";
      return ret;
    }
    h->plans[which] = plan;
    h->batches[which] = batch;
  }
  return 0;
}

extern "C" {

__attribute__((visibility("default")))
int mrlang_cuda_nufft_apply(void *handle, int adjoint, int batch, void *image, void *samples) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (int ret = ensure(h, adjoint, batch))
    return ret;
  int which = adjoint ? 1 : 0;
  int ret = cufinufftf_execute(h->plans[which], static_cast<cuFloatComplex *>(samples),
                               static_cast<cuFloatComplex *>(image));
  if (ret > 1) {
    last_error = "cuFINUFFT failed to execute (error " + std::to_string(ret) + ")";
    return ret;
  }
  return 0;
}


// The same transform for `coils` coils with the coil maps (coils x voxels)
// and, when not null, the sample weights fused into cuFINUFFT's passes:
// `image` is one image, `samples` is coils x count.  See nufft_sense.cu.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_apply_sense(void *handle, int adjoint, int coils, void *image,
                                  void *samples, const void *maps, const void *weights,
                                  float scale) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (int ret = ensure(h, adjoint, coils))
    return ret;
  return mrlang_sense_execute(h->plans[adjoint ? 1 : 0], adjoint, image, samples, maps,
                              weights, scale, last_error);
}

} // extern "C"
