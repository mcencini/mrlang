// Non-uniform FFT on NVIDIA cards: cuFINUFFT, linked in statically.
//
// The same interface as runtime/cpu/nufft.cpp, with every pointer a device
// pointer in the calling thread's CUDA context (PyTorch's).  The trajectory is
// borrowed, as the user has it: the caller keeps it alive as long as the handle.
//
// A handle keeps one plan of cuFINUFFT's, which the caller asks for before the
// first transform (`mrlang_cuda_nufft_plan`), with room for the coordinates in the
// form cuFINUFFT sorts: the
// order of the samples and the kernel's transform, for both directions and any
// number of transforms.  The transforms themselves, with coil maps and weights
// in them, are nufft_sense.cu.  The fine grid is not the handle's: the caller
// asks how much room a transform needs and gives it, from PyTorch's memory.
// `max_batch` bounds how many transforms share one FFT, which is what sets
// the size of the fine grid.

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>

#include <cuda_runtime.h>
#include <cufinufft.h>

#include "lines/samples.h"
#include "nufft_call.h"

namespace {

struct Handle {
  int dim;
  int64_t modes[3];
  int64_t count;
  double tolerance;
  double upsampling;
  int device;
  int max_batch;
  MrlangPlaces places;
  cufinufftf_plan plan = nullptr;
  bool sorted = false;
  int tuning[MRLANG_NUFFT_TUNES] = {};
  std::mutex lock;
};

bool same_setup(const Handle *to, const Handle *from) {
  bool same = to->dim == from->dim && to->count == from->count &&
              to->tolerance == from->tolerance && to->upsampling == from->upsampling &&
              to->device == from->device && to->max_batch == from->max_batch;
  for (int i = 0; i < 3; ++i)
    same = same && to->modes[i] == from->modes[i];
  return same;
}

thread_local std::string last_error;

} // namespace

extern "C" {

__attribute__((visibility("default")))
const char *mrlang_cuda_nufft_last_error() { return last_error.c_str(); }

__attribute__((visibility("default")))
void *mrlang_cuda_nufft_create(int dim, const int64_t *modes, int64_t count, const float *places,
                               const float *turn, double tolerance, double upsampling, int device,
                               int max_batch) {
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
  h->places.at = places;
  for (int i = 0; i < 3; ++i)
    h->places.turn[i] = i < dim ? turn[i] : 0.0f;
  return h;
}

static void drop(Handle *h) {
  if (h->plan)
    cufinufftf_destroy(h->plan);
  h->plan = nullptr;
  h->sorted = false;
}

// Sorts the samples; `room` is dim x count floats on the card.
static int sort(cufinufftf_plan plan, const Handle &h, float *room, void *stream) {
  if (mrlang_sense_radians(h.places, h.dim, h.count, room, stream, last_error))
    return 2;
  const int ret = cufinufftf_setpts(plan, h.count, room, h.dim > 1 ? room + h.count : nullptr,
                                    h.dim > 2 ? room + 2 * h.count : nullptr, 0, nullptr, nullptr,
                                    nullptr);
  if (ret > 1) {
    last_error = "cuFINUFFT rejected the sample coordinates (error " + std::to_string(ret) + ")";
    return ret;
  }
  // The caller may let go of `room` now, or at the end of a later call.
  if (cudaDeviceSynchronize() != cudaSuccess) {
    last_error = "the samples could not be sorted";
    return 2;
  }
  return mrlang_sense_settle(plan, room, stream, last_error) ? 2 : 0;
}

__attribute__((visibility("default")))
void mrlang_cuda_nufft_release(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  drop(h);
}

// Setup part of the renewal check. The owner must also establish that
// the private device copies of the coordinates agree on their stream.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_matches(void *to_handle, void *from_handle) {
  auto *to = static_cast<Handle *>(to_handle);
  auto *from = static_cast<Handle *>(from_handle);
  if (!to || !from || to == from)
    return 0;
  std::scoped_lock guard(to->lock, from->lock);
  return !to->plan && from->sorted && same_setup(to, from) &&
         std::equal(from->places.turn, from->places.turn + 3, to->places.turn) &&
         std::equal(from->tuning, from->tuning + MRLANG_NUFFT_TUNES, mrlang_nufft_tuned);
}

// The plan of `from`, pointed at the samples of `to` and handed to it, so
// that items taking turns on the card keep one plan instead of freeing and
// making one at every turn.  As bartorch's side_retarget
// (src/csrc/substitute/nufft_finufft.c).  Returns the number handed over; 0
// where the two differ in anything a plan is made from, or `to` has its own.
// `room` as for `mrlang_cuda_nufft_plan`.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_take(void *to_handle, void *from_handle, float *room, void *stream) {
  auto *to = static_cast<Handle *>(to_handle);
  auto *from = static_cast<Handle *>(from_handle);
  if (!to || !from || to == from)
    return 0;
  std::scoped_lock guard(to->lock, from->lock);
  if (!same_setup(to, from) || to->sorted || !from->sorted)
    return 0;
  drop(to);
  cufinufftf_plan plan = from->plan;
  from->plan = nullptr;
  from->sorted = false;
  if (sort(plan, *to, room, stream)) {
    cufinufftf_destroy(plan);
    return 0;
  }
  std::copy_n(from->tuning, MRLANG_NUFFT_TUNES, to->tuning);
  to->plan = plan;
  to->sorted = true;
  return 1;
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

// The plan.  Of type 1: its samples are sorted into the
// blocks they are spread in, an order that reading the grid takes as well.
static int make(Handle *h) {
  cufinufft_opts opts;
  cufinufft_default_opts(&opts);
  opts.gpu_device_id = h->device;
  opts.modeord = 0;
  if (h->upsampling != 0.)
    opts.upsampfac = h->upsampling;
  // The polynomials are for these two.
  opts.gpu_kerevalmeth = opts.upsampfac == 0. || opts.upsampfac == 2. || opts.upsampfac == 1.25;
  if (h->max_batch > 0)
    opts.gpu_maxbatchsize = h->max_batch;
  opts.gpu_method = mrlang_nufft_tuned[MRLANG_NUFFT_SPREADER];
  if (int bin = mrlang_nufft_tuned[MRLANG_NUFFT_BIN]) {
    opts.gpu_binsizex = bin;
    opts.gpu_binsizey = h->dim > 1 ? bin : 1;
    opts.gpu_binsizez = h->dim > 2 ? bin : 1;
  }
  if (int per = mrlang_nufft_tuned[MRLANG_NUFFT_PER])
    opts.gpu_maxsubprobsize = per;
  cufinufftf_plan plan = nullptr;
  int ret = cufinufftf_makeplan(1, h->dim, h->modes, +1, 1, static_cast<float>(h->tolerance),
                                &plan, &opts);
  if (ret > 1) {
    last_error = "cuFINUFFT could not make a plan (error " + std::to_string(ret) + ")";
    return ret;
  }
  std::copy_n(mrlang_nufft_tuned, MRLANG_NUFFT_TUNES, h->tuning);
  h->plan = plan;
  return 0;
}

extern "C" {

// Whether there is a plan, with its samples sorted.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_planned(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return h->sorted;
}

// Makes the plan if there is none, and with `room` sorts the samples if they are not.
// Without, the plan can say how much room a transform needs (`mrlang_cuda_nufft_room`),
// so that the coordinates lie where the fine grid comes to lie.  `room` is dim x count
// floats on the card; the caller must keep it as long as the plan where this returns 1,
// and not where 0; -1 for an error.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_plan(void *handle, float *room, void *stream) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (!h->plan && make(h))
    return -1;
  if (room && !h->sorted) {
    if (sort(h->plan, *h, room, stream)) {
      drop(h);
      return -1;
    }
    h->sorted = true;
  }
  return mrlang_sense_keeps(h->plan);
}

// Bytes the caller gives a transform on the card for as long as it runs; -1
// for an error.
__attribute__((visibility("default")))
int64_t mrlang_cuda_nufft_room(void *handle, const MrlangTransform *how) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (!h->plan) {
    last_error = "no plan was made (mrlang_cuda_nufft_plan)";
    return -1;
  }
  try {
    return (int64_t)mrlang_sense_room(h->plan, *how);
  } catch (const std::exception &e) {
    last_error = e.what();
    return -1;
  }
}

// Bytes for `touched` of these samples, 0 for none.
__attribute__((visibility("default")))
int64_t mrlang_cuda_nufft_bits(void *handle) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return h->sorted ? (int64_t)mrlang_sense_bits(h->plan) : 0;
}

__attribute__((visibility("default")))
int mrlang_cuda_nufft_apply(void *handle, const MrlangTransform *how) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (!h->sorted) {
    last_error = "no plan was made (mrlang_cuda_nufft_plan)";
    return 1;
  }
  return mrlang_sense_execute(h->plan, h->places, *how, last_error);
}

// For a kernel of the compiler's that holds the transforms itself: who spreads and reads
// off the samples, and on which grid.  0: not these samples (cuFINUFFT's own kernels).  With `touched` the parts of the grid they touch are found, where `known` is 0.
// The handle and its plan must outlive the kernel's launch.
static int gathered(void *self, const void *weights, const void *row, int64_t each,
                    const void *grid, void *samples, int add, void *stream) {
  auto *h = static_cast<Handle *>(self);
  return mrlang_sense_gather(h->plan, h->places, weights, row, each, grid, samples, add, stream);
}

static int spread(void *self, const void *weights, const void *row, int64_t each,
                  const void *samples, void *grid, void *stream) {
  auto *h = static_cast<Handle *>(self);
  return mrlang_sense_spread(h->plan, h->places, weights, row, each, samples, grid, stream);
}

__attribute__((visibility("default")))
int mrlang_cuda_nufft_samples(void *handle, MrlangSamples *out, unsigned *touched, int known,
                              void *stream) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  if (!h->sorted ||
      !mrlang_sense_volume(h->plan, h->places, out->size, known ? nullptr : touched, stream))
    return 0;
  out->self = h;
  out->gather = gathered;
  out->spread = spread;
  out->count = h->count;
  out->touched = touched;
  return 1;
}

// The fine grid of a plan, z, y and x, whether its samples are sorted or not; 0 as above.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_grid(void *handle, int64_t size[3]) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return h->plan && mrlang_sense_volume(h->plan, h->places, size, nullptr, nullptr);
}

// The kernel's transform along the image's axis d, x first: d's size / 2 + 1 numbers.
__attribute__((visibility("default")))
int mrlang_cuda_nufft_kernel(void *handle, int d, float *out) {
  auto *h = static_cast<Handle *>(handle);
  std::lock_guard<std::mutex> guard(h->lock);
  return !h->plan || mrlang_sense_kernel(h->plan, d, h->modes[d] / 2 + 1, out);
}

// For measurements: how plans and transforms are made from now on, and where
// their time went since this was last asked.
__attribute__((visibility("default")))
void mrlang_cuda_nufft_tune(int which, int value) {
  if (which >= 0 && which < MRLANG_NUFFT_TUNES)
    mrlang_nufft_tuned[which] = value;
}

__attribute__((visibility("default")))
void mrlang_cuda_nufft_stages(double *ms) {
  for (int i = 0; i < 3; ++i) {
    ms[i] = mrlang_nufft_stages[i];
    mrlang_nufft_stages[i] = 0.;
  }
}

} // extern "C"
