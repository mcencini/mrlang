// Forward and adjoint non-uniform FFTs over a plan of cuFINUFFT's, with coil
// maps and sample weights inside the steps that are there anyway:
//
//   forward   transform, reading image * maps * scale / kernel (nufft_fine.cuh)
//             samples (+)= weights * the grid about them (nufft_points.cuh)
//   adjoint   grid = the samples * conj(weights), spread (nufft_points.cuh)
//             transform, adding conj(maps) * scale / kernel to the image
//
// so a coil takes no array but the grid, and what cuFFT works in where the transform
// is cuFFT's and not ours (nufft_lines.cuh): no stack of coil images, no weighted samples, no pass over
// the image or the samples beside the two.
//
// The sorting of the samples, the kernel and its transform are cuFINUFFT's
// (cufinufft_plan_t, src/cuda/{makeplan,setpts,execute}.cu of the pinned
// FINUFFT), reached through a friend declaration that tools/build_nufft.py adds
// to its header.  Its order of the samples serves both directions, so an
// operator holds one plan, not one a direction.  The cuFFT plans are ours: they
// are the same for every operator on a grid, and work in memory that the caller
// gives, which PyTorch then has for other things between two transforms.

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

#include <cufinufft/contrib/helper_cuda.h>

#include <cufinufft.h>
#include <cufinufft/cufinufft_plan_t.hpp>
#include <cufinufft/heuristics.hpp>
#include <cufinufft/types.hpp>
#include <cufinufft/utils.hpp>

#include "cufft_link.h"
#include "nufft_call.h"
#include "nufft_fine.cuh"
#include "nufft_lines.cuh"
#include "nufft_points.cuh"
#include "nufft_trips.cuh"

// nufft_callbacks.cu as LTO-IR (tools/build_nufft.py).
#include MRLANG_FINE_IMAGE

int mrlang_nufft_tuned[MRLANG_NUFFT_TUNES] = {0, 1, 0, 0, 0, 0, 1};
double mrlang_nufft_stages[3] = {0., 0., 0.};

namespace {

using cx = cuFloatComplex;
using mrlang_cufft::cufft;
using mrlang_fine::Fine;
using mrlang_points::Points;

inline unsigned blocks(int64_t n) { return (unsigned)((n + 255) / 256); }

// --- the image's side as passes, where cuFFT cannot link them ----------------

__global__ void load_pass(Fine a, cx *grid) {
  const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (unsigned long long)a.grid * a.items)
    grid[i] = mrlang_fine::loaded(a, (unsigned)i);
}

// By voxels, and not by points of the grid as `stored` goes: several maps add
// to one image.
__global__ void store_pass(Fine a, const cx *grid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.voxels)
    return;
  float kernel = 1.f;
  unsigned rest = i, stride = 1, at = 0;
  for (int d = 0; d < 3; ++d) {
    if (a.fine[d] == 1)
      continue;
    const int far = (int)(rest % a.modes[d]) - a.modes[d] / 2;
    rest /= a.modes[d];
    kernel *= a.kernel[d][far < 0 ? -far : far];
    at += (far < 0 ? far + a.fine[d] : far) * stride;
    stride *= a.fine[d];
  }
  const float by = a.scale / kernel;
  cx sum = {0.f, 0.f};
  for (unsigned t = 0; t < a.items; ++t) {
    cx v = grid[(size_t)t * a.grid + at];
    if (a.maps) {
      const cx m = a.maps[(size_t)t * a.voxels + i];
      v = cx{v.x * m.x + v.y * m.y, v.y * m.x - v.x * m.y};
    }
    cx &to = a.image[a.one ? i : (size_t)t * a.voxels + i];
    if (a.one) {
      sum.x += v.x, sum.y += v.y;
      if (t + 1 < a.items)
        continue;
      v = sum;
    }
    v = cx{v.x * by, v.y * by};
    to = a.add ? cx{to.x + v.x, to.y + v.y} : v;
  }
}

// --- the samples' side where cuFINUFFT's own kernels are taken ---------------

__global__ void weigh_conj(int64_t count, int transforms, const cx *weights,
                           const cx *samples, cx *out) {
  const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= count)
    return;
  const cx w = cuConjf(weights[j]);
  for (int t = 0; t < transforms; ++t)
    out[t * count + j] = cuCmulf(samples[t * count + j], w);
}

__global__ void weigh(int64_t count, int transforms, const cx *weights, const cx *from,
                      cx *samples, bool add) {
  const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= count)
    return;
  for (int t = 0; t < transforms; ++t) {
    cx v = from[t * count + j];
    if (weights)
      v = cuCmulf(v, weights[j]);
    samples[t * count + j] = add ? cuCaddf(samples[t * count + j], v) : v;
  }
}

template <class T> __global__ void put(T *to, T from) { *to = from; }

// --- cuFFT's plans -----------------------------------------------------------

enum Kind { PLAIN, LOADS, STORES };

struct Transform {
  int plan = -1;
  size_t work = 0;       // bytes
  Fine *info = nullptr;  // what the callbacks read, on the card
  void *area = nullptr;  // where and on what stream it was last told to run
  cudaStream_t on = nullptr;
  bool told = false;
};

// By card, kind, grid and batch.
using Key = std::tuple<int, int, int, int, int, int>;
std::map<Key, Transform> transforms;
std::mutex transforms_lock; // a plan runs for one thread at a time
constexpr size_t kMostTransforms = 24;

void dropped(Transform &t) {
  if (t.plan >= 0)
    cufft().destroy(t.plan);
  cudaFree(t.info);
  t = Transform();
}

// The plan, made at its first use; null where cuFFT cannot make it.  One that
// could not be linked is remembered and not tried again.
Transform *transform(int device, Kind kind, int dim, const int fine[3], int batch) {
  if (!cufft().ready)
    return nullptr;
  const Key key(device, kind, fine[0], fine[1], fine[2], batch);
  auto known = transforms.find(key);
  if (known != transforms.end())
    return known->second.plan < 0 ? nullptr : &known->second;
  if (transforms.size() >= kMostTransforms) {
    cudaDeviceSynchronize();
    for (auto it = transforms.begin(); it != transforms.end();)
      if (std::get<0>(it->first) == device) {
        dropped(it->second);
        it = transforms.erase(it);
      } else {
        ++it;
      }
  }
  Transform t;
  int sizes[3];
  for (int d = 0; d < dim; ++d)
    sizes[d] = fine[dim - 1 - d];
  int bad = cufft().create(&t.plan);
  if (bad)
    t.plan = -1;
  if (!bad && kind != PLAIN) {
    bad = cudaMalloc(&t.info, sizeof(Fine)) != cudaSuccess;
    void *info = t.info;
    if (!bad)
      bad = cufft().set_jit(
          t.plan, kind == LOADS ? "mrlang_fine_load" : "mrlang_fine_store", mrlang_fine_image,
          sizeof mrlang_fine_image,
          kind == LOADS ? mrlang_cufft::LOAD_COMPLEX : mrlang_cufft::STORE_COMPLEX, &info);
  }
  bad = bad || cufft().own_area(t.plan, 0);
  bad = bad || cufft().make(t.plan, dim, sizes, nullptr, 1, 0, nullptr, 1, 0,
                            mrlang_cufft::C2C, batch, &t.work);
  if (bad) {
    dropped(t);
    cudaGetLastError();
  }
  Transform &kept = transforms[key] = t;
  return bad ? nullptr : &kept;
}

void run(Transform &t, cx *grid, void *area, int sign, cudaStream_t s) {
  int bad = 0;
  if (t.told && t.on != s) // what its callbacks read is on its way there
    checkCudaErrors(cudaStreamSynchronize(t.on));
  // Only what is new: telling a plan costs as much as a small transform.
  if (!t.told || t.on != s)
    bad = cufft().set_stream(t.plan, s);
  if (!bad && t.work > 0 && (!t.told || t.area != area))
    bad = cufft().set_area(t.plan, area);
  t.told = !bad, t.on = s, t.area = area;
  if (!bad)
    bad = cufft().exec(t.plan, grid, grid, sign);
  if (bad)
    throw cufinufft::cufft_exception((cufftResult)bad, "mrlang's transform of the grid");
}

size_t aligned(size_t bytes) { return (bytes + 511) / 512 * 512; }

// cuFINUFFT's coordinates, for as long as it sorts the samples.
__global__ void k_radians(Points p, float *out) {
  const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j < p.count)
    for (int d = 0; d < p.dim; ++d)
      out[d * p.count + j] = mrlang_points::radians(p, j, d);
}

} // namespace

// The friend named in the patched plan header.
struct mrlang_sense {
  using Plan = cufinufft_plan_t<float>;

  static Points points(const Plan &p, const MrlangPlaces &from) {
    Points a = {};
    a.dim = p.dim, a.width = p.spopts.nspread;
    const int bin[3] = {p.opts.gpu_binsizex, p.opts.gpu_binsizey, p.opts.gpu_binsizez};
    for (int d = 0; d < 3; ++d) {
      a.fine[d] = d < p.dim ? (int)p.nf123[d] : 1;
      a.bin[d] = d < p.dim ? bin[d] : 1;
      a.turn[d] = from.turn[d];
    }
    a.places = from.at;
    a.per = p.opts.gpu_maxsubprobsize, a.blocks = p.totalnumsubprob;
    a.count = p.M, a.grid = p.nf;
    a.sigma = (float)p.spopts.upsampfac, a.beta = (float)p.spopts.beta;
    a.order = dethrust(p.idxnupts);
    a.first = dethrust(p.binstartpts), a.held = dethrust(p.binsize);
    a.bin_of = dethrust(p.subprob_to_bin), a.block_of = dethrust(p.subprobstartpts);
    return a;
  }

  // Whether a direction's samples are handled by nufft_points.cuh.
  static bool ours(const Plan &p, bool adjoint) {
    return p.spopts.nspread <= mrlang_points::kWidest &&
           (!adjoint || (mrlang_nufft_tuned[MRLANG_NUFFT_SPREADER] == 0 &&
                         p.tol >= mrlang_points::kFixedFrom && p.opts.gpu_method == 2));
  }

  // What a call is made of, given the plan's grid.
  struct Way {
    int batch;             // transforms at once
    bool ours;             // the samples' side in our kernels
    size_t kept;           // samples in between, for cuFINUFFT's
    Transform *transform;  // cuFFT's; null where the passes of nufft_lines.cuh run
    bool linked;           // the image's side inside the transform
  };

  static Way way(const Plan &p, const MrlangTransform &how) {
    Way w;
    w.batch = cufinufft::common::choose_batchsize<float>(p.gpu, p.opts, how.transforms, p.nf);
    // Offsets into a batch are 32-bit in the callbacks.
    w.batch = (int)std::max<int64_t>(
        1, std::min<int64_t>(w.batch, ((int64_t)1 << 32) / std::max<int64_t>(p.nf, 1) - 1));
    w.ours = ours(p, how.adjoint);
    const bool between = !w.ours && (how.adjoint ? how.weights != nullptr
                                                 : how.weights != nullptr || how.add);
    w.kept = between ? aligned((size_t)p.M * w.batch * sizeof(cx)) : 0;
    // Coils of a batch would write to one image at the same time.
    const bool apart = !(how.adjoint && how.maps && w.batch > 1);
    const int fine[3] = {(int)p.nf123[0], p.dim > 1 ? (int)p.nf123[1] : 1,
                         p.dim > 2 ? (int)p.nf123[2] : 1};
    const int device = p.opts.gpu_device_id;
    w.transform = nullptr;
    const int64_t modes[3] = {p.mstu[0], p.dim > 1 ? p.mstu[1] : 1, p.dim > 2 ? p.mstu[2] : 1};
    w.linked = mrlang_nufft_tuned[MRLANG_NUFFT_LINES] &&
               mrlang_nufft_tuned[MRLANG_NUFFT_CALLBACKS] &&
               mrlang_fine::by_lines(p.dim, fine, modes, device);
    if (w.linked)
      return w;
    if (apart && mrlang_nufft_tuned[MRLANG_NUFFT_CALLBACKS])
      w.transform = transform(device, how.adjoint ? STORES : LOADS, p.dim, fine, w.batch);
    w.linked = w.transform != nullptr;
    if (!w.linked)
      w.transform = transform(device, PLAIN, p.dim, fine, w.batch);
    if (!w.transform)
      throw std::runtime_error("cuFFT could not plan the fine grid's transform");
    return w;
  }

  // A batch, with the image's side inside it if `w.linked`.
  static void transformed(const Way &w, const Fine &a, cx *grid, void *area, bool adjoint,
                          int device, cudaStream_t s, const unsigned *touched) {
    if (w.transform)
      return run(*w.transform, grid, area, adjoint ? +1 : -1, s);
    for (unsigned t = 0; t < a.items; ++t) {
      Fine one = a;
      one.image = a.image + (a.one ? 0 : (size_t)t * a.voxels);
      one.maps = a.maps ? a.maps + (size_t)t * a.voxels : nullptr;
      one.add = a.add || (a.one && t > 0);
      cx *const g = grid + (size_t)t * a.grid;
      if (mrlang_nufft_tuned[MRLANG_NUFFT_LINES] == 2 ||
          !mrlang_fine::trips(one, g, !adjoint, device, s, touched))
        mrlang_fine::lines(one, g, !adjoint, device, s, touched);
    }
  }

  static size_t room(const Plan &p, const MrlangTransform &how) {
    std::lock_guard<std::mutex> guard(transforms_lock);
    DeviceSwitcher switcher(p.opts.gpu_device_id);
    const Way w = way(p, how);
    return aligned(p.nf * (size_t)w.batch * sizeof(cx)) + w.kept +
           (w.transform ? w.transform->work : 0);
  }

  // Finding out costs 1.4 to 2.1 ns a sample, and each later transform gains by it 0.02 ns
  // a point of the grid, the forward a third of that (A40, 160^3 to 320^3).
  static size_t bits(const Plan &p, const MrlangTransform &how) {
    if (p.dim != 3 || p.M * 32 > (int64_t)p.nf || !ours(p, false) || !ours(p, true))
      return 0;
    std::lock_guard<std::mutex> guard(transforms_lock);
    DeviceSwitcher switcher(p.opts.gpu_device_id);
    const Way w = way(p, how);
    if (!w.linked || w.transform)
      return 0;
    return mrlang_fine::Touched::bytes(p.nf123[0], p.nf123[1], p.nf123[2]);
  }

  static Points points(const Plan &p, const MrlangPlaces &at, const void *row, int64_t each) {
    Points a = points(p, at);
    a.row = static_cast<const cx *>(row), a.each = each;
    return a;
  }

  static int volume(const Plan &p, const MrlangPlaces &at, int64_t size[3], unsigned *touched,
                    cudaStream_t s) {
    if (p.dim != 3 || !ours(p, false) || !ours(p, true))
      return 0;
    for (int d = 0; d < 3; ++d)
      size[d] = p.nf123[2 - d];
    if (touched) {
      const size_t bytes = mrlang_fine::Touched::bytes(p.nf123[0], p.nf123[1], p.nf123[2]);
      if (cudaMemsetAsync(touched, 0, bytes, s) != cudaSuccess ||
          !mrlang_points::touch(points(p, at), touched, s))
        return 0;
    }
    return 1;
  }

  static const float *kernel(const Plan &p, int d) { return dethrust(p.fwkerhalf[d]); }

  static void trim(Plan &p) {
    if (p.fftplan.get())
      cufftDestroy(p.fftplan.get());
    *p.fftplan.for_creation() = 0;
    if (p.opts.gpu_method == 2 || p.opts.gpu_method == 1) {
      p.sortidx.clear();
      p.sortidx.shrink_to_fit();
    }
  }

  static void execute(Plan &p, const MrlangPlaces &from, const MrlangTransform &how) {
    std::lock_guard<std::mutex> guard(transforms_lock);
    DeviceSwitcher switcher(p.opts.gpu_device_id);
    const cudaStream_t s = (cudaStream_t)how.stream;
    p.stream = s; // PyTorch's now, for cuFINUFFT's own kernels
    const Way w = way(p, how);
    const Points at = points(p, from);
    const auto *weights = static_cast<const cx *>(how.weights);
    cx *const grid = static_cast<cx *>(how.room);
    char *rest = static_cast<char *>(how.room) + aligned(p.nf * (size_t)w.batch * sizeof(cx));
    cx *const between = reinterpret_cast<cx *>(rest);
    void *const area = rest + w.kept;
    unsigned *const touched = w.linked && !w.transform ? how.touched : nullptr;

    Fine a = {};
    int64_t voxels = 1;
    for (int d = 0; d < 3; ++d) {
      a.modes[d] = d < p.dim ? (int)p.mstu[d] : 1;
      a.fine[d] = at.fine[d];
      a.kernel[d] = d < p.dim ? dethrust(p.fwkerhalf[d]) : nullptr;
      voxels *= a.modes[d];
    }
    a.voxels = (unsigned)voxels, a.grid = (unsigned)p.nf;
    a.batch = (unsigned)w.batch, a.scale = how.scale, a.one = how.maps != nullptr;

    const bool timed = mrlang_nufft_tuned[MRLANG_NUFFT_TIMED];
    auto last = std::chrono::steady_clock::now();
    auto stage = [&](int which) {
      if (!timed)
        return;
      checkCudaErrors(cudaStreamSynchronize(s));
      const auto now = std::chrono::steady_clock::now();
      if (which >= 0)
        mrlang_nufft_stages[which] +=
            std::chrono::duration<double, std::milli>(now - last).count();
      last = now;
    };

    stage(-1);
    if (touched && !how.known) {
      const size_t bytes = mrlang_fine::Touched::bytes(at.fine[0], at.fine[1], at.fine[2]);
      checkCudaErrors(cudaMemsetAsync(touched, 0, bytes, s));
      mrlang_points::touch(at, touched, s);
    }
    stage(2);
    for (int first = 0; first < how.transforms; first += w.batch) {
      const int items = std::min(how.transforms - first, w.batch);
      cx *const c = static_cast<cx *>(how.samples) + (int64_t)first * p.M;
      a.items = (unsigned)items;
      a.image = static_cast<cx *>(how.image) + (a.one ? 0 : first * voxels);
      a.maps = how.maps ? static_cast<const cx *>(how.maps) + first * voxels : nullptr;
      a.add = how.add || (a.one && how.adjoint && first > 0);
      stage(-1);
      if (w.linked && w.transform)
        put<<<1, 1, 0, s>>>(w.transform->info, a);

      if (!how.adjoint) {
        if (!w.linked)
          load_pass<<<blocks(p.nf * (int64_t)items), 256, 0, s>>>(a, grid);
        stage(0);
        transformed(w, a, grid, area, false, p.opts.gpu_device_id, s, touched);
        stage(1);
        if (w.ours) {
          mrlang_points::gather(at, weights, grid, c, how.add, items, s);
        } else {
          p.interp_nupts_driven(w.kept ? between : c, grid, items);
          if (w.kept)
            weigh<<<blocks(p.M), 256, 0, s>>>(p.M, items, weights, between, c, how.add);
        }
        stage(2);
        continue;
      }

      if (touched)
        mrlang_fine::clear(a, grid, touched, s);
      else
        checkCudaErrors(cudaMemsetAsync(grid, 0, p.nf * (size_t)items * sizeof(cx), s));
      if (w.ours) {
        const int threads = mrlang_nufft_tuned[MRLANG_NUFFT_THREADS];
        mrlang_points::spread(at, weights, c, grid, items, s,
                              threads ? threads : mrlang_points::kThreads);
      } else if (p.M > 0) {
        if (w.kept)
          weigh_conj<<<blocks(p.M), 256, 0, s>>>(p.M, items, weights, c, between);
        p.spreadSorted(w.kept ? between : c, grid, items);
      }
      stage(2);
      transformed(w, a, grid, area, true, p.opts.gpu_device_id, s, touched);
      stage(1);
      if (!w.linked)
        store_pass<<<blocks(voxels), 256, 0, s>>>(a, grid);
      stage(0);
    }
    THROW_IF_CUDA_ERROR();
  }
};

size_t mrlang_sense_bits(void *plan, const MrlangTransform &how) {
  return mrlang_sense::bits(*static_cast<cufinufft_plan_t<float> *>(plan), how);
}

void mrlang_sense_trim(void *plan) {
  mrlang_sense::trim(*static_cast<cufinufft_plan_t<float> *>(plan));
}

bool mrlang_sense_keeps(void *plan) {
  const auto &p = *static_cast<cufinufft_plan_t<float> *>(plan);
  return !mrlang_sense::ours(p, false) || !mrlang_sense::ours(p, true);
}

int mrlang_sense_radians(const MrlangPlaces &at, int dim, int64_t count, float *out, void *stream,
                         std::string &error) {
  Points p = {};
  p.dim = dim, p.count = count, p.places = at.at;
  for (int d = 0; d < 3; ++d)
    p.turn[d] = at.turn[d];
  const cudaStream_t s = (cudaStream_t)stream;
  if (count > 0)
    k_radians<<<blocks(count), 256, 0, s>>>(p, out);
  cudaError_t bad = cudaGetLastError();
  if (bad == cudaSuccess)
    bad = cudaStreamSynchronize(s); // cuFINUFFT sorts on a stream of its own
  if (bad != cudaSuccess)
    error = std::string("the trajectory could not be read: ") + cudaGetErrorString(bad);
  return bad != cudaSuccess;
}

size_t mrlang_sense_room(void *plan, const MrlangTransform &how) {
  return mrlang_sense::room(*static_cast<cufinufft_plan_t<float> *>(plan), how);
}

// Returns 0, or 1 with the reason in `error`.
int mrlang_sense_execute(void *plan, const MrlangPlaces &at, const MrlangTransform &how,
                         std::string &error) {
  try {
    mrlang_sense::execute(*static_cast<cufinufft_plan_t<float> *>(plan), at, how);
  } catch (const std::exception &e) {
    error = std::string("the non-uniform transform failed: ") + e.what();
    return 1;
  }
  return 0;
}

static const cufinufft_plan_t<float> &plan_of(void *plan) {
  return *static_cast<cufinufft_plan_t<float> *>(plan);
}

int mrlang_sense_gather(void *plan, const MrlangPlaces &at, const void *weights, const void *row,
                        int64_t each, const void *grid, void *samples, int add, void *stream) {
  const Points p = mrlang_sense::points(plan_of(plan), at, row, each);
  return !mrlang_points::gather(p, static_cast<const cx *>(weights), static_cast<const cx *>(grid),
                                static_cast<cx *>(samples), add != 0, 1, (cudaStream_t)stream);
}

int mrlang_sense_spread(void *plan, const MrlangPlaces &at, const void *weights, const void *row,
                        int64_t each, const void *samples, void *grid, void *stream) {
  const Points p = mrlang_sense::points(plan_of(plan), at, row, each);
  const int threads = mrlang_nufft_tuned[MRLANG_NUFFT_THREADS];
  return !mrlang_points::spread(p, static_cast<const cx *>(weights),
                                static_cast<const cx *>(samples), static_cast<cx *>(grid), 1,
                                (cudaStream_t)stream, threads ? threads : mrlang_points::kThreads);
}

int mrlang_sense_volume(void *plan, const MrlangPlaces &at, int64_t size[3], unsigned *touched,
                        void *stream) {
  return mrlang_sense::volume(plan_of(plan), at, size, touched, (cudaStream_t)stream);
}

int mrlang_sense_kernel(void *plan, int d, int64_t count, float *out) {
  return cudaMemcpy(out, mrlang_sense::kernel(plan_of(plan), d), count * sizeof(float),
                    cudaMemcpyDeviceToHost) != cudaSuccess;
}
