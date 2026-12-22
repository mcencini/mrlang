// Coil maps and sample weights fused into cuFINUFFT's own passes.
//
// cuFINUFFT's transform already walks every image voxel once (to divide by
// the transform of its gridding kernel while copying between the image and
// the oversampled grid).  For a coil-resolved transform that pass is where
// the coil maps belong:
//
//   forward   grid[c] = image * maps[c] / kernel     (then FFT, interpolate)
//   adjoint   image   = sum_c conj(maps[c]) * grid[c] / kernel
//
// so the stack of coil images (coils x voxels) is never stored: the card
// holds the image, the maps, and cuFINUFFT's grid for the coils of one FFT
// batch.  The sample weights are applied in place on the output (forward)
// or into a scratch of one batch (adjoint).
//
// This is cufinufft_plan_t<T>::execute_type1/2 (src/cuda/execute.cu of the
// pinned FINUFFT) with the deconvolution kernel replaced; the spreading,
// interpolation and FFT are cuFINUFFT's, untouched.  It reaches the plan's
// private members through a friend declaration that tools/build_nufft.py
// adds to the header.

#include <algorithm>
#include <string>

#include <cufinufft/contrib/helper_cuda.h>

#include <cufinufft.h>
#include <cufinufft/cufinufft_plan_t.hpp>
#include <cufinufft/fft.hpp>
#include <cufinufft/types.hpp>
#include <cufinufft/utils.hpp>

namespace {

using cx = cuFloatComplex;

struct Geometry {
  int ndim;
  int modes[3];
  int fine[3];
  const float *kernel[3];
};

// Voxel i (centered ordering, x fastest) to its place in the fine grid, and
// the product of the kernel's transform there.
__device__ inline int locate(const Geometry &g, int i, float &kervalue) {
  int k[3] = {i % g.modes[0], (i / g.modes[0]) % g.modes[1],
              i / (g.modes[0] * g.modes[1])};
  int stride = 1, at = 0;
  kervalue = 1.f;
  for (int d = 0; d < g.ndim; ++d) {
    int pivot = k[d] - g.modes[d] / 2;
    int wn = pivot >= 0 ? pivot : g.fine[d] + pivot;
    kervalue *= g.kernel[d][pivot >= 0 ? pivot : -pivot];
    at += wn * stride;
    stride *= g.fine[d];
  }
  return at;
}

// grid[t] = image * maps[t] * scale / kernel, for the coils of one batch.
__global__ void load(Geometry g, int voxels, long nf, int coils, float scale,
                     const cx *image, const cx *maps, cx *grid) {
  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < voxels;
       i += blockDim.x * gridDim.x) {
    float ker;
    int at = locate(g, i, ker);
    float f = scale / ker;
    cx v = make_cuFloatComplex(image[i].x * f, image[i].y * f);
    for (int t = 0; t < coils; ++t)
      grid[t * nf + at] = cuCmulf(v, maps[(long)t * voxels + i]);
  }
}

// image (+)= scale / kernel * sum_t conj(maps[t]) * grid[t].
__global__ void store(Geometry g, int voxels, long nf, int coils, float scale,
                      const cx *grid, const cx *maps, cx *image, bool first) {
  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < voxels;
       i += blockDim.x * gridDim.x) {
    float ker;
    int at = locate(g, i, ker);
    float re = 0.f, im = 0.f;
    for (int t = 0; t < coils; ++t) {
      cx m = maps[(long)t * voxels + i];
      cx v = grid[t * nf + at];
      re += m.x * v.x + m.y * v.y;
      im += m.x * v.y - m.y * v.x;
    }
    float f = scale / ker;
    if (first)
      image[i] = make_cuFloatComplex(re * f, im * f);
    else
      image[i] = make_cuFloatComplex(image[i].x + re * f, image[i].y + im * f);
  }
}

// samples[t] *= weights, in place.
__global__ void weigh(long count, int coils, const cx *weights, cx *samples) {
  for (long j = blockDim.x * blockIdx.x + threadIdx.x; j < count;
       j += blockDim.x * gridDim.x) {
    cx w = weights[j];
    for (int t = 0; t < coils; ++t)
      samples[t * count + j] = cuCmulf(samples[t * count + j], w);
  }
}

// out[t] = samples[t] * conj(weights).
__global__ void weigh_conj(long count, int coils, const cx *weights, const cx *samples,
                           cx *out) {
  for (long j = blockDim.x * blockIdx.x + threadIdx.x; j < count;
       j += blockDim.x * gridDim.x) {
    cx w = cuConjf(weights[j]);
    for (int t = 0; t < coils; ++t)
      out[t * count + j] = cuCmulf(samples[t * count + j], w);
  }
}

inline unsigned blocks(long n) { return (unsigned)((n + 255) / 256); }

} // namespace

// The friend named in the patched plan header.
struct mrlang_sense {
  using Plan = cufinufft_plan_t<float>;

  static Geometry geometry(const Plan &p) {
    Geometry g;
    g.ndim = p.dim;
    for (int d = 0; d < 3; ++d) {
      g.modes[d] = d < p.dim ? (int)p.mstu[d] : 1;
      g.fine[d] = d < p.dim ? (int)p.nf123[d] : 1;
      g.kernel[d] = d < p.dim ? dethrust(p.fwkerhalf[d]) : nullptr;
    }
    return g;
  }

  // image (voxels) -> samples (coils x count); the plan is of type 2.
  static void forward(const Plan &p, const cx *image, const cx *maps, const cx *weights,
                      float scale, cx *samples) {
    DeviceSwitcher switcher(p.opts.gpu_device_id);
    Geometry g = geometry(p);
    int voxels = g.modes[0] * g.modes[1] * g.modes[2];
    gpu_scratch<cx> grid(p.nf * p.batchsize, p.alloc);
    for (int first = 0; first < p.ntransf; first += p.batchsize) {
      int coils = std::min(p.ntransf - first, p.batchsize);
      cx *c = samples + (long)first * p.M;
      checkCudaErrors(
          cudaMemsetAsync(grid.data(), 0, p.batchsize * p.nf * sizeof(cx), p.stream));
      load<<<blocks(voxels), 256, 0, p.stream>>>(g, voxels, p.nf, coils, scale, image,
                                                 maps + (long)first * voxels, grid.data());
      THROW_IF_CUDA_ERROR();
      cufftResult status = cufft_ex(p.fftplan.get(), grid.data(), grid.data(), p.iflag);
      if (status != CUFFT_SUCCESS)
        throw cufinufft::cufft_exception(status, "mrlang fused forward");
      p.interpSorted(c, grid.data(), coils);
      if (weights)
        weigh<<<blocks(p.M), 256, 0, p.stream>>>(p.M, coils, weights, c);
    }
    THROW_IF_CUDA_ERROR();
  }

  // samples (coils x count) -> image (voxels); the plan is of type 1.
  static void adjoint(const Plan &p, const cx *samples, const cx *maps, const cx *weights,
                      float scale, cx *image) {
    DeviceSwitcher switcher(p.opts.gpu_device_id);
    Geometry g = geometry(p);
    int voxels = g.modes[0] * g.modes[1] * g.modes[2];
    gpu_scratch<cx> grid(p.nf * p.batchsize, p.alloc);
    gpu_scratch<cx> weighted(weights ? (std::size_t)p.M * p.batchsize : 0, p.alloc);
    for (int first = 0; first < p.ntransf; first += p.batchsize) {
      int coils = std::min(p.ntransf - first, p.batchsize);
      const cx *c = samples + (long)first * p.M;
      if (weights) {
        weigh_conj<<<blocks(p.M), 256, 0, p.stream>>>(p.M, coils, weights, c,
                                                      weighted.data());
        c = weighted.data();
      }
      checkCudaErrors(
          cudaMemsetAsync(grid.data(), 0, p.batchsize * p.nf * sizeof(cx), p.stream));
      p.spreadSorted(c, grid.data(), coils);
      cufftResult status = cufft_ex(p.fftplan.get(), grid.data(), grid.data(), p.iflag);
      if (status != CUFFT_SUCCESS)
        throw cufinufft::cufft_exception(status, "mrlang fused adjoint");
      store<<<blocks(voxels), 256, 0, p.stream>>>(g, voxels, p.nf, coils, scale, grid.data(),
                                                  maps + (long)first * voxels, image,
                                                  first == 0);
    }
    THROW_IF_CUDA_ERROR();
  }
};

// Called from nufft.cpp with a plan made for `coils` transforms.  Returns 0,
// or 1 with the reason in `error`.
int mrlang_sense_execute(void *plan, int adjoint, void *image, void *samples,
                         const void *maps, const void *weights, float scale,
                         std::string &error) {
  auto &p = *static_cast<cufinufft_plan_t<float> *>(plan);
  try {
    if (adjoint)
      mrlang_sense::adjoint(p, static_cast<const cx *>(samples),
                            static_cast<const cx *>(maps), static_cast<const cx *>(weights),
                            scale, static_cast<cx *>(image));
    else
      mrlang_sense::forward(p, static_cast<const cx *>(image), static_cast<const cx *>(maps),
                            static_cast<const cx *>(weights), scale,
                            static_cast<cx *>(samples));
  } catch (const std::exception &e) {
    error = std::string("cuFINUFFT with fused coil maps failed: ") + e.what();
    return 1;
  }
  return 0;
}
