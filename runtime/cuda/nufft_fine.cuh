// The image's side of a non-uniform FFT on a card: what an entry of the fine
// grid is before the forward transform, and where one goes after the adjoint's.
//
//   forward   grid[t] = image * maps[t] * scale / kernel, zeros around it
//   adjoint   image  += conj(maps[t]) * grid[t] * scale / kernel
//
// cuFINUFFT has passes for these over the image, beside its transform
// (`deconv_nd`, src/cuda/execute.cu of the pinned FINUFFT).  Here cuFFT calls
// them as it reads its input and writes its output, so that the grid is not
// cleared, filled, and read again: bartorch's scheme for a Cartesian normal
// (src/csrc/ops/fft_callbacks.cu, fft_callbacks_lto.cu and grid.cuh).
//
// nufft_callbacks.cu is these two as LTO-IR, compiled where the module is
// built and linked into cuFFT's kernels when a plan is made, without a compiler
// there.  Where cuFFT cannot link them, nufft_sense.cu runs them as passes.
#pragma once

#include <cuda_runtime.h>

#include "../common/nufft_maps.h"

namespace mrlang_fine {

using cx = float2;

struct Fine {
  int modes[3], fine[3];  // the image and the grid, x fastest; 1 past the last axis
  const float *kernel[3]; // the kernel's transform, by distance from the centre
  cx *image;
  const void *maps;      // strided map bank, or null
  unsigned voxels, grid;  // points of an image, of a grid
  unsigned items;         // images there are: the last batch may be short
  unsigned batch;         // of the transform
  float scale;
  int one;                // one image for all the maps; otherwise one a map
  int add;                // to what the image holds
  MrlangMapLayout layout;
};

// Grid point `off` of a batch: the transform it is in, its voxel, and what it
// is multiplied by.  False outside the image.
__device__ __forceinline__ bool within(const Fine &a, unsigned off, unsigned &t,
                                       unsigned &voxel, float &by) {
  // Offsets are below 2^32: divisions of 64 bits cost bartorch's inverse a
  // sixth of its time (fft_callbacks_lto.cu, `phase_of`).
  t = a.batch == 1 ? 0 : off / a.grid;
  if (t >= a.items)
    return false;
  unsigned rest = off - t * a.grid;
  int k[3];
  k[0] = rest % (unsigned)a.fine[0];
  rest /= (unsigned)a.fine[0];
  k[2] = a.fine[2] == 1 ? 0 : rest / (unsigned)a.fine[1];
  k[1] = rest - k[2] * a.fine[1];
  float kernel = 1.f;
  voxel = 0;
  for (int d = 2; d >= 0; --d) {
    if (a.fine[d] == 1)
      continue;
    // Frequency 0 is the grid's first point and the image's middle one.
    int i = k[d] + a.modes[d] / 2;
    i -= i >= a.fine[d] ? a.fine[d] : 0;
    if (i >= a.modes[d])
      return false;
    const int far = i - a.modes[d] / 2;
    kernel *= a.kernel[d][far < 0 ? -far : far];
    voxel = voxel * a.modes[d] + i;
  }
  by = a.scale / kernel;
  return true;
}

__device__ __forceinline__ cx loaded(const Fine &a, unsigned off) {
  unsigned t, i;
  float by;
  if (!within(a, off, t, i, by))
    return cx{0.f, 0.f};
  cx v = a.image[a.one ? i : (size_t)t * a.voxels + i];
  if (a.maps) {
    // The usual single-set map is still one multiplication. Additional sets
    // are contracted here, before the transform, without a coil-image buffer.
    const cx m = mrlang_nufft_maps::at<cx>(a.maps, a.layout, t, 0, i);
    v = cx{v.x * m.x - v.y * m.y, v.x * m.y + v.y * m.x};
    for (int j = 1; j < a.layout.sets; ++j) {
      const cx x = a.image[j * a.layout.image + i];
      const cx w = mrlang_nufft_maps::at<cx>(a.maps, a.layout, t, j, i);
      v.x += x.x * w.x - x.y * w.y;
      v.y += x.x * w.y + x.y * w.x;
    }
  }
  return cx{v.x * by, v.y * by};
}

// With one image for several maps a batch holds one transform: those of a
// batch are written at the same time.
__device__ __forceinline__ void stored(const Fine &a, unsigned off, cx v) {
  unsigned t, i;
  float by;
  if (!within(a, off, t, i, by))
    return;
  if (a.maps) {
    for (int j = 0; j < a.layout.sets; ++j) {
      const cx m = mrlang_nufft_maps::at<cx>(a.maps, a.layout, t, j, i);
      cx w = cx{(v.x * m.x + v.y * m.y) * by,
                (v.y * m.x - v.x * m.y) * by};
      cx &to = a.image[j * a.layout.image + i];
      to = a.add ? cx{to.x + w.x, to.y + w.y} : w;
    }
    return;
  }
  v = cx{v.x * by, v.y * by};
  cx &to = a.image[(size_t)t * a.voxels + i];
  to = a.add ? cx{v.x + to.x, v.y + to.y} : v;
}

// The unlinked adjoint pass owns a voxel, not a grid point. A batch of
// coils therefore never races on the same image set.
__device__ __forceinline__ void store_voxel(const Fine &a, const cx *grid, unsigned i) {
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
  if (a.maps) {
    // One thread owns all the sets of this voxel. Read the grid once per
    // set and accumulate over coils, without atomics or a coil image.
    for (int j = 0; j < a.layout.sets; ++j) {
      cx sum = {0.f, 0.f};
      for (unsigned t = 0; t < a.items; ++t) {
        const cx v = grid[(size_t)t * a.grid + at];
        const cx m = mrlang_nufft_maps::at<cx>(a.maps, a.layout, t, j, i);
        sum.x += v.x * m.x + v.y * m.y;
        sum.y += v.y * m.x - v.x * m.y;
      }
      cx &to = a.image[j * a.layout.image + i];
      const cx v = {sum.x * by, sum.y * by};
      to = a.add ? cx{to.x + v.x, to.y + v.y} : v;
    }
    return;
  }
  for (unsigned t = 0; t < a.items; ++t) {
    const cx v = grid[(size_t)t * a.grid + at];
    cx &to = a.image[(size_t)t * a.voxels + i];
    to = a.add ? cx{to.x + v.x * by, to.y + v.y * by}
               : cx{v.x * by, v.y * by};
  }
}

} // namespace mrlang_fine
