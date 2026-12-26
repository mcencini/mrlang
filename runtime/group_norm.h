// Group normalisation, a scale and shift per channel, and SiLU, as one step of a
// network, with its gradient.
//
//   z = (x - mean) rstd                 over a group of channels and all voxels
//   y = silu((z w + b)(1 + s) + t)
//
// w and b are the norm's own, one per channel; s and t one per item and
// channel, from the noise level or the iteration (FiLM).  Every one of them may
// be null, and the activation may be left out.  Arrays are (items, channels,
// voxels), voxels fastest.
//
// x may still lack a value per channel, the bias of the convolution before the norm
// (`offset`): the statistics count it in, and z = (x - (mean - offset)) rstd takes no
// pass of its own.
//
// For the gradient g of a loss by y, with h = g silu'(.), everything follows
// from two sums per item and channel, S0 = sum h and S1 = sum h z:
//
//   by t: S0        by s: w S1 + b S0        by b: (1 + s) S0     by w: (1 + s) S1
//   by x: rstd (h (1 + s) w - m0 - z m1)
//
// where m0 and m1 are the sums of (1 + s) w S0 and (1 + s) w S1 over the channels
// of the group, divided by its size.  So y need not be kept, only x: as PyTorch
// records it, the norm, the product, the sum and the activation keep three arrays.
//
// What is here is arithmetic both backends share.  cpu/networks.cpp has the
// loops for the CPU, cuda/group_norm.cuh the kernels.

#ifndef MRLANG_GROUP_NORM_H
#define MRLANG_GROUP_NORM_H

#include "common/complex.h"

#include <cstdint>

namespace mrlang_networks {

/// The norm of one channel of one item: y = act(a x + d).
struct Channel {
  float mean, rstd; // of its group, the mean without what is still to be added to x
  float w, b, s, t; // s is 1 + the scale
  MRLANG_HD float a() const { return rstd * w * s; }
  MRLANG_HD float d() const { return (b - mean * rstd * w) * s + t; }
};

struct Affine {
  const float *weight, *bias, *scale, *shift, *offset; // or null
  MRLANG_HD float before(int64_t c) const { return offset ? offset[c] : 0.f; }
  MRLANG_HD Channel channel(const float *stats, int64_t row, int64_t c, int64_t group) const {
    return {stats[2 * group] - before(c),
            stats[2 * group + 1],
            weight ? weight[c] : 1.f,
            bias ? bias[c] : 0.f,
            scale ? 1.f + scale[row] : 1.f,
            shift ? shift[row] : 0.f};
  }
};

} // namespace mrlang_networks

#endif
