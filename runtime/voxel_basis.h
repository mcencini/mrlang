// A small matrix a voxel between images: the coefficients that a voxel has in a basis of
// its own, to those in one that all voxels share, and back.
//
//   y_j(r) = sum over k of D_jk(r) x_k(r),   D(r) = sum over n of h_n(r) node_n
//
// The nodes are a few matrices, and h(r) either stored images, or the weights of a cubic
// through four neighbours at the place that one real number of the voxel, its field, has
// among them.  So D is never stored, and off resonance takes one real image.

#pragma once

#include "common/complex.h"

#include <cstdint>

namespace mrlang_voxel_basis {

using namespace mrlang;

constexpr int MOST = 64; // of K and J

/// Mirrored by _Problem in src/mrlang/_voxel_basis.py.
struct Problem {
  const cx *x;        // (K, voxels), or for the adjoint (J, voxels)
  cx *y;              // the other
  const float *field; // (places), or null
  const cx *weights;  // (nodes, places) where there is no field
  const float *nodes; // (nodes, K, 2, J): real parts and imaginary parts
  int64_t voxels;
  int64_t places;  // voxels of one item, which all items share
  float first, by; // the field at node 0, and the nodes in one of its units
  int32_t count;   // of nodes
  int32_t K, J, adjoint;

  MRLANG_HD int64_t entries() const { return int64_t(2) * K * J; }
};

/// Four nodes in a row and their weights (Lagrange's cubic), for a field.
struct Between {
  int first;
  float h[4];
};

MRLANG_HD Between between(const Problem &p, float field) {
  // Beyond the ends the matrix stays that of the end.
  const float last = float(p.count - 1);
  float at = (field - p.first) * p.by;
  at = at >= 0.f ? at : 0.f;
  at = at < last ? at : last;
  const float cell = at >= 1.f ? at : 1.f;
  Between b;
  b.first = int(cell) - 1;
  if (b.first > p.count - 4)
    b.first = p.count - 4;
  const float t = at - float(b.first + 1);
  b.h[0] = -t * (t - 1.f) * (t - 2.f) * (1.f / 6.f);
  b.h[1] = (t + 1.f) * (t - 1.f) * (t - 2.f) * 0.5f;
  b.h[2] = -(t + 1.f) * t * (t - 2.f) * 0.5f;
  b.h[3] = (t + 1.f) * t * (t - 1.f) * (1.f / 6.f);
  return b;
}

} // namespace mrlang_voxel_basis
