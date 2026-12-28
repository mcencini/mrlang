// Low rank among similar patches: the proximal step of PROST and HD-PROST (Bustin et al.,
// Magn Reson Med 81:102 and 81:3705, 2019), as one pass over the image.
//
// References stand `step` voxels apart.  Each looks through the places at most `reach`
// voxels away for the K patches that are nearest to its own, itself included.  Those
// patches with all of their L joint entries (contrasts, shots, coefficients) are an array
// of K x L x V numbers, which is shrunk twice, by low_rank.h:
//
//   M   the K patches as rows, L V columns     M  <- S(M, t_similar)
//   M'  the L entries as rows, K V columns     M' <- S(M', t_joint)
//
// S lowers the singular values.  Every patch goes back to where it came from, and a voxel
// is the mean of what it gets.
//
// The paper cuts singular values of the array unfolded along V as well and keeps the
// others as they are.  Lowering them is the proximal step of a convex function while
// the places stay the same; the unfolding along V has as many rows as a patch has voxels.
//
// Memory.  A plane of the image is read and written only by the references of a few planes:
// 2 reach + side of them are held beside the image, whose own planes take the sums.
//
// Distances to a place as far away from every reference are found together, by sums over
// the patch along each axis, as in the integral images of Darbon et al. (ISBI 2008): two
// patches that overlap share them.

#pragma once

#include "low_rank.h"

namespace mrlang_similar {

using namespace mrlang;
using mrlang_low_rank::MAX_K;

/// Mirrored by _Problem in src/mrlang/_similar.py.
struct Similar {
  cx *data;              // the image; for a derivative the point, which is only read
  cx *along;             // the derivative's argument, which becomes its result; else null
  const float *like;     // (channels, *n): what patches are compared by; null: the image
  uint16_t *places;      // (references, K): numbers of displacements; or null
  float *counts;         // (*n): in how many patches a voxel is, with a threshold; or null
  const int64_t *joints; // where each joint entry begins
  const int32_t *order;  // displacements, the nearest first
  int64_t n[3], stride[3];
  float t_similar, t_joint;
  int32_t joint, channels, K, step;
  int32_t side[3], reach[3];
  int32_t known; // places are given
  int32_t back;  // the derivative's adjoint; places and counts are given

  MRLANG_HD int64_t references(int d) const { return (n[d] - side[d] + step - 1) / step + 1; }
  MRLANG_HD int64_t reference(int d, int64_t i) const {
    return i * step < n[d] - side[d] ? i * step : n[d] - side[d];
  }
  MRLANG_HD int voxels() const { return side[0] * side[1] * side[2]; }
  MRLANG_HD int displacements() const {
    return (2 * reach[0] + 1) * (2 * reach[1] + 1) * (2 * reach[2] + 1);
  }
  MRLANG_HD void displacement(int number, int *by) const {
    const int wide = 2 * reach[2] + 1, high = 2 * reach[1] + 1;
    by[2] = number % wide - reach[2];
    by[1] = number / wide % high - reach[1];
    by[0] = number / wide / high - reach[0];
  }
  /// Nothing is lowered: the image stays as it is, and only `places` are found.
  MRLANG_HD bool looks_only() const { return !along && !(t_similar > 0.f) && !(t_joint > 0.f); }
  /// Planes that the references of one plane reach.
  MRLANG_HD int64_t planes() const {
    const int64_t all = 2 * int64_t(reach[0]) + side[0];
    return all < n[0] ? all : n[0];
  }
};

/// Why a problem cannot be done, or null.
inline const char *refused(const Similar &p) {
  if (p.K < 1 || p.K > MAX_K || p.joint < 1 || p.joint > MAX_K)
    return "at most 48 similar patches and 48 joint entries";
  if (p.step < 1)
    return "references stand a voxel or more apart";
  int64_t least = 1;
  for (int d = 0; d < 3; ++d) {
    if (p.side[d] < p.step && p.side[d] < p.n[d])
      return "references further apart than a patch is wide leave voxels out";
    if (p.side[d] < 1 || p.side[d] > p.n[d] || p.reach[d] < 0)
      return "a patch does not fit into the image";
    const int64_t there = p.n[d] - p.side[d] + 1;
    least *= p.reach[d] + 1 < there ? p.reach[d] + 1 : there;
  }
  if (p.displacements() > 65536)
    return "the search is too wide";
  return least < p.K ? "the search has fewer places than similar patches" : nullptr;
}

} // namespace mrlang_similar
