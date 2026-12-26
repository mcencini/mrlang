// An image as a small network of the place: tables of features on grids from
// coarse to fine, interpolated at the voxel, and a few dense layers that make
// its complex values.
//
// The encoding is that of Mueller et al., "Instant neural graphics primitives
// with a multiresolution hash encoding" (ACM TOG 2022), after its tables: a
// level whose nodes fit a table has one slot each, a finer one is hashed.  Two
// things differ, as a reconstruction asks for every voxel of a grid and not for
// places at random:
// - eight nodes that follow one another along x share a hash, so a cache line
// holds
//   them, one feature after the other;
// - a level is interpolated an axis at a time, first the nodes of a slice, then
// those
//   of a line, then its voxels, which reads two nodes for each of a slice's,
//   not eight for each voxel.
//
// Nothing is kept from the image to its gradient: a line's activations are made
// again.

#ifndef MRLANG_INR_H
#define MRLANG_INR_H

#include "common/complex.h"

#include <cstdint>

namespace mrlang_inr {

using mrlang::cx;

constexpr int LEVELS = 16, TOGETHER = 8;

/// Mirrored by _Problem in _inr.py.
struct Problem {
  const float *theta; // the tables, level by level, then of each layer weights
                      // (in, out) and biases
  float *grad;        // null: the image is made;  else x is what it is multiplied with
                      // and this, like theta, is added to
  cx *x;              // (channels, z, y, x)
  int64_t shape[3];
  int64_t channels, levels, features, width, layers; // hidden layers
  int64_t slots;           // of a hashed level's table, in lines of TOGETHER nodes: 2^k
  int64_t grid[LEVELS][3]; // cells along each axis
};

/// Lines of nodes along x, and in a level.
MRLANG_HD int64_t along(const int64_t *g) { return (g[2] + TOGETHER) / TOGETHER; }
MRLANG_HD int64_t lines(const int64_t *g) { return (g[0] + 1) * (g[1] + 1) * along(g); }
MRLANG_HD int64_t held(const Problem &p, int l) {
  const int64_t all = lines(p.grid[l]);
  return all < p.slots ? all : p.slots;
}

/// Where the line of nodes (z, y, 8 x ...) is.  The hash is that of the paper
/// (Teschner et al., 2003).
MRLANG_HD int64_t slot(const Problem &p, int l, int64_t z, int64_t y, int64_t x) {
  const int64_t *g = p.grid[l];
  if (lines(g) <= p.slots)
    return (z * (g[1] + 1) + y) * along(g) + x;
  const uint32_t h = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u;
  return int64_t(h & uint32_t(p.slots - 1));
}

} // namespace mrlang_inr

#endif
