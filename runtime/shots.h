// The lines that a shot reads of the image it sees.  What the host and the card share.
// The shot's pose is a rotation by Fourier shears, written by the compiler
// (cuda/lines/turns.cuh).
//
// A port of bartorch's src/csrc/ops/rows.cu and of the torch passes beside it
// (src/bartorch/tools/_motion/_shots.py).
//
// New here, against the port:
// - a transform onto the rows of a shot is folded first.  Rows that are equal
//   modulo g read a line of ny / g numbers, the sum of the line's g pieces with
//   a phase each: for every 12th line of 432 that is a twelfth of the matrix;
// - the partitions a line reads are any matrix across z (`Table`), so the
//   slices of a multiband shot are the same code; the normal keeps what couples
//   and works on a set of coupled partitions at a time;
// - coil maps may be k-space kernels.  No map is made of them: along y a coil's
//   row is a sum over the kernel's few frequencies of the image's own spectrum,
//   which is made once for all coils.

#ifndef MRLANG_SHOTS_H
#define MRLANG_SHOTS_H

#include "common/complex.h"

#include <cstdint>

namespace mrlang_shots {

using mrlang::cx;

/// Rows of a sparse matrix: entries start[i] .. start[i + 1] of column and value.
struct Table {
  const int32_t *start, *column;
  const cx *value;
};

enum Way : int64_t { READ = 0, SPREAD = 1, NORMAL = 2 };

/// The lines of one shot.
struct Read {
  const cx *maps; // (coils, z, y, x), or null: made from the kernels below
  cx *image;      // (z, y, x): read, written, or for the normal both
  cx *lines;      // (coils, count, x), not for the normal
  // The transform along y: row j is sum_t small[j, t] sum_s fold[r, s]
  // v[t + s m], with r = residue[j] and m = ny / g.
  const cx *fold;              // (residues, g)
  const cx *small;             // (rows, m)
  const int32_t *residue;      // (rows)
  const int32_t *row;          // (count): the row of a line
  const int32_t *partition;    // (count): its row of `across`
  Table across;                // onto a line, from the partitions
  const int32_t *kind;         // (rows): the normal of a row along z, in `along`
  Table along;                 // (kinds x nz)
  const int32_t *group;        // partitions that the normal couples: set q is
  const int32_t *member;       // member[group[q]] .. [group[q + 1]]; `group` is on the host
  const int32_t *place;        // (nz): where a partition is in `member`
  const int32_t *first, *line; // the lines that read a row, for the card
  cx *room;                    // on the card: `space` numbers to work in
  int64_t coils, nz, ny, nx, count, rows, residues, g, groups, way, space;
  // Coil maps kept as k-space kernels, already taken to the partitions, where
  // they are small: a map is sum_ky onto_y[y, ky] sum_kx onto_x[kx, x] kernels,
  // times `scale` if there is one.
  const cx *kernels;  // (coils, z, my, mx)
  const cx *onto_x;   // (mx, x)
  const cx *onto_y;   // (y, my)
  const float *scale; // (z, y, x)
  int64_t my, mx;
  // The image's spectrum along y at the `places` that the rows need of it, made
  // as the rows are: residues in stretches deep_first[r] .. deep_first[r + 1].
  // With L(ky) = sum_kx onto_x[kx, x] kernels, row j of a coil is
  // sum_ky L(ky) spectrum[meet[j, ky]].
  const cx *deep_fold;         // (deep_residues, deep_g)
  const cx *deep_small;        // (places, ny / deep_g)
  const int32_t *deep_residue; // (places)
  const int32_t *deep_first;   // (deep_residues + 1)
  const int32_t *meet;         // (rows, my)
  const int32_t *meets, *pair; // what meets at a place, as j << 16 | ky
  int64_t places, deep_residues, deep_g;
  const int32_t *small_first; // (residues + 1): the stretches of `residue`, for the card
};

} // namespace mrlang_shots

#endif
