// iGROG: samples of non-Cartesian readouts moved to the nearest grid points by
// closed-form GRAPPA kernels; what the host and the card share.
//
// A port of bartorch's gridder (src/csrc/ops/grog.c and grog.cu, called by
// src/bartorch/tools/_igrog.py).  Per target t, with D sources of its readout
// at displacements d_i from the grid point and C coils:
//
//   A[i, k] = Q(d_i - d_k) + mu I,   B[i] = Q(d_i),   X = A^-1 B,
//   value = X^H (the sources' samples),   noise gain = sum |X|^2 / C,
//
// Q being the coils' correlation at a displacement, by cubic Lagrange
// interpolation in a table.  The kernels are bartorch's; what differs is what
// is held:
//
//   - the grid point and the sources are found here, target by target, and
//     the results lie as the samples do, -1 where a sample is off the grid;
//     bartorch makes lists of targets first, 48 bytes of indices each;
//   - Q(-d) = Q(d)^H, so the table has the displacements with a first
//     coordinate of zero or more, half of bartorch's;
//   - Q(0) is a node of the table, so the diagonal blocks and mu are the same
//     for every target and are read once.

#pragma once

#include "common/complex.h"
#include "common/team.h"

#include <cmath>
#include <cstdint>

namespace mrlang_igrog {

using mrlang::cx;

constexpr int MAX_SOURCES = 16;

enum Status { FINE = 0, NO_MEMORY = 1, NOT_DEFINITE = 2, TOO_FAR = 3 };

struct Problem {
  const cx *table;     // (first, nodes[, nodes], C, C), the trajectory's axes in order
  const float *traj;   // (readouts, samples, axes), grid units
  const double *arc;   // (readouts, samples): length along each readout; null on the
                       // host, which works it out
  const cx *in;        // (C, repeats, readouts, samples)
  cx *out;             // the same; on the host it may be `in`
  int32_t *place;      // (readouts, samples): the grid point, last axis first, or -1
  float *noise;        // (readouts, samples)
  int32_t *status;     // a Status, and the longest displacement in 1/1000 cells
  const int64_t *rows; // on the host: which readouts to do, or null for the first `count`
  int64_t count;
  int64_t C, D, repeats, readouts, samples;
  int64_t reach, upsample; // cells the table reaches, nodes a cell
  int64_t axes;
  int64_t grid[3]; // sizes along the trajectory's axes
  float lam;
  float spacing; // between sources along the readout, in cells; < 0: neighbours
  int32_t few;   // read half of the table's nodes around a displacement: see `run`
  int32_t at_once; // on a card: runs of the table a thread asks for at once, 1 or 4; 0
                   // for what suits the size of the system
};

// Loops over an array of a few numbers are written out, always to its full length: a card
// has no address for a register, and keeps an array read at a run-time place in memory.

// The table along one axis, and along the first, which starts a node before zero.
MRLANG_HD int64_t nodes(const Problem &p) { return 2 * p.reach * p.upsample + 1; }
// Q(0), a C x C matrix.
MRLANG_HD const cx *at_zero(const Problem &p) {
  int64_t at = 1;
  MRLANG_EACH for (int a = 1; a < 3; ++a)
    if (a < p.axes)
      at = at * nodes(p) + p.reach * p.upsample;
  return p.table + at * p.C * p.C;
}
// The longest displacement along an axis that the interpolation takes.
MRLANG_HD float limit(const Problem &p) { return float(p.reach) - 2.f / float(p.upsample); }

// The grid point nearest to a sample, in `to`, and its place on the grid or -1.
MRLANG_HD int32_t nearest(const Problem &p, const float *k, float *to) {
  int64_t at = 0;
  bool inside = true;
  MRLANG_EACH for (int a = 2; a >= 0; --a) {
    if (a >= p.axes)
      continue;
    to[a] = nearbyintf(k[a]);
    const int64_t n = p.grid[a];
    inside = inside && to[a] >= float(-(n / 2)) && to[a] <= float(n - n / 2 - 1);
    at = at * n + (inside ? int64_t(to[a]) + n / 2 : 0);
  }
  return inside ? int32_t(at) : -1;
}

// The sources of target j: those nearest to `spacing` apart along the readout,
// or neighbours where two would be one (bartorch's _sources).
MRLANG_HD void sources(const Problem &p, const double *arc, int64_t j, int64_t *js) {
  const int64_t D = p.D, P = p.samples;
  bool twice = p.spacing < 0;
  for (int64_t i = 0; i < D && !twice; ++i) {
    const double want = arc[j] + (double(i) - 0.5 * double(D - 1)) * double(p.spacing);
    int64_t lo = 0, hi = P; // the first sample at `want` or after it
    while (lo < hi) {
      const int64_t mid = (lo + hi) / 2;
      if (arc[mid] < want)
        lo = mid + 1;
      else
        hi = mid;
    }
    if (hi == P || (hi > 0 && !(arc[hi] - want < want - arc[hi - 1])))
      --hi;
    js[i] = hi;
    twice = i > 0 && js[i] == js[i - 1];
  }
  if (!twice)
    return;
  int64_t first = j - D / 2;
  first = first < 0 ? 0 : first > P - D ? P - D : first;
  for (int64_t i = 0; i < D; ++i)
    js[i] = first + i;
}

// Where a displacement falls in the table: its first node, and along each axis the weights
// of four for a cubic and how far it is from the second to the third, for a line.
// `turned`: the table has Q(-d), whose adjoint it is.
struct Taps {
  int64_t base;
  float cubic[3][4], part[3];
  bool turned;
};

MRLANG_HD Taps locate(const Problem &p, const float *d) {
  Taps t;
  t.base = 0;
  t.turned = d[0] < 0;
  MRLANG_EACH for (int a = 0; a < 3; ++a) {
    if (a >= p.axes)
      break;
    const float along = t.turned ? -d[a] : d[a];
    const float u = (a ? along + float(p.reach) : along) * float(p.upsample);
    const float f = floorf(u), r = u - f;
    t.base = t.base * nodes(p) + int64_t(f) - (a ? 1 : 0);
    t.part[a] = r;
    t.cubic[a][0] = -r * (r - 1) * (r - 2) / 6;
    t.cubic[a][1] = (r + 1) * (r - 1) * (r - 2) / 2;
    t.cubic[a][2] = -(r + 1) * r * (r - 2) / 2;
    t.cubic[a][3] = (r + 1) * r * (r - 1) / 6;
  }
  return t;
}

// Weight i of four: chosen, as a card keeps an array read at a run-time place in memory.
MRLANG_HD float weight(const float (&w)[4], int i) {
  const float low = i & 1 ? w[1] : w[0], high = i & 1 ? w[3] : w[2];
  return i & 2 ? high : low;
}
MRLANG_HD float line(float r, int i) { return i == 1 ? 1 - r : i == 2 ? r : 0.f; }

// Q is a cubic along every axis, C C C, from the 4^d nodes around a displacement.  With P a
// line along an axis,
//
//   C P P + P C P + P P C - 2 P P P   (C P + P C - P P in the plane)
//
// is right to the same fourth order from 32 nodes of 64 (12 of 16 in the plane), and reading
// the table is most of the gridding's time; its error is 10 to 15 % larger,
// and images do not show it (docs/design/memory-and-streams.md).  `few` asks for it.
//
// A run along the last axis, at nodes i and j of those before it (i = 0 in the plane), weighs
// node l by `lines` P_l + `cubics` C_l.  With `few` those outside have the middle two only,
// and those at the corners nothing.
struct Run {
  float lines, cubics;
};
MRLANG_HD bool middle(int i) { return i == 1 || i == 2; }
MRLANG_HD bool corner(int i, int j) { return !middle(i) && !middle(j); }
MRLANG_HD Run run(const Taps &t, bool flat, int i, int j) {
  if (flat)
    return {weight(t.cubic[0], j) - line(t.part[0], j), line(t.part[0], j)};
  const float Pi = line(t.part[0], i), Pj = line(t.part[1], j);
  return {weight(t.cubic[0], i) * Pj + Pi * weight(t.cubic[1], j) - 2 * Pi * Pj, Pi * Pj};
}
// The same of a cubic along every axis.
MRLANG_HD Run cubic_run(const Taps &t, bool flat, int i, int j) {
  return {0.f, flat ? weight(t.cubic[0], j) : weight(t.cubic[0], i) * weight(t.cubic[1], j)};
}

} // namespace mrlang_igrog
