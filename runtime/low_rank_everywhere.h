// Overlapping blocks of the locally-low-rank prior, all together.
//
// The mean over every grid of blocks (every_grid in low_rank.h) does each voxel
// once for every voxel of a block: 512 times for 8 x 8 x 8.  But a voxel x(v),
// a vector of the k joint entries, only ever meets k x k matrices:
//
//   N(b) = sum over v in block b of x(v) x(v)^H       one for every block
//   S(b) = V max(1 - t / sqrt(e), 0) V^H              its shrinkage
//   y(v) = (mean over the blocks b that v is in of S(b)) x(v)
//
// Both sums run over boxes, so each is one sum along each axis, and a sum along
// an axis takes three additions an entry whatever the block's side (van Herk
// 1992, Gil and Werman 1993: suffix sums of a stretch plus prefix sums of the
// next; there is no subtraction, and so no loss of accuracy as in a running
// sum).  What is left is one k x k eigenproblem a voxel.
//
// The matrices, k^2 numbers a voxel, are there for some planes of the image at
// a time, and the result replaces the image plane after plane.
//
// The device D gives, for matrices F[plane][entry][y][x] (`Everywhere`):
//   takes(s)                    whether it does such a problem
//   save(at)                    the first planes of the image, needed at the
//   end grams(z, planes, F, saved)  x x^H summed along x sums(F, outer, n,
//   inner, side, around)
//                               F[outer][n][inner]: sums of `side` entries
//                               along n, from each on, in place; `around`:
//                               cyclic, else F has side - 1 entries more
//   shrink(F, planes, again)    N -> S; `again`: not to be counted in a slope
//   write(z, planes, F)         sum of S along x, times x, into the image
//   move(F, to, from, count)    planes, to < from
//   grams_summed(z, planes, F, saved), write_summed(z, planes, F)
//                               `grams` with the sums along y after it and `write` with
//                               those before it, or false: the device leaves them apart
//   shrink_summed(N, last, planes, only)
//                               the same for `shrink` with the sums along z about it:
//                               N -> sums of S, with S of the side - 1 planes in front
//                               in `last`, which then has those of the last ones here;
//                               `only`: just these
//
// The derivative goes the same way with two matrices a block: from sums of x x^H
// and of g x^H + x g^H come S and B (`derivative` in low_rank.h), and their means
// over the blocks of v give S g(v) + B x(v), which replaces g(v).

#pragma once

#include "low_rank.h"

namespace mrlang_low_rank {

constexpr int MAX_SIDE = 32;

struct Everywhere {
  cx *data;
  cx *along;               // for the derivative: g; else null
  int64_t n[3], stride[3]; // z, y, x
  int side[3];
  int k;
  float t, part;
  Axes joints;
  MRLANG_HD int fields() const { return along ? 2 : 1; }
};

// Entry (i, j) of a Hermitian matrix as k x k numbers: the real part above the
// diagonal and on it, the imaginary part of (j, i), j < i, below.
template <class T, class At> MRLANG_HD Complex<T> hermitian(const At &at, int k, int i, int j) {
  if (i == j)
    return {at(i * k + i), all<T>(0)};
  return i < j ? Complex<T>{at(i * k + j), at(j * k + i)}
               : Complex<T>{at(j * k + i), all<T>(0) - at(i * k + j)};
}

/// Lays the axes out as z, y, x and `outer`, the independent axes that are
/// left: two blocked axes are z and x, with an independent one between them.
inline bool lay_out(const Problem &p, Everywhere &s, Axes &outer) {
  const int blocked = p.image.count;
  if (!p.by_joint || blocked < 1 || blocked > 3)
    return false;
  s = Everywhere{};
  s.data = p.data;
  s.along = p.along;
  s.k = p.k;
  s.t = p.t;
  s.part = 1.f / static_cast<float>(p.voxels);
  s.joints = p.joints;
  for (int d = 0; d < 3; ++d) {
    s.n[d] = s.side[d] = 1;
    s.stride[d] = 0;
  }
  for (int d = 0; d < blocked; ++d) {
    const int at = d == blocked - 1 ? 2 : d;
    s.n[at] = p.image.size[d];
    s.stride[at] = p.image.stride[d];
    s.side[at] = p.side[d];
    if (p.side[d] > MAX_SIDE)
      return false;
  }
  int most = -1; // the longest independent axis
  for (int d = 0; d < p.rest.count && blocked < 3; ++d)
    if (most < 0 || p.rest.size[d] > p.rest.size[most])
      most = d;
  outer.count = 0;
  for (int d = 0; d < p.rest.count; ++d)
    if (d == most) {
      const int at = blocked == 1 ? 0 : 1;
      s.n[at] = p.rest.size[d];
      s.stride[at] = p.rest.stride[d];
    } else {
      outer.size[outer.count] = p.rest.size[d];
      outer.stride[outer.count++] = p.rest.stride[d];
    }
  return true;
}

/// Complex numbers of working memory for `planes` planes at a time.
inline int64_t room_for(const Everywhere &s, int64_t planes) {
  const int64_t more = s.side[0] - 1, k = s.k;
  return s.fields() * s.n[1] * s.n[2] * (more * k + ((planes + 2 * more) * k * k + 1) / 2);
}

/// Planes at a time in `room` complex numbers; 0: too little.  Each turn does
/// side - 1 planes of N again, so at least as many are asked for.
inline int64_t planes_in(const Everywhere &s, int64_t room) {
  int64_t planes = s.n[0];
  while (planes > 0 && room_for(s, planes) > room)
    --planes;
  return planes >= std::min<int64_t>(s.n[0], std::max(1, s.side[0] - 1)) ? planes : 0;
}

/// Whether there is a way at all: one grid after another only fits a divisible image.
template <class D> bool possible(const Problem &p) {
  Everywhere s;
  Axes outer;
  return !everywhere(p) || !p.extended || (lay_out(p, s, outer) && D::takes(s));
}

/// The working memory to ask for, or -1 where it is not `possible`: three times the planes that are
/// done again, or less where that is more than the array.
template <class D> int64_t room_asked(const Problem &p) {
  Everywhere s;
  Axes outer;
  const int64_t whole = entries(p);
  if (!possible<D>(p))
    return -1;
  if (!everywhere(p) || !lay_out(p, s, outer) || !D::takes(s))
    return whole;
  const int64_t more = s.side[0] - 1;
  const int64_t least = room_for(s, std::min<int64_t>(s.n[0], std::max<int64_t>(more, 1)));
  const int64_t good = room_for(s, std::min<int64_t>(s.n[0], std::max<int64_t>(3 * more, 8)));
  return std::min(good, std::max(least, whole));
}

template <class D> void all_blocks(const Everywhere &s, D &d, cx *room, int64_t at_once) {
  const int64_t more = s.side[0] - 1, n = s.n[0], row = s.n[1] * s.n[2];
  const int64_t entries = s.fields() * s.k * s.k, plane = row * entries;
  cx *const saved = room;
  float *const F = reinterpret_cast<float *>(room + more * s.fields() * s.k * row), *const N =
                                                                                        F +
                                                                                        more *
                                                                                            plane;
  // The products of voxels for the blocks that begin at planes z .. z + count, at N,
  // not yet summed along z.
  const auto products = [&](int64_t z, int64_t count) {
    if (!d.grams_summed(z, count + more, N, saved)) {
      d.grams(z, count + more, N, saved);
      if (s.side[1] > 1)
        d.sums(N, (count + more) * entries, s.n[1], s.n[2], s.side[1], true);
    }
  };
  // S from them.
  const auto matrices = [&](int64_t count, bool again) {
    if (more)
      d.sums(N, 1, count, plane, s.side[0], false);
    d.shrink(N, count, again);
  };
  // F holds the matrices of the blocks from z - more on.
  if (more) {
    d.save(saved);
    products(n - more, more);
    if (!d.shrink_summed(N, F, more, true)) {
      matrices(more, true); // they come once more at the end
      d.move(F, 0, more, more);
    }
  }
  for (int64_t z = 0; z < n; z += at_once) {
    const int64_t count = std::min(at_once, n - z);
    products(z, count);
    const bool summed = d.shrink_summed(N, F, count, false);
    float *const S = summed ? N : F; // the sums along z of the matrices of all blocks of a voxel
    if (!summed) {
      matrices(count, false);
      if (more)
        d.sums(S, 1, count, plane, s.side[0], false);
    }
    if (!d.write_summed(z, count, S)) {
      if (s.side[1] > 1)
        d.sums(S, count * entries, s.n[1], s.n[2], s.side[1], true);
      d.write(z, count, S);
    }
    if (more && !summed)
      d.move(F, 0, count, more);
  }
}

/// False: not a case for this, or too little room.
template <class D> bool all_blocks(const Problem &p, D &d, void *room, int64_t size) {
  Everywhere s;
  Axes outer;
  if (!lay_out(p, s, outer) || !D::takes(s))
    return false;
  const int64_t planes = planes_in(s, size);
  if (!planes)
    return false;
  int64_t count = 1;
  for (int a = 0; a < outer.count; ++a)
    count *= outer.size[a];
  for (int64_t i = 0; i < count; ++i) {
    s.data = p.data + place(outer, i);
    s.along = p.along ? p.along + place(outer, i) : nullptr;
    d.s = s;
    all_blocks(s, d, static_cast<cx *>(room), planes);
  }
  return true;
}

} // namespace mrlang_low_rank
