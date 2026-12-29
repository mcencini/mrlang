// The groups of patches.h that are blocks of an image (../blocks.h), one patch
// each, on cards.

#pragma once

#include "patches.h"

/// The groups of patches.h that are blocks of the image: one patch each, whose
/// array has the shorter side of a block's matrix as its joint entries, and the
/// longer one as its voxels. `few`: the shorter side is known to be the joint
/// entries.
template <bool few, bool tabled = false> struct Blocks {
  const Problem &p;
  int64_t *const rows;
  Corner from;
  cx *base, *along;
  Others others;
  /// Bytes of shared memory.
  MRLANG_HD static constexpr int own(int rows) {
    return rows * int(sizeof(int64_t));
  }

  /// `parts`: of the voxels along the longer side, one after the other.
  const bool parts;

  __device__ __forceinline__ Blocks(const Problem &p, bool parts)
      : p(p), parts(parts), rows(scratch), base(nullptr), along(nullptr),
        others(NEVER) {}
  __device__ __forceinline__ void take(int64_t b) {
    from = corner(p, b);
    base = p.data + from.at, along = p.along ? p.along + from.at : nullptr;
    // A derivative adds to entries that other blocks give, or this one
    // elsewhere.
    others = !p.along || !p.extended || !from.around ? NEVER
             : p.by_joint && parts                   ? AFTER_ALL
                                                     : WITH_EACH;
    const Threads team;
    team.each(int(p.by_joint ? p.joint : p.voxels),
              [&](int i) { rows[i] = near(p, from, i); });
    team.sync();
  }

  struct Column {
    const Blocks &w;
    int64_t at;
    bool in;
    __device__ __forceinline__ bool given() const { return in; }
    __device__ __forceinline__ bool given(int i) const {
      return few || w.p.by_joint ? in : inside(w.p, w.from, i);
    }
    __device__ __forceinline__ bool takes(int i, bool others) const {
      return given(i) != others;
    }
    __device__ __forceinline__ cx x(int i) const {
      return w.base[at + w.rows[i]];
    }
    /// Zero where the block does not give the result.
    __device__ __forceinline__ cx d(int i) const {
      return given(i) ? w.along[at + w.rows[i]] : cx{0.f, 0.f};
    }
    __device__ __forceinline__ void put(int i, cx y, bool others) const {
      if (others) {
        atomicAdd(&w.along[at + w.rows[i]].x, y.x);
        atomicAdd(&w.along[at + w.rows[i]].y, y.y);
      } else
        deliver(w.p, w.base + at + w.rows[i], y);
    }
  };
  /// Where a column lies, twice, and one more if the block gives its result.
  /// That takes some divisions for every axis of the block, most of the
  /// instructions for a small piece.
  static constexpr bool TABLED = tabled;
  /// Numbers that a thread asks for before it waits for the first.
  static constexpr int reads(int) { return 4; }
  __device__ __forceinline__ int64_t place(int, int v) const {
    return 2 * at(v) + in(v);
  }
  __device__ __forceinline__ int64_t at(int v) const {
    return few ? voxel(p, from, v) : far(p, from, v);
  }
  __device__ __forceinline__ bool in(int v) const {
    return few || p.by_joint ? inside(p, from, v) : true;
  }
  __device__ __forceinline__ Column column(int64_t place) const {
    return {*this, place >> 1, bool(place & 1)};
  }
  /// Not by way of `place`, so that who only reads does not ask whether the
  /// result is given.
  __device__ __forceinline__ Column column(int, int v) const {
    return {*this, at(v), in(v)};
  }
};
