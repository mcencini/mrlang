// A dense voxelwise linear map at the boundary of a spatial pass chain.
// A row (coil, contrast, or other output channel) is read or written inside
// the pass, not through an array of all of the intermediate images.
// See the voxelwise Mix load/store in compiler/lib/Dialect/MRI/EmitLines.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace mrlang::line_boundary {

using Index = std::size_t;
constexpr Index unlimited = std::numeric_limits<Index>::max();

inline bool times(Index a, Index b, Index& out)
{
    if (b && a > unlimited / b)
        return false;
    out = a * b;
    return true;
}

inline bool plus(Index a, Index b, Index& out)
{
    if (a > unlimited - b)
        return false;
    out = a + b;
    return true;
}

// A declined schedule has not written to either operand. Rows cannot be
// streamed when a later row might read an earlier row's output.
inline bool disjoint(const void* a, Index na, const void* b, Index nb, Index value_bytes)
{
    Index ab, bb;
    if (!times(na, value_bytes, ab) || !times(nb, value_bytes, bb) || !ab || !bb)
        return false;
    auto pa = reinterpret_cast<std::uintptr_t>(a), pb = reinterpret_cast<std::uintptr_t>(b);
    return pa <= pb ? pb - pa >= ab : pa - pb >= bb;
}

struct Axis {
    Index size, stride;
};

// A contiguous spatial tail, optionally shared along leading read-only
// axes. Disallow overlapping distinct entries; accept permutations and gaps
// without copying the bank. Return the addressed span, in stored entries.
template <std::size_t N>
inline bool span(Index voxels, std::array<Axis, N> axes, bool shared, Index& out)
{
    if (!voxels)
        return false;
    std::sort(axes.begin(), axes.end(), [](Axis a, Axis b) { return a.stride < b.stride; });
    out = voxels;
    for (Axis a : axes) {
        if (!a.size)
            return false;
        if (a.size == 1 || (shared && !a.stride))
            continue;
        Index extra;
        if (a.stride < out || !times(a.size - 1, a.stride, extra) || !plus(out, extra, out))
            return false;
    }
    return true;
}

#ifdef __CUDACC__
#define MRLANG_BOUNDARY_INLINE __device__ __forceinline__
#else
#define MRLANG_BOUNDARY_INLINE inline
#endif

// Strides count logical entries, including complex pairs stored narrowly.
// Item axes are independent of the contraction (e.g. basis coefficients);
// weights may share any such axis without expanding the map bank.
struct Layout {
    Index rows, cols, items, voxels;
    Index map_row, map_col, map_item;
    Index image_col, image_item;

    bool valid(Index map_entries, Index image_entries) const
    {
        Index weights, images;
        return span(voxels, std::array<Axis, 3>{{{rows, map_row}, {cols, map_col}, {items, map_item}}},
                    true, weights) &&
               span(voxels, std::array<Axis, 2>{{{cols, image_col}, {items, image_item}}},
                    false, images) && weights <= map_entries && images <= image_entries;
    }

    MRLANG_BOUNDARY_INLINE Index weight(Index row, Index col, Index item, Index g) const
    {
        return row * map_row + col * map_col + item * map_item + g;
    }

    MRLANG_BOUNDARY_INLINE Index image(Index col, Index item, Index g) const
    {
        return col * image_col + item * image_item + g;
    }
};

// The caller supplies its native scalar operations and stored-map reader:
// the same algebra works for full maps, real weights, and narrow complex
// pairs (lines.cuh::pair_of), and does not widen a bank.  Once Layout has
// been checked on the host the pass needs neither bounds checks nor tables.
template <class Value, class Read, class Algebra>
MRLANG_BOUNDARY_INLINE Value load(const Layout& l, const Value* image, Read map,
                                  Algebra a, Index row, Index item, Index g)
{
    Value sum = a.zero();
    for (Index col = 0; col < l.cols; ++col)
        sum = a.add(sum, a.mul(image[l.image(col, item, g)], map(l.weight(row, col, item, g))));
    return sum;
}

// Each thread owns a voxel and a pass owns one row. Rows sharing an image
// must execute in order (or use independent partials). The first row can
// initialize the answer; later rows add their adjoint contribution.
template <class Value, class Read, class Algebra>
MRLANG_BOUNDARY_INLINE void store(const Layout& l, Value* image, Read map, Algebra a,
                                 Index row, Index item, Index g, Value value, bool adds)
{
    for (Index col = 0; col < l.cols; ++col) {
        Value v = a.mul_conj(value, map(l.weight(row, col, item, g)));
        Value& to = image[l.image(col, item, g)];
        to = adds ? a.add(to, v) : v;
    }
}

#undef MRLANG_BOUNDARY_INLINE

struct Bytes {
    Index explicit_grid, working;
};

// Conservative working-set admission, not a latency prediction. Count the
// full materialized boundary versus a bank of the padded transform tiles,
// including other live scratch reported by the caller. A separate pass cost
// model may decline a fitting schedule for arithmetic/traffic reasons.
inline bool fits(const Layout& l, Index rows_at_once, Index items_at_once,
                 Index padded_voxels, Index value_bytes, Index other_working,
                 Index budget, Bytes& cost)
{
    if (!l.rows || !l.cols || !l.items || !l.voxels || !rows_at_once || !items_at_once ||
        rows_at_once > l.rows || items_at_once > l.items || padded_voxels < l.voxels || !value_bytes)
        return false;
    Index grid, tile, bytes;
    if (!times(l.rows, l.items, grid) || !times(grid, l.voxels, grid) ||
        !times(grid, value_bytes, grid) || !times(rows_at_once, items_at_once, tile) ||
        !times(tile, padded_voxels, tile) || !times(tile, value_bytes, bytes) ||
        !plus(bytes, other_working, bytes))
        return false;
    cost = {grid, bytes};
    return bytes < grid && bytes <= budget;
}

} // namespace mrlang::line_boundary
