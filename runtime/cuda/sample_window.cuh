#pragma once

// A separable interpolation pass. The plan supplies a window on each
// axis, ordered fastest first. The caller supplies the boundary and
// load/store operations. No arrays of tensor-product weights or addresses.
// Instantiate once per rank and width, independently of maps, samples,
// sorting policy, transforms and the number of right-hand sides.
namespace mrlang_sampling {

template <int rank, int width> struct Window {
  static_assert(rank > 0 && rank <= 3 && width > 0);
  const float (&tap)[3][width];
  const int *start;

  // Contract the fastest axis first. A periodic window can cross either
  // edge. The planner guarantees width <= extent and one wrap suffices.
  template <class Value, int axis = rank - 1, class Load>
  __device__ __forceinline__ Value gather(const int *shape, Load load, int outer = 0) const {
    Value sum{};
    const int n = shape[axis];
    const int first = start[axis] < 0 ? start[axis] + n : start[axis];
    for (int i = 0; i < width; ++i) {
      const int j = first + i;
      const int at = outer * n + (j < n ? j : j - n);
      Value v;
      if constexpr (axis == 0)
        v = load(at);
      else
        v = gather<Value, axis - 1>(shape, load, at);
      sum.x += v.x * tap[axis][i];
      sum.y += v.y * tap[axis][i];
    }
    return sum;
  }

  // Transpose into a tile with a halo. The caller wraps the tile on
  // writeback. Preserve scale * z * y before the last multiplication
  // along x, where the accumulator can round and add atomically.
  template <int axis = rank - 1, class Value, class Add>
  __device__ __forceinline__ void spread(const int *shape, const int *origin, Value v,
                                          float scale, Add add, int outer = 0) const {
    const int first = outer * shape[axis] + start[axis] - origin[axis];
    if constexpr (axis == 0) {
      const float re = v.x * scale, im = v.y * scale;
      for (int i = 0; i < width; ++i)
        add(first + i, re * tap[0][i], im * tap[0][i]);
    } else {
      for (int i = 0; i < width; ++i)
        spread<axis - 1>(shape, origin, v, scale * tap[axis][i], add, first + i);
    }
  }
};

} // namespace mrlang_sampling
