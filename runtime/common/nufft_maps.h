// A voxelwise map matrix, with contiguous voxels and independently strided
// coils and image sets.  Strides are in complex entries, including when a map
// is stored in bfloat16 pairs. A coefficient can be selected by moving the
// base pointers; nothing needs to be expanded along that axis.
#pragma once

#include <cstdint>
#include <cstring>

struct MrlangMapLayout {
  int64_t coil, set, image;
  int sets, pairs;
};

namespace mrlang_nufft_maps {

#ifdef __CUDACC__
#define MRLANG_MAP_INLINE __device__ __forceinline__
#else
#define MRLANG_MAP_INLINE inline
#endif

// As pair_of in runtime/cuda/lines/lines.cuh: read the two stored upper halves
// of IEEE float32, without making a widened map array.
MRLANG_MAP_INLINE float widen(uint16_t half) {
  unsigned bits = (unsigned)half << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
#endif
}

template <class CX>
MRLANG_MAP_INLINE CX at(const void *maps, const MrlangMapLayout &layout,
                       int coil, int set, int64_t voxel) {
  const int64_t k = coil * layout.coil + set * layout.set + voxel;
  if (!layout.pairs)
    return static_cast<const CX *>(maps)[k];
  const auto *pair = static_cast<const uint16_t *>(maps) + 2 * k;
  return CX{widen(pair[0]), widen(pair[1])};
}

#undef MRLANG_MAP_INLINE

} // namespace mrlang_nufft_maps
