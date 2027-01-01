/* Copies that turn the fastest axis: places along the readout brought in front of their
 * planes, and back.
 *
 * Lines along axis `a`, one behind the other in `in`, become columns of `b`, one behind
 * the other in `out`.  A block has a square of them in shared memory, so that both sides
 * go in whole pieces of 256 bytes.  Entry by entry every one is a piece of its own,
 * kilobytes from the next (A40, 64 places of 256^3 with 8 coils: 1.0 ms, PyTorch 3.9).
 */
#ifndef MRLANG_TURNED_CUH
#define MRLANG_TURNED_CUH

#include <cuda_runtime.h>

#include <cstdint>

namespace mrlang_turned {
namespace { // a copy for every file that includes it

struct Turned {
  int64_t na, nb, nc, nd;
  int64_t a, b, c[2], d[2]; // strides: of `a` in out, of `b` in in, of the others in both
};
constexpr int SQUARE = 32, THREADS = 256;

/// An entry as it is; `turned` takes one of these to write another kind.
struct Same {
  template <class T> __device__ T operator()(T v) const { return v; }
};
/// Where an entry is written; `turned` takes one of these to do more there.
struct There {
  static constexpr bool SUMS = false; // `store` returns what `total` then adds up
  template <class U> __device__ void store(U *to, U v) const { *to = v; }
};

template <class T, class U, class As, class Into>
__global__ void turned_kernel(const T *in, U *out, Turned t, As as, Into onto) {
  // A value more a row: the threads of a warp read down it, each at a bank of its own.
  __shared__ U square[SQUARE * (SQUARE + 1)];
  const int64_t a0 = int64_t(blockIdx.x) * SQUARE, b0 = int64_t(blockIdx.y) * SQUARE;
  const int64_t c = blockIdx.z % t.nc, d = blockIdx.z / t.nc;
  in += a0 + b0 * t.b + c * t.c[0] + d * t.d[0];
  out += a0 * t.a + b0 + c * t.c[1] + d * t.d[1];
  for (int k = threadIdx.x; k < SQUARE * SQUARE; k += blockDim.x) {
    const int i = k % SQUARE, j = k / SQUARE;
    if (a0 + i < t.na && b0 + j < t.nb)
      square[j * (SQUARE + 1) + i] = as(in[j * t.b + i]);
  }
  __syncthreads();
  double sum = 0;
  for (int k = threadIdx.x; k < SQUARE * SQUARE; k += blockDim.x) {
    const int i = k / SQUARE, j = k % SQUARE;
    if (a0 + i >= t.na || b0 + j >= t.nb)
      continue;
    if constexpr (Into::SUMS)
      sum += onto.store(out + i * t.a + j, square[j * (SQUARE + 1) + i]);
    else
      onto.store(out + i * t.a + j, square[j * (SQUARE + 1) + i]);
  }
  if constexpr (Into::SUMS) {
    const size_t block = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    onto.total(sum, reinterpret_cast<double *>(square), block, threadIdx.x, blockDim.x);
  }
}

/// out = in, arrays of four axes; false, and nothing done, where the fastest axis is the
/// same in both, or not in one piece.  `as` makes an entry of `out` of one of `in`, and
/// `onto` writes it.
template <class T, class U, class As = Same, class Into = There>
bool turned(const T *in, const int64_t *from, U *out, const int64_t *into, const int64_t *shape,
            cudaStream_t stream, As as = As(), Into onto = Into()) {
  int a = -1, b = -1, rest[4], many = 0;
  for (const int64_t least : {1, 2}) // an axis of one entry only where there is no other
    for (int k = 0; k < 4; ++k) {
      a = shape[k] >= least && from[k] == 1 ? k : a;
      b = shape[k] >= least && into[k] == 1 ? k : b;
    }
  if (a < 0 || b < 0 || a == b)
    return false;
  for (int k = 0; k < 4; ++k)
    if (k != a && k != b)
      rest[many++] = k;
  const int d = rest[0], c = rest[1];
  const Turned t = {shape[a], shape[b], shape[c], shape[d], into[a], from[b],
                    {from[c], into[c]}, {from[d], into[d]}};
  const int64_t most = 65535; // blocks along y and z
  // Check before rounding and narrowing the grid to dim3. The CUDA grid
  // dimensions on supported architectures are at most (2^31-1, 65535, 65535).
  if (t.nc <= 0 || t.nd <= 0 || t.nc > most / t.nd || t.nb > most * SQUARE ||
      t.na > int64_t(INT32_MAX) * SQUARE)
    return false;
  const dim3 grid(unsigned((t.na + SQUARE - 1) / SQUARE), unsigned((t.nb + SQUARE - 1) / SQUARE),
                  unsigned(t.nc * t.nd));
  turned_kernel<T, U, As, Into><<<grid, THREADS, 0, stream>>>(in, out, t, as, onto);
  return true;
}

/// `items` arrays of three axes, one behind the other from `x` on, turned where they lie,
/// with the memory of one beside them: each goes to the place of the one before, which
/// has left it, and the first, by way of `spare`, to the last.  `back` undoes that.  `state`
/// is 1 as long as they are turned, written here so that nothing comes between.
template <class T>
bool turned_within(T *x, int64_t items, const int64_t *from, const int64_t *into,
                   const int64_t *shape, bool back, T *spare, int *state, cudaStream_t stream) {
  const int64_t one = shape[0] * shape[1] * shape[2] * shape[3];
  const int64_t *here = back ? into : from, *there = back ? from : into;
  const int64_t first = back ? items - 1 : 0, last = items - 1 - first, step = back ? -1 : 1;
  if (!turned(x + first * one, here, spare, there, shape, stream))
    return false;
  *state = 1;
  for (int64_t i = first; i != last; i += step)
    turned(x + (i + step) * one, here, x + i * one, there, shape, stream);
  cudaMemcpyAsync(x + last * one, spare, one * sizeof(T), cudaMemcpyDeviceToDevice, stream);
  *state = !back;
  return true;
}

} // namespace
} // namespace mrlang_turned

#endif
