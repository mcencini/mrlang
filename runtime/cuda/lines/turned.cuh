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

template <class T> __global__ void turned_kernel(const T *in, T *out, Turned t) {
  // A value more a row: the threads of a warp read down it, each at a bank of its own.
  __shared__ T square[SQUARE * (SQUARE + 1)];
  const int64_t a0 = int64_t(blockIdx.x) * SQUARE, b0 = int64_t(blockIdx.y) * SQUARE;
  const int64_t c = blockIdx.z % t.nc, d = blockIdx.z / t.nc;
  in += a0 + b0 * t.b + c * t.c[0] + d * t.d[0];
  out += a0 * t.a + b0 + c * t.c[1] + d * t.d[1];
  for (int k = threadIdx.x; k < SQUARE * SQUARE; k += blockDim.x) {
    const int i = k % SQUARE, j = k / SQUARE;
    if (a0 + i < t.na && b0 + j < t.nb)
      square[j * (SQUARE + 1) + i] = in[j * t.b + i];
  }
  __syncthreads();
  for (int k = threadIdx.x; k < SQUARE * SQUARE; k += blockDim.x) {
    const int i = k / SQUARE, j = k % SQUARE;
    if (a0 + i < t.na && b0 + j < t.nb)
      out[i * t.a + j] = square[j * (SQUARE + 1) + i];
  }
}

/// out = in, arrays of four axes; false, and nothing done, where the fastest axis is the
/// same in both, or not in one piece.
template <class T>
bool turned(const T *in, const int64_t *from, T *out, const int64_t *into, const int64_t *shape,
            cudaStream_t stream) {
  int a = -1, b = -1, rest[4], many = 0;
  for (int k = 0; k < 4; ++k) {
    a = shape[k] > 1 && from[k] == 1 ? k : a;
    b = shape[k] > 1 && into[k] == 1 ? k : b;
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
  if (t.nc * t.nd > most || t.nb > most * SQUARE)
    return false;
  const dim3 grid(unsigned((t.na + SQUARE - 1) / SQUARE), unsigned((t.nb + SQUARE - 1) / SQUARE),
                  unsigned(t.nc * t.nd));
  turned_kernel<T><<<grid, THREADS, 0, stream>>>(in, out, t);
  return true;
}

} // namespace
} // namespace mrlang_turned

#endif
