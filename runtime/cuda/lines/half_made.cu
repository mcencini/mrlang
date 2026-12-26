/* The first two axes of half_made.cuh. */
#include "half_made.cuh"

namespace mrlang_lines MRLANG_LOCAL {

/* A block: sample k along z, line y of the image. */
MRLANG_DEVICE void half_first(const Bank& a, cplx* half, cplx* t, size_t k, size_t y, unsigned tid, unsigned nthreads)
{
	for (size_t l = tid; l < a.m[2]; l += nthreads) {

		cplx v = czero();

		for (size_t j = 0; j < a.m[1]; j++)
			v = cadd(v, cmul(a.by[1][y * a.m[1] + j], a.core[(k * a.m[1] + j) * a.m[2] + l]));

		t[l] = v;
	}

	MRLANG_SYNC();

	for (size_t x = tid; x < a.n[2]; x += nthreads) {

		cplx v = czero();

		for (size_t l = 0; l < a.m[2]; l++)
			v = cadd(v, cmul(a.by[2][x * a.m[2] + l], t[l]));

		half[(k * a.n[1] + y) * a.n[2] + x] = v;
	}
}

/* A block: plane z of the image. */
MRLANG_DEVICE void half_last(const Bank& a, cplx* half, cplx* t, size_t z, unsigned tid, unsigned nthreads)
{
	for (size_t i = tid; i < a.m[1] * a.m[2]; i += nthreads) {

		cplx v = czero();

		for (size_t k = 0; k < a.m[0]; k++)
			v = cadd(v, cmul(a.by[0][z * a.m[0] + k], a.core[k * a.m[1] * a.m[2] + i]));

		t[i] = v;
	}

	MRLANG_SYNC();

	for (size_t i = tid; i < a.n[1] * a.m[2]; i += nthreads) {

		const size_t y = i / a.m[2], l = i % a.m[2];
		cplx v = czero();

		for (size_t j = 0; j < a.m[1]; j++)
			v = cadd(v, cmul(a.by[1][y * a.m[1] + j], t[j * a.m[2] + l]));

		half[z * a.n[1] * a.m[2] + i] = v;
	}
}

__global__ void half_first_kernel(Bank a, cplx* half)
{
	extern __shared__ __align__(16) unsigned char smem[];
	half_first(a, half, reinterpret_cast<cplx*>(smem), blockIdx.y, blockIdx.x, threadIdx.x, blockDim.x);
}

__global__ void half_last_kernel(Bank a, cplx* half)
{
	extern __shared__ __align__(16) unsigned char smem[];
	half_last(a, half, reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

bool half_made(const Bank& a, unsigned axis, HalfMade* out, cudaStream_t stream)
{
	const bool first = 0 == axis;
	const size_t m = a.m[axis], shared = sizeof(cplx) * a.m[2] * (first ? 1 : a.m[1]);
	const size_t entries = first ? m * a.n[1] * a.n[2] : a.n[0] * a.n[1] * m;
	const unsigned threads = (0 != tune().threads) ? tune().threads : 256;

	if ((a.m[0] < 2) || (a.m[1] < 2) || (a.m[2] < 2) || (shared > 48 * 1024))
		return false;

	cplx* const half = (cplx*)scratch(first ? 2 : 3, sizeof(cplx) * entries);

	if (nullptr == half)
		return false;

	if (first) {

		half_first_kernel<<<dim3((unsigned)a.n[1], (unsigned)m), threads, shared, stream>>>(a, half);
		*out = HalfMade{ half, a.by[0], (unsigned)m, 0, 0, a.n[2], 1, a.n[1] * a.n[2] };

	} else {

		half_last_kernel<<<(unsigned)a.n[0], threads, shared, stream>>>(a, half);
		*out = HalfMade{ half, a.by[2], (unsigned)m, 2, a.n[1] * m, m, 0, 1 };
	}

	return true;
}

} // namespace mrlang_lines
