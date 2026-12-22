/*
 * The Toeplitz normal of one coil against the whole function at once, in
 * cuFFTDx kernels compiled ahead of time, on a grid whose axes need not be
 * equal.
 *
 * The normal convolves the image with the point spread function, whose
 * support is twice the image less one along each axis.  BART takes the
 * convolution on the grid doubled along each axis, decomposed into eight sets
 * of frequencies, each a transform of the image's own size; the pair kernels
 * (paired.cu) share two of them at a time.  Here the convolution is taken
 * whole: along each axis the image is zero-filled to a length P of at least
 * twice its own less one and transformed at that length, so the passes along
 * z and y are taken once for every set, and the pass along x multiplies by
 * the function, transforms back and crops in one kernel.  P is the shortest
 * length of BARTORCH_OCTET_SIZES that is long enough, which need not be twice
 * the image: a length cuFFTDx transforms only by Bluestein's algorithm (an
 * image of 440, doubled to 880 = 2^4 5 11) is served by the next one it
 * transforms directly (900).
 *
 * The function is made once, on the grid of lengths P, from the point spread
 * function: from the samples themselves where the operator has them, by a
 * type 1 transform in double precision (finufft.c), and otherwise from BART's
 * eight sets, put back together on the doubled grid and transformed back.
 * Made in single precision, from positions rounded to floats, a function a
 * few hundred points along an axis comes no closer than 1e-4 to the exact one
 * however small the tolerance; made in double precision it leaves the normal
 * as accurate as its single-precision convolution, a few 1e-7.
 *
 * The passes along z and y stage a tile of lines side by side along x through
 * shared memory, so every access to the card's memory runs along x, and a
 * tile that runs past the end of x reads zeros and writes nothing.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include <cufft.h>

#include "misc/debug.h"
#include "misc/misc.h"

#include "num/gpuops.h"

#include "ops/paired.cuh"
#include "octet_sizes.h"

/* substitute/finufft.c */
extern "C" int bartorch_finufft_spread_double(const int64_t n_modes[3], int64_t M, double* x, double* y, double* z,
		cufftDoubleComplex* c, double eps, double upsampling, cufftDoubleComplex* f);

using namespace cufftdx;
using namespace paired;

namespace {

/* Lines of P side by side: as many of 16, 8 or 4 as fit in the 48 kB every
 * card gives a block.  Wider tiles, up to the 64 kB an sm_75 card allows,
 * measured no faster at 900 on an A40. */
template <unsigned P>
struct Lines {

	static constexpr size_t budget = 48 * 1024;
	static constexpr unsigned tile = (sizeof(cplx) * P * 17 <= budget) ? 16 : ((sizeof(cplx) * P * 9 <= budget) ? 8 : 4);
	static constexpr unsigned pitch = tile + 1;

	using F = FFT1<P, fft_direction::forward, tile>;
	using I = FFT1<P, fft_direction::inverse, tile>;

	static constexpr size_t smem = cmax(sizeof(cplx) * P * pitch, cmax(F::shared_memory_size, I::shared_memory_size));
};

/* Rows along x transformed whole, two to a block: four and eight measured
 * slower at 900 on an A40. */
template <unsigned P>
struct Rows {

	static constexpr unsigned lines = 2;

	using F = FFT1<P, fft_direction::forward, lines>;
	using I = FFT1<P, fft_direction::inverse, lines>;

	static constexpr size_t smem = cmax(F::shared_memory_size, I::shared_memory_size);
};

/* Where a pass's lines lie: the tile of a block starts at x = blockIdx.x *
 * tile, of nx; a line's elements are S apart and a block's row (blockIdx.y)
 * is O from the next, in what is read and in what is written; `n_in`
 * elements of a line are read, the rest zero, and `n_out` written. */
struct Geom {

	size_t nx;
	size_t S_in, O_in;
	size_t S_out, O_out;
	unsigned n_in, n_out;
};

__device__ inline cplx czero(void) { cplx z; z.x = 0.f; z.y = 0.f; return z; }

/* A tile of lines along z or y: read `n_in` -- `op.load(g)` -- transform at
 * length P, write the first `n_out` -- `op.store(g, v)`. */
template <unsigned P, class FFT, class Op>
__global__ void __launch_bounds__(FFT::max_threads_per_block) strided(Geom m, Op op)
{
	using L = Lines<P>;
	constexpr unsigned T = L::tile;
	constexpr unsigned Q = L::pitch;

	extern __shared__ __align__(16) unsigned char smem[];
	cplx* tile = reinterpret_cast<cplx*>(smem);

	const size_t x0 = (size_t)blockIdx.x * T;
	const size_t in = x0 + (size_t)blockIdx.y * m.O_in;
	const size_t out = x0 + (size_t)blockIdx.y * m.O_out;
	const unsigned tid = threadIdx.x + threadIdx.y * FFT::block_dim.x;
	const unsigned nthreads = FFT::block_dim.x * FFT::block_dim.y;

	for (unsigned k = tid; k < m.n_in * T; k += nthreads) {

		unsigned c = k % T, j = k / T;
		tile[j * Q + c] = (x0 + c < m.nx) ? op.load(in + (size_t)j * m.S_in + c) : czero();
	}

	__syncthreads();

	cplx r[FFT::storage_size];

#pragma unroll
	for (unsigned i = 0; i < FFT::storage_size; i++) {

		unsigned e = threadIdx.x + i * FFT::stride;
		r[i] = ((i < FFT::elements_per_thread) && (e < m.n_in)) ? tile[e * Q + threadIdx.y] : czero();
	}

	__syncthreads();
	FFT().execute(r, smem);
	__syncthreads();

#pragma unroll
	for (unsigned i = 0; i < FFT::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * FFT::stride;

		if (e < m.n_out)
			tile[e * Q + threadIdx.y] = r[i];
	}

	__syncthreads();

	for (unsigned k = tid; k < m.n_out * T; k += nthreads) {

		unsigned c = k % T, j = k / T;

		if (x0 + c < m.nx)
			op.store(out + (size_t)j * m.S_out + c, tile[j * Q + c]);
	}
}

/* In along z: the coefficient times the map. */
struct ZIn {

	const cplx* src;
	const cplx* map;
	cplx* dst;

	__device__ cplx load(size_t g) const { return (NULL != map) ? cmul(src[g], map[g]) : src[g]; }
	__device__ void store(size_t g, cplx v) const { dst[g] = v; }
};

struct Plain {

	const cplx* src;
	cplx* dst;

	__device__ cplx load(size_t g) const { return src[g]; }
	__device__ void store(size_t g, cplx v) const { dst[g] = v; }
};

/* Out along z: the map's conjugate and the scale, added to the answer. */
struct ZOut {

	const cplx* src;
	const cplx* map;
	cplx* dst;
	float scale;

	__device__ cplx load(size_t g) const { return src[g]; }

	__device__ void store(size_t g, cplx v) const
	{
		cplx w = (NULL != map) ? cmulc(v, map[g]) : v;
		cplx d = dst[g];
		d.x += scale * w.x;
		d.y += scale * w.y;
		dst[g] = d;
	}
};

/* The pass along x: per row of `n` -- `rows` of them, `nx` apart -- the
 * transform at length P, the multiplication by the function's row, the
 * transform back and the first `n` written where they were read. */
template <unsigned P>
__global__ void __launch_bounds__(Rows<P>::F::max_threads_per_block) along_x(cplx* B, const float* K, size_t rows, size_t nx)
{
	using R = Rows<P>;
	using F = typename R::F;
	using I = typename R::I;

	extern __shared__ __align__(16) unsigned char smem[];

	const size_t row = (size_t)blockIdx.x * R::lines + threadIdx.y;
	const bool live = row < rows;

	cplx* line = B + row * nx;
	const float* k = K + row * P;

	cplx r[F::storage_size];

#pragma unroll
	for (unsigned i = 0; i < F::storage_size; i++) {

		unsigned e = threadIdx.x + i * F::stride;
		r[i] = (live && (i < F::elements_per_thread) && (e < nx)) ? line[e] : czero();
	}

	F().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < F::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * F::stride;

		if (live && (e < P)) {

			float w = k[e];
			r[i].x *= w;
			r[i].y *= w;
		}
	}

	__syncthreads();
	I().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < I::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * I::stride;

		if (live && (e < nx))
			line[e] = r[i];
	}
}

template <class K>
bool allow(K kernel, size_t smem)
{
	return cudaSuccess == cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}

template <unsigned P>
int prepare(void)
{
	using L = Lines<P>;
	using R = Rows<P>;

	int device = 0;
	int optin = 0;

	if ((cudaSuccess != cudaGetDevice(&device))
	    || (cudaSuccess != cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device))
	    || ((size_t)optin < L::smem) || ((size_t)optin < R::smem)
	    || !allow(strided<P, typename L::F, ZIn>, L::smem) || !allow(strided<P, typename L::F, Plain>, L::smem)
	    || !allow(strided<P, typename L::I, Plain>, L::smem) || !allow(strided<P, typename L::I, ZOut>, L::smem)
	    || !allow(along_x<P>, R::smem)) {

		cudaGetLastError();
		return -1;
	}

	return 0;
}

/* What a coil's passes are handed: the image (nz, ny, nx), the lengths it is
 * transformed at, and the two volumes in transit -- A, (Pz, ny, nx), after
 * the pass along z, and B, (Pz, Py, nx), after the one along y. */
struct Run {

	size_t nx, ny, nz;
	unsigned Py, Pz;
	cplx* A;
	cplx* B;
};

template <unsigned P>
dim3 tiles(size_t nx, size_t rows)
{
	return dim3((unsigned)((nx + Lines<P>::tile - 1) / Lines<P>::tile), (unsigned)rows);
}

/* Along z, at P = Pz: rows are y. */
template <unsigned P>
void z_in(const Run& r, const cplx* src, const cplx* map, cudaStream_t stream)
{
	using L = Lines<P>;
	const size_t plane = r.nx * r.ny;
	Geom m = { r.nx, plane, r.nx, plane, r.nx, (unsigned)r.nz, P };

	strided<P, typename L::F, ZIn><<<tiles<P>(r.nx, r.ny), L::F::block_dim, L::smem, stream>>>(m, ZIn{ src, map, r.A });
}

template <unsigned P>
void z_out(const Run& r, cplx* dst, const cplx* map, float scale, cudaStream_t stream)
{
	using L = Lines<P>;
	const size_t plane = r.nx * r.ny;
	Geom m = { r.nx, plane, r.nx, plane, r.nx, P, (unsigned)r.nz };

	strided<P, typename L::I, ZOut><<<tiles<P>(r.nx, r.ny), L::I::block_dim, L::smem, stream>>>(m, ZOut{ r.A, map, dst, scale });
}

/* Along y, at P = Py: rows are the Pz planes. */
template <unsigned P>
void y_in(const Run& r, cudaStream_t stream)
{
	using L = Lines<P>;
	Geom m = { r.nx, r.nx, r.nx * r.ny, r.nx, r.nx * P, (unsigned)r.ny, P };

	strided<P, typename L::F, Plain><<<tiles<P>(r.nx, r.Pz), L::F::block_dim, L::smem, stream>>>(m, Plain{ r.A, r.B });
}

template <unsigned P>
void y_out(const Run& r, cudaStream_t stream)
{
	using L = Lines<P>;
	Geom m = { r.nx, r.nx, r.nx * P, r.nx, r.nx * r.ny, P, (unsigned)r.ny };

	strided<P, typename L::I, Plain><<<tiles<P>(r.nx, r.Pz), L::I::block_dim, L::smem, stream>>>(m, Plain{ r.B, r.A });
}

/* Along x, at P = Px: rows are the Pz Py lines of B. */
template <unsigned P>
void x_pass(const Run& r, const float* K, cudaStream_t stream)
{
	using R = Rows<P>;
	const size_t rows = (size_t)r.Pz * r.Py;

	along_x<P><<<(unsigned)((rows + R::lines - 1) / R::lines), R::F::block_dim, R::smem, stream>>>(r.B, K, rows, r.nx);
}

struct Entry {

	unsigned n;
	int (*prepare)(void);
	void (*z_in)(const Run&, const cplx*, const cplx*, cudaStream_t);
	void (*y_in)(const Run&, cudaStream_t);
	void (*x_pass)(const Run&, const float*, cudaStream_t);
	void (*y_out)(const Run&, cudaStream_t);
	void (*z_out)(const Run&, cplx*, const cplx*, float, cudaStream_t);
};

#define BARTORCH_OCTET_ENTRY(n) { n, prepare<n>, z_in<n>, y_in<n>, x_pass<n>, y_out<n>, z_out<n> },

const Entry table[] = { BARTORCH_OCTET_SIZES(BARTORCH_OCTET_ENTRY) };

/* The first compiled length at least `need`, whose kernels the card runs. */
const Entry* entry_for(bart_dim_t need)
{
	const Entry* best = NULL;

	for (const Entry& e : table)
		if (((bart_dim_t)e.n >= need) && ((NULL == best) || (e.n < best->n)))
			best = &e;

	return ((NULL == best) || (0 != best->prepare())) ? NULL : best;
}

/* The doubled grid's function back together from BART's eight sets: along
 * each axis, set s holds the frequencies k = 2 j + c[s] (mod 2 n). */
struct Axes {

	int64_t n[3];
	int64_t c[3][2];
	int set[2][2][2];
};

__global__ void assemble(cufftComplex* K2, const float* sets, int64_t V, Axes a)
{
	const int64_t nx = 2 * a.n[0], ny = 2 * a.n[1], nz = 2 * a.n[2];
	const int64_t total = nx * ny * nz;

	for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {

		int64_t k[3] = { i % nx, (i / nx) % ny, i / (nx * ny) };
		int64_t j[3];
		int s[3];

		for (int d = 0; d < 3; d++) {

			int64_t t = ((k[d] - a.c[d][0]) % (2 * a.n[d]) + 2 * a.n[d]) % (2 * a.n[d]);
			s[d] = (int)(t & 1);

			if (1 == s[d])
				t = ((k[d] - a.c[d][1]) % (2 * a.n[d]) + 2 * a.n[d]) % (2 * a.n[d]);

			j[d] = t / 2;
		}

		const float v = sets[a.set[s[2]][s[1]][s[0]] * V + (j[2] * a.n[1] + j[1]) * a.n[0] + j[0]];

		K2[i].x = v;
		K2[i].y = 0.f;
	}
}

/* The point spread function, from the doubled grid onto the grid of lengths
 * P: offsets 0 .. n - 1 where they are, offsets -(n - 1) .. -1 at the end,
 * zeros between; `scale` as well. */
__global__ void embed(cufftComplex* h, const cufftComplex* h2, Axes a, int64_t Px, int64_t Py, int64_t Pz, float scale)
{
	const int64_t P[3] = { Px, Py, Pz };
	const int64_t total = Px * Py * Pz;

	for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {

		int64_t k[3] = { i % Px, (i / Px) % Py, i / (Px * Py) };
		int64_t src[3];
		bool inside = true;

		for (int d = 0; d < 3; d++) {

			int64_t off = (k[d] < a.n[d]) ? k[d] : ((k[d] > P[d] - a.n[d]) ? k[d] - P[d] : P[d]);

			inside = inside && (off != P[d]);
			src[d] = (off + 2 * a.n[d]) % (2 * a.n[d]);
		}

		cufftComplex v;
		v.x = 0.f;
		v.y = 0.f;

		if (inside) {

			v = h2[(src[2] * 2 * a.n[1] + src[1]) * 2 * a.n[0] + src[0]];
			v.x *= scale;
			v.y *= scale;
		}

		h[i] = v;
	}
}

__global__ void real_part(float* K, const cufftComplex* h, int64_t total)
{
	for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x)
		K[i] = h[i].x;
}

/* An unnormalised 3D transform of (nz, ny, nx) in place. */
bool transform(cufftComplex* x, int64_t nz, int64_t ny, int64_t nx, int direction, cudaStream_t stream)
{
	cufftHandle plan;

	if (CUFFT_SUCCESS != cufftPlan3d(&plan, (int)nz, (int)ny, (int)nx, CUFFT_C2C))
		return false;

	bool ok = (CUFFT_SUCCESS == cufftSetStream(plan, stream)) && (CUFFT_SUCCESS == cufftExecC2C(plan, x, x, direction));

	cufftDestroy(plan);

	return ok;
}

/* The function's offsets -(n - 1) .. n - 1 from the modes -n .. n - 1 a type 1
 * transform answers on, laid on the grid of lengths P as `embed` lays them;
 * `scale` as well. */
__global__ void embed_modes(cufftDoubleComplex* h, const cufftDoubleComplex* f, Axes a, int64_t Px, int64_t Py, int64_t Pz, double scale)
{
	const int64_t P[3] = { Px, Py, Pz };
	const int64_t total = Px * Py * Pz;

	for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {

		int64_t k[3] = { i % Px, (i / Px) % Py, i / (Px * Py) };
		int64_t src[3];
		bool inside = true;

		for (int d = 0; d < 3; d++) {

			int64_t off = (k[d] < a.n[d]) ? k[d] : ((k[d] > P[d] - a.n[d]) ? k[d] - P[d] : P[d]);

			inside = inside && (off != P[d]);
			src[d] = off + a.n[d];
		}

		cufftDoubleComplex v;
		v.x = 0.;
		v.y = 0.;

		if (inside) {

			v = f[(src[2] * 2 * a.n[1] + src[1]) * 2 * a.n[0] + src[0]];
			v.x *= scale;
			v.y *= scale;
		}

		h[i] = v;
	}
}

__global__ void real_part_double(float* K, const cufftDoubleComplex* h, int64_t total)
{
	for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x)
		K[i] = (float)h[i].x;
}

/* An unnormalised forward 3D transform of (nz, ny, nx) in place, in double
 * precision. */
bool transform_double(cufftDoubleComplex* x, int64_t nz, int64_t ny, int64_t nx, cudaStream_t stream)
{
	cufftHandle plan;

	if (CUFFT_SUCCESS != cufftPlan3d(&plan, (int)nz, (int)ny, (int)nx, CUFFT_Z2Z))
		return false;

	bool ok = (CUFFT_SUCCESS == cufftSetStream(plan, stream)) && (CUFFT_SUCCESS == cufftExecZ2Z(plan, x, x, CUFFT_FORWARD));

	cufftDestroy(plan);

	return ok;
}

} // namespace

struct bartorch_octet {

	const Entry* x;
	const Entry* y;
	const Entry* z;
	size_t nx, ny, nz;
	float* K;			/* on the card: (Pz, Py, Px), real */
	float scale;
	int refs;			/* operators sharing the function, and the cache */
};

/* The kernels around a function made on the card, which they then own; NULL,
 * with the function let go, where it was not made. */
static struct bartorch_octet* octet(const bart_dim_t dims[3], const Entry* x, const Entry* y, const Entry* z, float* K)
{
	if ((NULL == K) || (cudaSuccess != cudaGetLastError())) {

		cudaGetLastError();
		cudaFree(K);
		return NULL;
	}

	struct bartorch_octet* o = (struct bartorch_octet*)xmalloc(sizeof *o);

	o->x = x;
	o->y = y;
	o->z = z;
	o->nx = (size_t)dims[0];
	o->ny = (size_t)dims[1];
	o->nz = (size_t)dims[2];
	o->K = K;
	o->scale = (float)(1. / ((double)x->n * y->n * z->n));
	o->refs = 1;

	debug_printf(DP_DEBUG1, "bartorch: octet kernels for %zu x %zu x %zu at %u x %u x %u\n",
			o->nx, o->ny, o->nz, x->n, y->n, z->n);

	return o;
}

/* The octet kernels for an image of `dims` -- (x, y, z) -- with the function
 * made from BART's eight sets `sets`, real, on the host, set i at i * V, and
 * their shifts as `bartorch_psf_shift` gives them: zero or half a cell along
 * each axis.  NULL where an axis has no kernels long enough, the card cannot
 * run them, or the function cannot be made. */
extern "C" struct bartorch_octet* bartorch_octet_create(const bart_dim_t dims[3], const float* sets, const float (*shifts)[3])
{
	const Entry* x = entry_for(2 * dims[0] - 1);
	const Entry* y = entry_for(2 * dims[1] - 1);
	const Entry* z = entry_for(2 * dims[2] - 1);

	if ((NULL == x) || (NULL == y) || (NULL == z))
		return NULL;

	Axes a;
	bool seen[2][2][2] = { };

	for (int d = 0; d < 3; d++) {

		a.n[d] = dims[d];
		a.c[d][0] = a.c[d][1] = -1;
	}

	for (int i = 0; i < 8; i++) {

		int b[3];

		for (int d = 0; d < 3; d++) {

			b[d] = (0.f != shifts[i][d]) ? 1 : 0;

			/* Set s holds k = 2 (j - shift) - n: its transform at j is the
			 * doubled grid's there. */
			int64_t c = (int64_t)lround(-2. * shifts[i][d]) - a.n[d];
			a.c[d][b[d]] = ((c % (2 * a.n[d])) + 2 * a.n[d]) % (2 * a.n[d]);
		}

		if (seen[b[2]][b[1]][b[0]])
			return NULL;

		seen[b[2]][b[1]][b[0]] = true;
		a.set[b[2]][b[1]][b[0]] = i;
	}

	for (int d = 0; d < 3; d++)
		if ((a.c[d][0] < 0) || (a.c[d][1] < 0) || (0 == ((a.c[d][0] ^ a.c[d][1]) & 1)))
			return NULL;

	const int64_t V = a.n[0] * a.n[1] * a.n[2];
	const int64_t D = 8 * V;
	const int64_t Px = x->n, Py = y->n, Pz = z->n;
	const int64_t W = Px * Py * Pz;

	cudaStream_t stream = cuda_get_stream();

	float* setsd = NULL;
	cufftComplex* K2 = NULL;
	cufftComplex* h = NULL;
	float* K = NULL;
	bool ok = false;

	if (   (cudaSuccess == cudaMalloc((void**)&setsd, sizeof(float) * D))
	    && (cudaSuccess == cudaMemcpyAsync(setsd, sets, sizeof(float) * D, cudaMemcpyHostToDevice, stream))
	    && (cudaSuccess == cudaMalloc((void**)&K2, sizeof(cufftComplex) * D))) {

		assemble<<<1024, 256, 0, stream>>>(K2, setsd, V, a);
		cudaFreeAsync(setsd, stream);
		setsd = NULL;

		ok =    transform(K2, 2 * a.n[2], 2 * a.n[1], 2 * a.n[0], CUFFT_INVERSE, stream)
		     && (cudaSuccess == cudaMalloc((void**)&h, sizeof(cufftComplex) * W));

		if (ok) {

			embed<<<1024, 256, 0, stream>>>(h, K2, a, Px, Py, Pz, (float)(1. / (double)V));

			ok =    transform(h, Pz, Py, Px, CUFFT_FORWARD, stream)
			     && (cudaSuccess == cudaMalloc((void**)&K, sizeof(float) * W));

			if (ok)
				real_part<<<1024, 256, 0, stream>>>(K, h, W);
		}
	}

	cudaStreamSynchronize(stream);
	cudaFree(setsd);
	cudaFree(K2);
	cudaFree(h);

	return octet(dims, x, y, z, ok ? K : NULL);
}

/* The octet kernels for an image of `dims` -- (x, y, z) -- with the function
 * made in double precision from the M samples themselves: their positions in
 * radians, x then y then z, M apart, and the squared magnitude of their
 * weights, or NULL where there are none; both on the host.  The function is
 * h(m) = sum_j w_j exp(i k_j . m) / V over the offsets m the image reaches,
 * from a type 1 transform at `eps` (finufft.c).  NULL where an axis has no
 * kernels long enough, the card cannot run them, or the function cannot be
 * made. */
extern "C" struct bartorch_octet* bartorch_octet_create_exact(const bart_dim_t dims[3], int64_t M, const double* radians,
		const double* weights, double eps, double upsampling)
{
	const Entry* x = entry_for(2 * dims[0] - 1);
	const Entry* y = entry_for(2 * dims[1] - 1);
	const Entry* z = entry_for(2 * dims[2] - 1);

	if ((NULL == x) || (NULL == y) || (NULL == z) || (M < 1))
		return NULL;

	Axes a;

	for (int d = 0; d < 3; d++)
		a.n[d] = dims[d];

	const int64_t V = a.n[0] * a.n[1] * a.n[2];
	const int64_t modes[3] = { 2 * a.n[0], 2 * a.n[1], 2 * a.n[2] };
	const int64_t Px = x->n, Py = y->n, Pz = z->n;
	const int64_t W = Px * Py * Pz;

	/* The strengths, made complex on the host. */
	cufftDoubleComplex* c = (cufftDoubleComplex*)malloc(sizeof(cufftDoubleComplex) * (size_t)M);

	if (NULL == c)
		return NULL;

	for (int64_t j = 0; j < M; j++) {

		c[j].x = (NULL == weights) ? 1. : weights[j];
		c[j].y = 0.;
	}

	cudaStream_t stream = cuda_get_stream();

	cudaStreamSynchronize(stream);

	double* pos = NULL;
	cufftDoubleComplex* cd = NULL;
	cufftDoubleComplex* f = NULL;
	cufftDoubleComplex* h = NULL;
	float* K = NULL;

	bool ok =    (cudaSuccess == cudaMalloc((void**)&pos, sizeof(double) * 3 * (size_t)M))
		  && (cudaSuccess == cudaMalloc((void**)&cd, sizeof(cufftDoubleComplex) * (size_t)M))
		  && (cudaSuccess == cudaMalloc((void**)&f, sizeof(cufftDoubleComplex) * (size_t)(modes[0] * modes[1] * modes[2])))
		  && (cudaSuccess == cudaMemcpy(pos, radians, sizeof(double) * 3 * (size_t)M, cudaMemcpyHostToDevice))
		  && (cudaSuccess == cudaMemcpy(cd, c, sizeof(cufftDoubleComplex) * (size_t)M, cudaMemcpyHostToDevice))
		  && (0 == bartorch_finufft_spread_double(modes, M, pos, pos + M, pos + 2 * M, cd, eps, upsampling, f))
		  && (cudaSuccess == cudaDeviceSynchronize());

	free(c);
	cudaFree(pos);
	cudaFree(cd);

	if (ok && (cudaSuccess == cudaMalloc((void**)&h, sizeof(cufftDoubleComplex) * (size_t)W))) {

		embed_modes<<<1024, 256, 0, stream>>>(h, f, a, Px, Py, Pz, 1. / (double)V);

		cudaStreamSynchronize(stream);
		cudaFree(f);
		f = NULL;

		ok =    transform_double(h, Pz, Py, Px, stream)
		     && (cudaSuccess == cudaMalloc((void**)&K, sizeof(float) * (size_t)W));

		if (ok)
			real_part_double<<<1024, 256, 0, stream>>>(K, h, W);

	} else {

		ok = false;
	}

	cudaStreamSynchronize(stream);
	cudaFree(f);
	cudaFree(h);

	return octet(dims, x, y, z, ok ? K : NULL);
}

/* One more holder of `o`, which an operator over the same samples shares. */
extern "C" struct bartorch_octet* bartorch_octet_retain(struct bartorch_octet* o)
{
	if (NULL != o)
		__atomic_add_fetch(&o->refs, 1, __ATOMIC_RELAXED);

	return o;
}

/* One holder fewer; the last lets the function go. */
extern "C" void bartorch_octet_free(struct bartorch_octet* o)
{
	if ((NULL == o) || (0 != __atomic_sub_fetch(&o->refs, 1, __ATOMIC_ACQ_REL)))
		return;

	cudaFree(o->K);
	xfree(o);
}

/* What a coil's passes need in transit: (Pz, ny, nx) and (Pz, Py, nx). */
extern "C" bart_dim_t bartorch_octet_scratch(const struct bartorch_octet* o)
{
	return (bart_dim_t)((size_t)o->z->n * o->nx * (o->ny + o->y->n));
}

/* One coil: `src` -- times the sensitivity `map`, or NULL -- convolved with
 * the function and added to `dst`, through `scratch`. */
extern "C" void bartorch_octet_normal(const struct bartorch_octet* o, _Complex float* dst, const _Complex float* src,
		const _Complex float* map, _Complex float* scratch)
{
	Run r;

	r.nx = o->nx;
	r.ny = o->ny;
	r.nz = o->nz;
	r.Py = o->y->n;
	r.Pz = o->z->n;
	r.A = (cplx*)scratch;
	r.B = r.A + (size_t)r.Pz * r.ny * r.nx;

	cudaStream_t stream = cuda_get_stream();

	o->z->z_in(r, (const cplx*)src, (const cplx*)map, stream);
	o->y->y_in(r, stream);
	o->x->x_pass(r, o->K, stream);
	o->y->y_out(r, stream);
	o->z->z_out(r, (cplx*)dst, (const cplx*)map, o->scale, stream);

	CUDA_KERNEL_ERROR;
}
