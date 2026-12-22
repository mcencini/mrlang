/*
 * Line transforms that other steps are fused into: what the compiler's
 * generated CUDA kernels are instantiated from (mri-emit-lines,
 * docs/design/fused-line-transforms.md).
 *
 * A pass transforms every line of a volume along one axis at a compiled
 * length P.  What it reads and what it writes are functors the compiler
 * writes from the neighbouring factors of the product, so a multiplication
 * by a coil map, a zero-fill, a crop or an accumulation is part of the pass
 * and not a pass of its own.
 *
 * The staging is bartorch's (src/csrc/ops/octet.cu, `strided` and `along_x`,
 * copied here and generalised over the functors): passes along an outer axis
 * stage a tile of lines side by side along the innermost axis through shared
 * memory, so every access to the card's memory runs along that axis; the pass
 * along the innermost axis transforms, applies the middle and transforms back
 * in one kernel.  The transform of a line is `FFT1`, the one building block:
 * cuFFTDx today.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <cuda_runtime_api.h>
#include <cuda_bf16.h>

#include <cufftdx.hpp>

#ifndef MRLANG_LINES_SM
#define MRLANG_LINES_SM 890
#endif

namespace mrlang_lines {

template <unsigned N, cufftdx::fft_direction D, unsigned F>
using FFT1 = decltype(cufftdx::Size<N>() + cufftdx::Precision<float>() + cufftdx::Type<cufftdx::fft_type::c2c>()
		+ cufftdx::Direction<D>() + cufftdx::FFTsPerBlock<F>() + cufftdx::SM<MRLANG_LINES_SM>() + cufftdx::Block());

using cplx = typename FFT1<64, cufftdx::fft_direction::forward, 1>::value_type;

__device__ inline cplx cmul(cplx a, cplx b) { cplx c; c.x = a.x * b.x - a.y * b.y; c.y = a.x * b.y + a.y * b.x; return c; }
__device__ inline cplx cmulc(cplx a, cplx b) { cplx c; c.x = a.x * b.x + a.y * b.y; c.y = a.y * b.x - a.x * b.y; return c; }	/* a conj(b) */
__device__ inline cplx cscale(cplx a, float s) { a.x *= s; a.y *= s; return a; }
__device__ inline cplx cadd(cplx a, cplx b) { a.x += b.x; a.y += b.y; return a; }
__device__ inline cplx czero(void) { cplx z; z.x = 0.f; z.y = 0.f; return z; }
__device__ inline float widen(float w) { return w; }
__device__ inline float widen(__nv_bfloat16 w) { return __bfloat162float(w); }

constexpr size_t cmax(size_t a, size_t b) { return (a > b) ? a : b; }

/* Lines of P side by side: as many of 16, 8 or 4 as fit in the 48 kB every
 * card gives a block (octet.cu). */
template <unsigned P>
struct Lines {

	static constexpr size_t budget = 48 * 1024;
	static constexpr unsigned tile = (sizeof(cplx) * P * 17 <= budget) ? 16 : ((sizeof(cplx) * P * 9 <= budget) ? 8 : 4);
	static constexpr unsigned pitch = tile + 1;

	using F = FFT1<P, cufftdx::fft_direction::forward, tile>;
	using I = FFT1<P, cufftdx::fft_direction::inverse, tile>;

	static constexpr size_t smem = cmax(sizeof(cplx) * P * pitch, cmax(F::shared_memory_size, I::shared_memory_size));
};

/* Rows along the innermost axis transformed whole, two to a block (octet.cu). */
template <unsigned P>
struct Rows {

	static constexpr unsigned lines = 2;

	using F = FFT1<P, cufftdx::fft_direction::forward, lines>;
	using I = FFT1<P, cufftdx::fft_direction::inverse, lines>;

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

/* A tile of lines along an outer axis: read `n_in` -- `op.load(g)` --
 * transform at length P, write the first `n_out` -- `op.store(g, v)`. */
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

/* The pass along the innermost axis: per row of `nx` -- `rows` of them, `nx`
 * apart -- the transform at length P, `op.mid(row * P + e, v)` at every
 * frequency, the transform back, and the first `nx` written where they were
 * read. */
template <unsigned P, class Op>
__global__ void __launch_bounds__(Rows<P>::F::max_threads_per_block) inner(cplx* B, size_t rows, size_t nx, Op op)
{
	using R = Rows<P>;
	using F = typename R::F;
	using I = typename R::I;

	extern __shared__ __align__(16) unsigned char smem[];

	const size_t row = (size_t)blockIdx.x * R::lines + threadIdx.y;
	const bool live = row < rows;

	cplx* line = B + row * nx;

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

		if (live && (e < P))
			r[i] = op.mid(row * P + e, r[i]);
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

/* The most coefficients a matrix in the innermost pass couples. */
#define MRLANG_LINES_MOST 16

/* One transform to a block: the rows of the coefficients a matrix couples
 * are transformed one after the other and meet in shared memory. */
template <unsigned P>
struct Mixed {

	using F = FFT1<P, cufftdx::fft_direction::forward, 1>;
	using I = FFT1<P, cufftdx::fft_direction::inverse, 1>;

	/* The transforms' own shared memory, then the coefficients' rows. */
	static constexpr size_t work = (cmax(F::shared_memory_size, I::shared_memory_size) + 15) / 16 * 16;

	static constexpr size_t smem(unsigned count) { return work + sizeof(cplx) * P * count; }
};

/* The innermost pass with a matrix across `count` coefficients, `apart`
 * from one another: per row, every coefficient's line transformed at length
 * P, `op.mix(row * P + e, v)` on the `count` values at each frequency, and
 * every line transformed back and its first `nx` written where they were
 * read.  The exchange through shared memory between the transform and the
 * matrix is bartorch's (src/csrc/ops/paired_rank.cu, `fused`); there the
 * number of coefficients is compiled in and their transforms run side by
 * side, here it is read at run time and they take turns, so one kernel
 * serves any number. */
template <unsigned P, class Op>
__global__ void __launch_bounds__(Mixed<P>::F::max_threads_per_block) mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Op op)
{
	using M = Mixed<P>;
	using F = typename M::F;
	using I = typename M::I;

	extern __shared__ __align__(16) unsigned char smem[];
	cplx* exch = reinterpret_cast<cplx*>(smem + M::work);

	const size_t row = blockIdx.x;
	const unsigned tid = threadIdx.x + threadIdx.y * F::block_dim.x;
	const unsigned nthreads = F::block_dim.x * F::block_dim.y;

	cplx r[F::storage_size];

	for (unsigned b = 0; b < count; b++) {

		const cplx* line = B + b * apart + row * nx;

#pragma unroll
		for (unsigned i = 0; i < F::storage_size; i++) {

			unsigned e = threadIdx.x + i * F::stride;
			r[i] = ((i < F::elements_per_thread) && (e < nx)) ? line[e] : czero();
		}

		__syncthreads();
		F().execute(r, smem);
		__syncthreads();

#pragma unroll
		for (unsigned i = 0; i < F::elements_per_thread; i++) {

			unsigned e = threadIdx.x + i * F::stride;

			if (e < P)
				exch[b * P + e] = r[i];
		}
	}

	__syncthreads();

	for (unsigned e = tid; e < P; e += nthreads) {

		cplx v[MRLANG_LINES_MOST];

		for (unsigned b = 0; b < count; b++)
			v[b] = exch[b * P + e];

		op.mix(row * P + e, v);

		for (unsigned b = 0; b < count; b++)
			exch[b * P + e] = v[b];
	}

	__syncthreads();

	for (unsigned b = 0; b < count; b++) {

		cplx* line = B + b * apart + row * nx;

#pragma unroll
		for (unsigned i = 0; i < I::storage_size; i++) {

			unsigned e = threadIdx.x + i * I::stride;
			r[i] = ((i < I::elements_per_thread) && (e < P)) ? exch[b * P + e] : czero();
		}

		__syncthreads();
		I().execute(r, smem);
		__syncthreads();

#pragma unroll
		for (unsigned i = 0; i < I::elements_per_thread; i++) {

			unsigned e = threadIdx.x + i * I::stride;

			if (e < nx)
				line[e] = r[i];
		}
	}
}

/* A straight copy between two passes. */
struct Plain {

	const cplx* src;
	cplx* dst;

	__device__ cplx load(size_t g) const { return src[g]; }
	__device__ void store(size_t g, cplx v) const { dst[g] = v; }
};

template <class K>
bool allow(K kernel, size_t smem)
{
	return cudaSuccess == cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
}

template <unsigned P>
dim3 tiles(size_t nx, size_t rows)
{
	return dim3((unsigned)((nx + Lines<P>::tile - 1) / Lines<P>::tile), (unsigned)rows);
}

/* Launches, per compiled length. */
template <unsigned P, class Op>
bool pass_in(const Geom& m, Op op, cudaStream_t stream, size_t rows)
{
	using L = Lines<P>;

	if (!allow(strided<P, typename L::F, Op>, L::smem))
		return false;

	strided<P, typename L::F, Op><<<tiles<P>(m.nx, rows), L::F::block_dim, L::smem, stream>>>(m, op);
	return true;
}

template <unsigned P, class Op>
bool pass_out(const Geom& m, Op op, cudaStream_t stream, size_t rows)
{
	using L = Lines<P>;

	if (!allow(strided<P, typename L::I, Op>, L::smem))
		return false;

	strided<P, typename L::I, Op><<<tiles<P>(m.nx, rows), L::I::block_dim, L::smem, stream>>>(m, op);
	return true;
}

template <unsigned P, class Op>
bool pass_inner(cplx* B, size_t rows, size_t nx, Op op, cudaStream_t stream)
{
	using R = Rows<P>;

	if (!allow(inner<P, Op>, R::smem))
		return false;

	inner<P, Op><<<(unsigned)((rows + R::lines - 1) / R::lines), R::F::block_dim, R::smem, stream>>>(B, rows, nx, op);
	return true;
}

template <unsigned P, class Op>
bool pass_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Op op, cudaStream_t stream)
{
	using M = Mixed<P>;

	if (!allow(mixed<P, Op>, M::smem(count)))
		return false;

	mixed<P, Op><<<(unsigned)rows, M::F::block_dim, M::smem(count), stream>>>(B, rows, nx, count, apart, op);
	return true;
}

/* The passes that only copy are the same in every kernel: compiled once,
 * in support.cu, for every length. */
bool plain_in(unsigned P, const Geom& m, Plain op, cudaStream_t stream, size_t rows);
bool plain_out(unsigned P, const Geom& m, Plain op, cudaStream_t stream, size_t rows);

/* The scratch volumes of the kernels of this library, kept between calls
 * and grown as needed; mrlang_lines_release frees them. */
void* scratch(int slot, size_t bytes);

/* The stream the kernels run on: PyTorch's current one, set by the caller. */
cudaStream_t stream(void);

} // namespace mrlang_lines
