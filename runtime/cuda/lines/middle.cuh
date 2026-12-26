/* The last outer axis of a volume there, a matrix across coefficients, and the axis back,
 * as one pass: for patterns that are alike along the readout (columns.cuh, out of which this
 * was taken, and the chains of transforms that `emitChain` writes, such as wave encoding,
 * compiler/lib/Dialect/MRI/EmitLines.cpp). */
#ifndef MRLANG_MIDDLE_CUH
#define MRLANG_MIDDLE_CUH

#include "across.cuh"

#if defined(__CUDACC__) || !defined(MRLANG_LINES_LIBRARY)

namespace mrlang_lines MRLANG_LOCAL {

/* The lines of all coefficients at T places of the readout, side by side in one tile.  The passes around it go a coefficient at a time: four
 * places of four coefficients there took 13.5 and 35.2 ms for 11.0 and 15.3 on an A40
 * (192^3, 8 coils), though the maps were read once for all. */
template <class W>
struct Across {

	const W* matrix;	/* the upper triangle: real entries or complex ones */
	cplx* work;		/* a coil's volume of each coefficient, one behind the other */
	Length first, l;	/* the axis transformed before; of length 0: its frequencies lie in order */
	const cplx* table;
	unsigned T, rank;
	size_t rows, nx;	/* lines of `first`, places along the readout */
	size_t apart[2];	/* the matrix, from a frequency of either axis to the next, */
	size_t entry;		/* and from an entry to the next */
	float scale;
	size_t coils = 1;	/* whose volumes lie one behind the other, */
	MRLANG_DEVICE size_t held() const { return (size_t)rank * rows * l.P * nx; }	/* so far apart */
};

template <unsigned R, class W>
MRLANG_DEVICE void across_block(const Across<W>& a, cplx* smem, size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Length l = a.l;
	const unsigned P = l.P, T = a.T;
	const Row Q(across_pitch(R, T));
	const Roots turns{ smem };
	const size_t nx = a.nx, x0 = bx * T, apart = a.rows * P * nx;
	cplx* const tile = staged(smem, a.table, l, tid, nthreads);
	cplx* const lines = a.work + by * P * nx + x0;

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, j;
		split(k, T, &x, &j);

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			tile[(size_t)j * Q + c * T + x] = (x0 + x < nx) ? lines[c * apart + j * nx + x] : czero();
	}

	MRLANG_SYNC();
	forward(tile, Q, R * T, l, turns, P, tid, nthreads);

	const W* const row = a.matrix + (a.first.P ? order(a.first, (unsigned)by) : by) * a.apart[0];

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, e;
		split(k, T, &x, &e);

		cplx v[R];
		cplx* const at = tile + (size_t)e * Q + x;

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			v[c] = at[c * T];

		across<R>(v, row + order(l, e) * a.apart[1], a.entry, a.scale);

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			at[c * T] = v[c];
	}

	MRLANG_SYNC();
	inverse(tile, Q, R * T, l, turns, P, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, j;
		split(k, T, &x, &j);

		if (x0 + x >= nx)
			continue;

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			lines[c * apart + j * nx + x] = tile[(size_t)j * Q + c * T + x];
	}
}

#ifdef __CUDACC__

template <unsigned R, class W>
__global__ void across_kernel(Across<W> a)
{
	extern __shared__ __align__(16) unsigned char smem[];
	a.work += blockIdx.z * a.held();
	across_block<R>(a, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* For one number of coefficients: a function of its own for the parts of a unit. */
template <unsigned R, class W>
bool launch_across(const Across<W>& a)
{
	static const Room room = room_of(across_kernel<R, W>);
	/* A40, 8 coils, ms of these launches with 64, 128 and 256: 192^3 9.9, 7.8, 6.6;
	 * 256^3, 4 coils, 12.1, 9.1, 7.8. */
	const unsigned threads = std::min((0 != tune().threads) ? tune().threads : 256u, room.most);
	const dim3 grid((unsigned)((a.nx + a.T - 1) / a.T), (unsigned)a.rows, (unsigned)a.coils);

	across_kernel<R, W><<<grid, threads, shared_of(a.l.P, across_pitch(R, a.T)), stream()>>>(a);
	return cudaSuccess == cudaGetLastError();
}

template <class W>
bool across_pass(const Across<W>& a)
{
	return by_rank(a.rank, [&](auto count) { return launch_across<decltype(count)::value, W>(a); });
}

#else

/* A block as one thread that has every place, or as many as a card has
 * (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <class W>
bool across_pass(const Across<W>& a)
{
	std::vector<cplx> smem(shared_of(a.l.P, across_pitch(a.rank, a.T)) / sizeof(cplx));

	return by_rank(a.rank, [&](auto count) {

		constexpr unsigned R = decltype(count)::value;
		Across<W> own = a;

		for (size_t i = 0; i < a.rows * a.coils; i++)
			for (size_t bx = 0; bx < (a.nx + a.T - 1) / a.T; bx++) {

				const size_t by = i % a.rows;

				own.work = a.work + i / a.rows * a.held();

				const auto run = [&](unsigned tid, unsigned nthreads) {

					across_block<R>(own, smem.data(), bx, by, tid, nthreads);
				};

				MRLANG_FOLD_BLOCK(a.l.P * a.T, run);
			}

		return true;
	});
}

#endif

} // namespace mrlang_lines

#endif

/* The parts of a unit with a matrix of entries `W` (MRLANG_FIRST, lines.cuh): from the
 * fourth on a number of coefficients each. */
#define MRLANG_ACROSS(R, W) template bool mrlang_lines::launch_across<R, W>(const mrlang_lines::Across<W>&);

#ifndef MRLANG_PART
#define MRLANG_ACROSS_OF(W)
#elif 0 == MRLANG_PART
#define MRLANG_ACROSS_OF(W) extern MRLANG_ACROSS(1, W) extern MRLANG_ACROSS(2, W) extern MRLANG_ACROSS(3, W) extern MRLANG_ACROSS(4, W) extern MRLANG_ACROSS(5, W) extern MRLANG_ACROSS(6, W) extern MRLANG_ACROSS(7, W) extern MRLANG_ACROSS(8, W)
#elif 4 <= MRLANG_PART
#define MRLANG_ACROSS_OF(W) MRLANG_ACROSS(MRLANG_PART - 3, W)
#else
#define MRLANG_ACROSS_OF(W)
#endif

#endif
