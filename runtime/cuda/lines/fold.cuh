/*
 * The normal operator of coil maps and a regular pattern, one pass over the
 * image: C^H S^H F^H W F S C, with S the sum of the places that fall on each
 * other (mri.fold) and F a short transform along the lines, or none.
 *
 * A place of the image is coupled only to those it falls on and, through F, to
 * its line.  So a block takes a few short lines side by side, and a thread one
 * place of them with all the places of the image that fall there: it loads
 * them once, keeps them and their answers in registers, and goes over the
 * coils.  A coil costs the read of its map; no array of coil images is made,
 * and the image is read and written once and not once a coil.
 *
 * Where the lines are shifted by a part of a place, the lines fold first
 * (`first`), each set of them is transformed (`sets` of them), and they fold
 * onto each other after that with a phase for each frequency (`second`).
 *
 * The transform is transform.h's, the blocks run on the host as one thread for
 * the tests, as those of lines.cuh do.
 */
#pragma once

#include "lines.cuh"

#ifndef __CUDACC__
#include <vector>
#endif

namespace mrlang_lines {

/* One mri.fold's tables: `to` of (places, short grid.., k), phases of the long
 * grid. */
struct Table {

	const int32_t* to;
	const cplx* phases;
	unsigned many;
	unsigned axes;	/* 1 or 2 */
};

struct Folded {

	const cplx* src;
	cplx* dst;
	size_t N[2];		/* the image's outer axes; N[0] is 1 for a flat one */
	size_t nx;		/* the innermost, which does not fold */
	unsigned along;		/* which outer axis the lines lie along */
	unsigned rows;		/* short places along the other one */
	unsigned P;		/* and along the lines */
	bool transformed;
	Table first, second;	/* second.many is 1 where both fold at once */
	const float* weights;	/* of the short grid, or none */
	size_t apart[3];	/* its strides, zero where it does not vary */
	size_t coils;
	float scale;
	bool adds;
	Last last;
};

struct Maps {

	const cplx* w;
	size_t apart;	/* from coil to coil */
	MRLANG_DEVICE cplx operator()(size_t c, size_t g) const { return w[c * apart + g]; }
};

struct PairMaps {

	const __nv_bfloat16* w;
	size_t apart;	/* in numbers, two to an entry */
	MRLANG_DEVICE cplx operator()(size_t c, size_t g) const { return pair_of(w + c * apart, g); }
};

/* What a thread keeps: the places of the image that fall on its own, and not
 * the maps there nor where they are.  Those are read twice: a block's maps of a
 * coil are in its cache still, and every register of a thread is one less line
 * side by side (108 places with eight to each, 153 registers: two lines, which
 * read the maps 16 bytes at a time). */
template <unsigned B, unsigned M>
struct Held {

	cplx in[B][M], out[B][M];
	cplx seen[B], turn[B];
	float weight;
};

/* Where place m of set b is, for the short line `row` and place j of it, and
 * the first fold's phase there. */
MRLANG_DEVICE unsigned fallen(const Folded& f, unsigned b, unsigned m, unsigned row, unsigned j, cplx* phase = nullptr)
{
	const unsigned L = f.along;
	size_t at[2];

	if (2 == f.first.axes) {

		const size_t q = L ? (size_t)row * f.P + j : (size_t)j * f.rows + row;
		const int32_t* to = f.first.to + 2 * (m * (size_t)f.rows * f.P + q);

		at[0] = (size_t)to[0];
		at[1] = (size_t)to[1];
		if (nullptr != phase)
			*phase = f.first.phases[at[0] * f.N[1] + at[1]];

	} else {

		at[L] = (size_t)f.first.to[(size_t)m * f.P + j];
		at[1 - L] = row;

		if (nullptr != phase)
			*phase = f.first.phases[at[L]];

		/* The place along the other axis is the same for the whole line
		 * (FoldOp: with two axes, a table that only changes one of them). */
		if (f.second.many > 1)
			at[1 - L] = (size_t)f.second.to[2 * (b * (size_t)f.rows * f.P + (L ? (size_t)row * f.P : (size_t)row)) + (1 - L)];
	}

	return (unsigned)(at[0] * f.N[1] + at[1]);
}

template <unsigned B, unsigned M, class Map>
MRLANG_DEVICE void folded_block(const Folded& f, Length l, const cplx* table, const Map& map, unsigned T, cplx* smem,
		size_t bx, unsigned row, unsigned tid, unsigned nthreads)
{
	const unsigned Q = T + 1, L = f.along;
	const size_t x0 = bx * T;
	cplx* tile = f.transformed ? staged(smem, table, f.P, tid, nthreads) : smem;

	/* A card's block has a thread for every place, the host's one thread
	 * has them all. */
#ifdef __CUDACC__
	const unsigned here = 1;
	Held<B, M> held[1];
#else
	const unsigned here = (f.P * T + nthreads - 1) / nthreads;
	std::vector<Held<B, M>> held(here);
#endif

#define MRLANG_FOLD_EACH for (unsigned i = 0, k = tid; i < here; i++, k += nthreads)

	MRLANG_FOLD_EACH {

		Held<B, M>& h = held[i];
		unsigned c, j;
		split(k, T, &c, &j);

		const size_t x = x0 + c;

		for (unsigned b = 0; b < B; b++) {

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++) {

				cplx phase;

				const size_t g = fallen(f, b, m, row, j, &phase) * f.nx + x;

				h.in[b][m] = (x < f.nx) ? cmul(f.src[g], phase) : czero();
				h.out[b][m] = czero();
			}
		}

		/* From here on the place stands for the frequency left there. */
		const unsigned e = f.transformed ? order(l, j) : j;

		if (nullptr != f.weights)
			h.weight = f.weights[(L ? row : e) * f.apart[0] + (L ? e : row) * f.apart[1] + ((x < f.nx) ? x : 0) * f.apart[2]];
		else
			h.weight = 1.f;

		if (B > 1)
			for (unsigned b = 0; b < B; b++) {

				const size_t other = (size_t)f.second.to[2 * (b * (size_t)f.rows * f.P + (L ? (size_t)row * f.P : (size_t)row)) + (1 - L)];

				h.turn[b] = f.second.phases[L ? other * f.P + e : (size_t)e * f.N[1] + other];
			}
	}

	for (size_t coil = 0; coil < f.coils; coil++) {

		for (unsigned b = 0; b < B; b++) {

			MRLANG_FOLD_EACH {

				Held<B, M>& h = held[i];
				unsigned c, j;
				split(k, T, &c, &j);

				cplx sum = czero();

				MRLANG_UNROLL
				for (unsigned m = 0; m < M; m++) {

					if (x0 + c < f.nx)
						sum = cadd(sum, cmul(h.in[b][m], map(coil, fallen(f, b, m, row, j) * f.nx + x0 + c)));
				}

				if (f.transformed)
					tile[(size_t)j * Q + c] = sum;
				else
					h.seen[b] = sum;
			}

			if (!f.transformed)
				continue;

			MRLANG_SYNC();
			forward(tile, Q, T, l, smem, f.P, tid, nthreads);

			MRLANG_FOLD_EACH {

				unsigned c, j;
				split(k, T, &c, &j);
				held[i].seen[b] = tile[(size_t)j * Q + c];
			}
		}

		MRLANG_FOLD_EACH {

			Held<B, M>& h = held[i];
			cplx sum = czero();

			for (unsigned b = 0; b < B; b++)
				sum = cadd(sum, (B > 1) ? cmul(h.seen[b], h.turn[b]) : h.seen[b]);

			sum = cscale(sum, h.weight);

			for (unsigned b = 0; b < B; b++)
				h.seen[b] = (B > 1) ? cmulc(sum, h.turn[b]) : sum;
		}

		for (unsigned b = 0; b < B; b++) {

			if (f.transformed) {

				MRLANG_FOLD_EACH {

					unsigned c, j;
					split(k, T, &c, &j);
					tile[(size_t)j * Q + c] = held[i].seen[b];
				}

				MRLANG_SYNC();
				inverse(tile, Q, T, l, smem, f.P, tid, nthreads);
			}

			MRLANG_FOLD_EACH {

				Held<B, M>& h = held[i];
				unsigned c, j;
				split(k, T, &c, &j);

				const cplx back = f.transformed ? tile[(size_t)j * Q + c] : h.seen[b];

				MRLANG_UNROLL
				for (unsigned m = 0; m < M; m++)
					if (x0 + c < f.nx)
						h.out[b][m] = cadd(h.out[b][m], cmulc(back, map(coil, fallen(f, b, m, row, j) * f.nx + x0 + c)));
			}
		}
	}

	double total = 0.;

	MRLANG_FOLD_EACH {

		Held<B, M>& h = held[i];
		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c >= f.nx)
			continue;

		for (unsigned b = 0; b < B; b++) {

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++) {

				cplx phase;
				const size_t g = fallen(f, b, m, row, j, &phase) * f.nx + x0 + c;
				cplx v = cscale(cmulc(h.out[b][m], phase), f.scale);

				if (f.adds)
					v = cadd(v, f.dst[g]);

				if (nullptr != f.last.p)
					total += f.last(g, v);

				f.dst[g] = v;
			}
		}
	}

#undef MRLANG_FOLD_EACH

	f.last.total(total, reinterpret_cast<double*>(smem), bx + (size_t)row * ((f.nx + T - 1) / T), tid, nthreads);
}

/* The same in three passes, where all places fall at once and are too many for
 * a wide tile of the one pass: the sums over the places, a few coils at a
 * time, are written down (the short arrays), transformed there and back a tile
 * at a time, and taken back to the image.  Every pass reads and writes along
 * the readout, whole lines of memory; an image is read once for a few coils. */
template <unsigned M, class Map>
MRLANG_DEVICE void gather_at(const Folded& f, const Map& map, cplx* sums, size_t from, size_t some, size_t at)
{
	const size_t q = at / f.nx, x = at % f.nx;
	const unsigned L = f.along, j = (unsigned)(L ? q % f.P : q / f.rows), row = (unsigned)(L ? q / f.P : q % f.rows);
	unsigned place[M];
	cplx in[M];

	MRLANG_UNROLL
	for (unsigned m = 0; m < M; m++) {

		cplx phase;

		place[m] = fallen(f, 0, m, row, j, &phase);
		in[m] = cmul(f.src[place[m] * f.nx + x], phase);
	}

	for (size_t c = 0; c < some; c++) {

		cplx sum = czero();

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			sum = cadd(sum, cmul(in[m], map(from + c, place[m] * f.nx + x)));

		sums[c * f.rows * f.P * f.nx + at] = sum;
	}
}

template <unsigned M, class Map>
MRLANG_DEVICE double scatter_at(const Folded& f, const Map& map, const cplx* sums, size_t from, size_t some, size_t at)
{
	const size_t q = at / f.nx, x = at % f.nx;
	const unsigned L = f.along, j = (unsigned)(L ? q % f.P : q / f.rows), row = (unsigned)(L ? q / f.P : q % f.rows);
	unsigned place[M];
	cplx out[M], phase[M];

	MRLANG_UNROLL
	for (unsigned m = 0; m < M; m++) {

		place[m] = fallen(f, 0, m, row, j, &phase[m]);
		out[m] = czero();
	}

	for (size_t c = 0; c < some; c++) {

		const cplx back = sums[c * f.rows * f.P * f.nx + at];

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			out[m] = cadd(out[m], cmulc(back, map(from + c, place[m] * f.nx + x)));
	}

	double total = 0.;

	MRLANG_UNROLL
	for (unsigned m = 0; m < M; m++) {

		const size_t g = place[m] * f.nx + x;
		cplx v = cscale(cmulc(out[m], phase[m]), f.scale);

		if (f.adds)
			v = cadd(v, f.dst[g]);

		if (nullptr != f.last.p)
			total += f.last(g, v);

		f.dst[g] = v;
	}

	return total;
}

/* Short lines there, by the weights, and back. */
MRLANG_DEVICE void short_block(const Folded& f, Length l, const cplx* table, cplx* sums, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const unsigned Q = T + 1, L = f.along;
	const size_t S = L ? f.nx : f.rows * f.nx, x0 = bx * T;
	const size_t coil = by / f.rows, row = by % f.rows;
	cplx* const line = sums + coil * f.rows * f.P * f.nx + row * (L ? f.P * f.nx : f.nx) + x0;
	cplx* tile = staged(smem, table, f.P, tid, nthreads);

	for (unsigned k = tid; k < f.P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);
		tile[(size_t)j * Q + c] = (x0 + c < f.nx) ? line[j * S + c] : czero();
	}

	MRLANG_SYNC();
	forward(tile, Q, T, l, smem, f.P, tid, nthreads);

	if (nullptr != f.weights) {

		for (unsigned k = tid; k < f.P * T; k += nthreads) {

			unsigned c, j;
			split(k, T, &c, &j);

			const unsigned e = order(l, j);
			const size_t x = (x0 + c < f.nx) ? x0 + c : 0;
			cplx* const v = tile + (size_t)j * Q + c;

			*v = cscale(*v, f.weights[(L ? row : e) * f.apart[0] + (L ? e : row) * f.apart[1] + x * f.apart[2]]);
		}

		MRLANG_SYNC();
	}

	inverse(tile, Q, T, l, smem, f.P, tid, nthreads);

	for (unsigned k = tid; k < f.P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c < f.nx)
			line[j * S + c] = tile[(size_t)j * Q + c];
	}
}

/* The coils taken at a time: short arrays of half an image together. */
inline size_t at_a_time(const Folded& f, unsigned M) { return (M >= 4) ? M / 2 : 1; }

#ifdef __CUDACC__

/* Bound: the most threads to a block, from which nvcc takes the registers it
 * may use. */
template <unsigned Bound, unsigned B, unsigned M, class Map>
__global__ void __launch_bounds__(Bound) folded_kernel(Folded f, Length l, const cplx* table, Map map, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	folded_block<B, M>(f, l, table, map, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned Bound, unsigned B, unsigned M, class Map>
int folded(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	cudaFuncAttributes can;

	if (cudaSuccess != cudaFuncGetAttributes(&can, folded_kernel<Bound, B, M, Map>)) {

		cudaGetLastError();
		return 4;
	}

	/* A thread for every place: half the threads a processor may hold leave it
	 * the registers.  Fewer than four lines side by side only where the line is
	 * too long for them. */
	const unsigned most = (unsigned)can.maxThreadsPerBlock;
	unsigned T = (0 != tune().strided) ? tune().strided : 16;

	while ((T > 1) && ((f.P * T > most) || ((T > 4) && (f.P * T > Bound))))
		T /= 2;

	if ((f.P * T > most) || (shared_of(f.P, T) > MRLANG_LINES_SHARED))
		return 1;

	dim3 grid((unsigned)((f.nx + T - 1) / T), f.rows);
	folded_kernel<Bound, B, M, Map><<<grid, f.P * T, shared_of(f.P, T), s>>>(f, l, table, map, T);
	return (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

template <unsigned M, class Map>
__global__ void gather_kernel(Folded f, Map map, cplx* sums, size_t from, size_t some)
{
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	if (at < f.rows * (size_t)f.P * f.nx)
		gather_at<M>(f, map, sums, from, some, at);
}

template <unsigned M, class Map>
__global__ void scatter_kernel(Folded f, Map map, const cplx* sums, size_t from, size_t some)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	double total = 0.;

	if (at < f.rows * (size_t)f.P * f.nx)
		total = scatter_at<M>(f, map, sums, from, some, at);

	f.last.total(total, reinterpret_cast<double*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

static __global__ void short_kernel(Folded f, Length l, const cplx* table, cplx* sums, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	short_block(f, l, table, sums, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned M, class Map>
int in_three(Folded f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	const size_t each = f.rows * (size_t)f.P * f.nx, most = at_a_time(f, M);
	const size_t held = (most < f.coils) ? most : f.coils;
	cplx* const sums = (cplx*)scratch(0, held * each * sizeof(cplx));
	const unsigned T = tile_for(f.P, tune().strided), threads = 128;

	if ((nullptr == sums) || (0 == T))
		return 1;

	const Last last = f.last;
	const unsigned blocks = (unsigned)((each + threads - 1) / threads);

	for (size_t from = 0; from < f.coils; from += held) {

		const size_t some = (f.coils - from < held) ? f.coils - from : held;
		dim3 grid((unsigned)((f.nx + T - 1) / T), (unsigned)(some * f.rows));

		f.last = (from + some == f.coils) ? last : Last{ nullptr, nullptr, 0.f, 1 };

		gather_kernel<M><<<blocks, threads, 0, s>>>(f, map, sums, from, some);
		short_kernel<<<grid, threads_for(f.P), shared_of(f.P, T), s>>>(f, l, table, sums, T);
		scatter_kernel<M><<<blocks, threads, threads * sizeof(double), s>>>(f, map, sums, from, some);

		if (cudaSuccess != cudaGetLastError())
			return 4;

		f.adds = true;
	}

	return 0;
}

#else

/* A block as one thread that has every place.  The tests also give each place its
 * own thread, as a card does (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <unsigned Bound, unsigned B, unsigned M, class Map>
int folded(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t)
{
	const unsigned T = 4;
	std::vector<cplx> smem(f.P * (T + 2));

	for (unsigned row = 0; row < f.rows; row++)
		for (size_t bx = 0; bx < (f.nx + T - 1) / T; bx++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				folded_block<B, M>(f, l, table, map, T, smem.data(), bx, row, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(f.P * T, run);
		}

	return 0;
}

template <unsigned M, class Map>
int in_three(Folded f, Length l, const cplx* table, Map map, cudaStream_t)
{
	const size_t each = f.rows * (size_t)f.P * f.nx, held = at_a_time(f, M);
	const unsigned T = 4;
	std::vector<cplx> sums(held * each), smem(f.P * (T + 2));
	const Last last = f.last;

	for (size_t from = 0; from < f.coils; from += held) {

		const size_t some = (f.coils - from < held) ? f.coils - from : held;

		f.last = (from + some == f.coils) ? last : Last{ nullptr, nullptr, 0.f, 1 };

		for (size_t at = 0; at < each; at++)
			gather_at<M>(f, map, sums.data(), from, some, at);

		for (size_t by = 0; by < some * f.rows; by++)
			for (size_t bx = 0; bx < (f.nx + T - 1) / T; bx++) {

				const auto run = [&](unsigned tid, unsigned nthreads) {

					short_block(f, l, table, sums.data(), T, smem.data(), bx, by, tid, nthreads);
				};

				MRLANG_FOLD_BLOCK(f.P * T, run);
			}

		for (size_t at = 0; at < each; at++) {

			const double part = scatter_at<M>(f, map, sums.data(), from, some, at);

			if (nullptr != f.last.p)
				f.last.parts[at % f.last.count] += part;
		}

		f.adds = true;
	}

	return 0;
}

#endif

/* The kernels, one for each number of sets and places: compiled once
 * (fold.cu), whatever the number of forms that call them.  0: done; 1: not one
 * of these, nothing written; 4: the card refused the launch. */
int fold_normal(const Folded& f, const Maps& maps);
int fold_normal(const Folded& f, const PairMaps& maps);

} // namespace mrlang_lines
