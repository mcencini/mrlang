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

/* What a thread keeps: the places of the image that fall on its own. */
template <unsigned B, unsigned M>
struct Held {

	unsigned row[B][M];	/* of the image's outer axes taken as one */
	cplx in[B][M], out[B][M], map[B][M];
	cplx seen[B], turn[B];
	float weight;
};

/* Where place m of set b is, for the short line `row` and place j of it, and
 * the first fold's phase there. */
MRLANG_DEVICE unsigned fallen(const Folded& f, unsigned b, unsigned m, unsigned row, unsigned j, cplx* phase)
{
	const unsigned L = f.along;
	size_t at[2];

	if (2 == f.first.axes) {

		const size_t q = L ? (size_t)row * f.P + j : (size_t)j * f.rows + row;
		const int32_t* to = f.first.to + 2 * (m * (size_t)f.rows * f.P + q);

		at[0] = (size_t)to[0];
		at[1] = (size_t)to[1];
		*phase = f.first.phases[at[0] * f.N[1] + at[1]];

	} else {

		at[L] = (size_t)f.first.to[(size_t)m * f.P + j];
		at[1 - L] = row;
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

				h.row[b][m] = fallen(f, b, m, row, j, &phase);
				h.in[b][m] = (x < f.nx) ? cmul(f.src[h.row[b][m] * f.nx + x], phase) : czero();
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

					h.map[b][m] = (x0 + c < f.nx) ? map(coil, h.row[b][m] * f.nx + x0 + c) : czero();
					sum = cadd(sum, cmul(h.in[b][m], h.map[b][m]));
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
					h.out[b][m] = cadd(h.out[b][m], cmulc(back, h.map[b][m]));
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

#ifdef __CUDACC__

template <unsigned B, unsigned M, class Map>
__global__ void folded_kernel(Folded f, Length l, const cplx* table, Map map, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	folded_block<B, M>(f, l, table, map, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned B, unsigned M, class Map>
int folded(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	cudaFuncAttributes can;

	if (cudaSuccess != cudaFuncGetAttributes(&can, folded_kernel<B, M, Map>)) {

		cudaGetLastError();
		return 4;
	}

	/* A thread for every place: half the threads a processor may hold leave it
	 * the registers.  Fewer than four lines side by side only where the line is
	 * too long for them. */
	const unsigned most = (unsigned)can.maxThreadsPerBlock;
	unsigned T = (0 != tune().strided) ? tune().strided : 16;

	while ((T > 1) && ((f.P * T > most) || ((T > 4) && (f.P * T > 512))))
		T /= 2;

	if ((f.P * T > most) || (shared_of(f.P, T) > MRLANG_LINES_SHARED))
		return 1;

	dim3 grid((unsigned)((f.nx + T - 1) / T), f.rows);
	folded_kernel<B, M, Map><<<grid, f.P * T, shared_of(f.P, T), s>>>(f, l, table, map, T);
	return (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

#else

/* A block as one thread that has every place.  The tests also give each place its
 * own thread, as a card does (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <unsigned B, unsigned M, class Map>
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

#endif

/* The kernels, one for each number of sets and places: compiled once
 * (fold.cu), whatever the number of forms that call them.  0: done; 1: not one
 * of these, nothing written; 4: the card refused the launch. */
int fold_normal(const Folded& f, const Maps& maps);
int fold_normal(const Folded& f, const PairMaps& maps);

} // namespace mrlang_lines
