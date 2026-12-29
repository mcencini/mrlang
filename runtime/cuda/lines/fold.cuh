/*
 * The normal operator of coil maps and a regular pattern: C^H S^H F^H W F S C,
 * with S the sum of the places that fall on each other (mri.fold) and F a short
 * transform along the lines, or none.  Three forms, each the fastest of those
 * tried on an A40 (docs/design/regular-undersampling.md):
 *
 * - All places fall at once and nothing is transformed: one pass, a thread for
 *   every short place, along the readout.
 * - All fall at once and a transform is left (`in_three`): the sums over the
 *   places are written down, transformed there and back a tile at a time, and
 *   taken back to the image.  Every pass reads whole lines of memory.  At most
 *   half an image is written down: some of the short lines for all coils (`shared`),
 *   and as no other lines meet their places of the image, the answer can lie
 *   where the image did.
 * - The same for any number of places (`in_three_any`): a thread has not the
 *   registers for them all, so it has those for some coils, and goes over the
 *   places.  Interleaved shots of an undersampled scan are such: 24 places for
 *   three shots of acceleration 8.
 * - The lines are shifted by a part of a place (`folded`): the lines fold first
 *   (`first`), each set of them is transformed (`second.many` of them), and they
 *   fold onto each other after that with a phase for each frequency
 *   (`second`).  One pass: a block takes a few short lines side by side, a thread
 *   one place of them with all the places of the image that fall there, held in
 *   registers with their maps while it goes over the coils.
 *
 * Samples on the ramps of a readout gradient, and any others that lie off the grid
 * along the readout alone, add a convolution along it (`Along`): their normal operator is
 * one for every line of the samples, so it can act on the sums over the places as well,
 * which are fewer than the lines of the image, and there the transform along the readout
 * goes with its inverse.  It is a pass of its own behind the first of the three, and in
 * the last form one between two halves of the block (`folded_and_along`).
 *
 * The transform is transform.h's, the blocks run on the host as one thread for
 * the tests, as those of lines.cuh do.
 */
#pragma once

#include "lines.cuh"

#ifndef __CUDACC__
#include <atomic>
#include <new>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#endif

namespace mrlang_lines MRLANG_LOCAL {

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
	const float* along_x;	/* a convolution along the readout: its function at the */
	unsigned filled;	/* frequencies of lines zero-filled to this length, or none */
	unsigned from, some;	/* of the short lines, those that `short_place` counts: `some` */
				/* rows from this one on */
};

struct Maps {

	const cplx* w;
	size_t apart;	/* from coil to coil */
	enum { bytes = 8 };	/* of an entry */
	MRLANG_DEVICE cplx operator()(size_t c, size_t g) const { return w[c * apart + g]; }
};

struct PairMaps {

	const __nv_bfloat16* w;
	size_t apart;	/* in numbers, two to an entry */
	enum { bytes = 4 };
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
	const bool L = 0 != f.along;
	size_t outer, inner;	/* no array: asked for by L it would lie in the card's memory */

	if (2 == f.first.axes) {

		const size_t q = L ? (size_t)row * f.P + j : (size_t)j * f.rows + row;
		const int32_t* to = f.first.to + 2 * (m * (size_t)f.rows * f.P + q);

		outer = (size_t)to[0];
		inner = (size_t)to[1];
		*phase = f.first.phases[outer * f.N[1] + inner];

	} else {

		const size_t on = (size_t)f.first.to[(size_t)m * f.P + j];
		size_t beside = row;

		*phase = f.first.phases[on];

		/* The place along the other axis is the same for the whole line
		 * (FoldOp: with two axes, a table that only changes one of them). */
		if (f.second.many > 1)
			beside = (size_t)f.second.to[2 * (b * (size_t)f.rows * f.P + (L ? (size_t)row * f.P : (size_t)row)) + (L ? 0 : 1)];

		outer = L ? beside : on;
		inner = L ? on : beside;
	}

	return (unsigned)(outer * f.N[1] + inner);
}

/* All of it, or one half: from the image to the lines that were acquired, of some
 * coils, which lie along the readout, or from there back to the image. */
enum Half { BOTH, THERE, BACK };

struct Acquired {

	cplx* lines;
	size_t from, some;	/* coils */
};

template <unsigned B, unsigned M, Half H, class Map, class Kind>
MRLANG_DEVICE void folded_block(const Folded& f, Kind l, const cplx* table, const Map& map, unsigned T, cplx* smem,
		const Acquired& acquired, size_t bx, unsigned row, unsigned tid, unsigned nthreads)
{
	const unsigned L = f.along;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const size_t x0 = bx * T;
	cplx* tile = staged(smem, table, l, tid, nthreads);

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

		MRLANG_UNROLL
		for (unsigned b = 0; b < B; b++) {

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++) {

				cplx phase;

				h.row[b][m] = fallen(f, b, m, row, j, &phase);

				if (BACK != H)
					h.in[b][m] = (x < f.nx) ? cmul(f.src[h.row[b][m] * f.nx + x], phase) : czero();

				if (THERE != H)
					h.out[b][m] = czero();
			}
		}

		/* From here on the place stands for the frequency left there. */
		const unsigned e = order(l, j);

		if (nullptr != f.weights)
			h.weight = f.weights[(L ? row : e) * f.apart[0] + (L ? e : row) * f.apart[1] + ((x < f.nx) ? x : 0) * f.apart[2]];
		else
			h.weight = 1.f;

		MRLANG_UNROLL
		for (unsigned b = 0; b < B; b++) {

			const size_t other = (size_t)f.second.to[2 * (b * (size_t)f.rows * f.P + (L ? (size_t)row * f.P : (size_t)row)) + (1 - L)];

			h.turn[b] = f.second.phases[L ? other * f.P + e : (size_t)e * f.N[1] + other];
		}
	}

	for (size_t coil = acquired.from; coil < acquired.from + acquired.some; coil++) {

		if constexpr (BACK != H) {

			MRLANG_UNROLL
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

					tile[(size_t)j * Q + c] = sum;
				}

				MRLANG_SYNC();
				forward(tile, Q, T, l, turns, f.P, tid, nthreads);

				MRLANG_FOLD_EACH {

					unsigned c, j;
					split(k, T, &c, &j);
					held[i].seen[b] = tile[(size_t)j * Q + c];
				}
			}
		}

		MRLANG_FOLD_EACH {

			Held<B, M>& h = held[i];
			unsigned c, j;
			split(k, T, &c, &j);

			cplx sum = czero();

			if constexpr (BACK != H) {

				MRLANG_UNROLL
				for (unsigned b = 0; b < B; b++)
					sum = cadd(sum, cmul(h.seen[b], h.turn[b]));

				sum = cscale(sum, h.weight);
			}

			if ((BOTH != H) && (x0 + c < f.nx)) {

				const size_t line = ((coil - acquired.from) * f.rows + row) * f.P + order(l, j);
				cplx* const at = acquired.lines + line * f.nx + x0 + c;

				if (THERE == H)
					*at = sum;
				else
					sum = *at;
			}

			if constexpr (THERE != H) {

				MRLANG_UNROLL
				for (unsigned b = 0; b < B; b++)
					h.seen[b] = cmulc(sum, h.turn[b]);
			}
		}

		if constexpr (THERE != H) {

			MRLANG_UNROLL
			for (unsigned b = 0; b < B; b++) {

				MRLANG_FOLD_EACH {

					unsigned c, j;
					split(k, T, &c, &j);
					tile[(size_t)j * Q + c] = held[i].seen[b];
				}

				MRLANG_SYNC();
				inverse(tile, Q, T, l, turns, f.P, tid, nthreads);

				MRLANG_FOLD_EACH {

					Held<B, M>& h = held[i];
					unsigned c, j;
					split(k, T, &c, &j);

					const cplx back = tile[(size_t)j * Q + c];

					MRLANG_UNROLL
					for (unsigned m = 0; m < M; m++) {

						if (BACK == H)
							h.map[b][m] = (x0 + c < f.nx) ? map(coil, h.row[b][m] * f.nx + x0 + c) : czero();

						h.out[b][m] = cadd(h.out[b][m], cmulc(back, h.map[b][m]));
					}
				}
			}
		}
	}

	if constexpr (THERE != H) {

		double total = 0.;

		MRLANG_FOLD_EACH {

			Held<B, M>& h = held[i];
			unsigned c, j;
			split(k, T, &c, &j);

			if (x0 + c >= f.nx)
				continue;

			MRLANG_UNROLL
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

		f.last.total(total, reinterpret_cast<double*>(smem), bx + (size_t)row * ((f.nx + T - 1) / T), tid, nthreads);
	}

#undef MRLANG_FOLD_EACH
}

/* Where a short place is, and the places of the image that fall on it. */
struct At {

	size_t x;
	unsigned row, j;
};

MRLANG_DEVICE At short_place(const Folded& f, size_t at)
{
	const size_t q = at / f.nx;
	const bool L = 0 != f.along;

	return At{ at % f.nx, f.from + (unsigned)(L ? q / f.P : q % f.some), (unsigned)(L ? q % f.P : q / f.some) };
}

/* What a thread takes from the image for all its coils. */
template <unsigned M>
struct Places {

	size_t g[M];
	cplx phase[M];

	MRLANG_DEVICE void find(const Folded& f, At a)
	{
		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			g[m] = fallen(f, 0, m, a.row, a.j, &phase[m]) * f.nx + a.x;
	}

	MRLANG_DEVICE void load(const Folded& f, cplx* in) const
	{
		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			in[m] = cmul(f.src[g[m]], phase[m]);
	}

	MRLANG_DEVICE double store(const Folded& f, const cplx* out) const
	{
		double total = 0.;

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++) {

			cplx v = cscale(cmulc(out[m], phase[m]), f.scale);

			if (f.adds)
				v = cadd(v, f.dst[g[m]]);

			if (nullptr != f.last.p)
				total += f.last(g[m], v);

			f.dst[g[m]] = v;
		}

		return total;
	}
};

/* Where nothing is transformed. */
MRLANG_DEVICE float weight_at(const Folded& f, At a)
{
	return (nullptr == f.weights) ? 1.f :
		f.weights[(f.along ? a.row : a.j) * f.apart[0] + (f.along ? a.j : a.row) * f.apart[1] + a.x * f.apart[2]];
}

/* Nothing transformed: all of it for one short place. */
template <unsigned M, class Map>
MRLANG_DEVICE double direct_at(const Folded& f, const Map& map, size_t at)
{
	const At a = short_place(f, at);
	const float weight = weight_at(f, a);
	Places<M> places;
	cplx in[M], out[M];

	places.find(f, a);
	places.load(f, in);

	MRLANG_UNROLL
	for (unsigned m = 0; m < M; m++)
		out[m] = czero();

	for (size_t c = 0; c < f.coils; c++) {

		cplx here[M], sum = czero();

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++) {

			here[m] = map(c, places.g[m]);
			sum = cadd(sum, cmul(in[m], here[m]));
		}

		sum = cscale(sum, weight);

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			out[m] = cadd(out[m], cmulc(sum, here[m]));
	}

	return places.store(f, out);
}

/* The first of three passes: the sums over the places, of `some` coils. */
template <unsigned M, class Map>
MRLANG_DEVICE void gather_at(const Folded& f, const Map& map, cplx* sums, size_t from, size_t some, size_t at)
{
	Places<M> places;
	cplx in[M];

	places.find(f, short_place(f, at));
	places.load(f, in);

	for (size_t c = 0; c < some; c++) {

		cplx sum = czero();

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			sum = cadd(sum, cmul(in[m], map(from + c, places.g[m])));

		sums[c * f.some * f.P * f.nx + at] = sum;
	}
}

/* The last: back to all the places. */
template <unsigned M, class Map>
MRLANG_DEVICE double scatter_at(const Folded& f, const Map& map, const cplx* sums, size_t from, size_t some, size_t at)
{
	Places<M> places;
	cplx out[M];

	places.find(f, short_place(f, at));

	MRLANG_UNROLL
	for (unsigned m = 0; m < M; m++)
		out[m] = czero();

	for (size_t c = 0; c < some; c++) {

		const cplx back = sums[c * f.some * f.P * f.nx + at];

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			out[m] = cadd(out[m], cmulc(back, map(from + c, places.g[m])));
	}

	return places.store(f, out);
}

/* The same two for any number of places, one after the other, with at most MANY
 * coils at a time in registers.  Without a transform between them the weights
 * are in the first. */
enum { MANY = 16 };

template <class Map>
MRLANG_DEVICE void gather_any(const Folded& f, const Map& map, cplx* sums, size_t from, unsigned some, size_t at)
{
	const At a = short_place(f, at);
	const float weight = f.transformed ? 1.f : weight_at(f, a);
	cplx sum[MANY];

	MRLANG_UNROLL
	for (unsigned c = 0; c < MANY; c++)
		sum[c] = czero();

	for (unsigned m = 0; m < f.first.many; m++) {

		cplx phase, w[MANY];
		const size_t g = fallen(f, 0, m, a.row, a.j, &phase) * f.nx + a.x;
		const cplx in = cmul(f.src[g], phase);

		MRLANG_UNROLL
		for (unsigned c = 0; c < MANY; c++)
			w[c] = (c < some) ? map(from + c, g) : czero();

		MRLANG_UNROLL
		for (unsigned c = 0; c < MANY; c++)
			sum[c] = cadd(sum[c], cmul(in, w[c]));
	}

	MRLANG_UNROLL
	for (unsigned c = 0; c < MANY; c++)
		if (c < some)
			sums[c * f.some * f.P * f.nx + at] = cscale(sum[c], weight);
}

template <class Map>
MRLANG_DEVICE double scatter_any(const Folded& f, const Map& map, const cplx* sums, size_t from, unsigned some, size_t at)
{
	const At a = short_place(f, at);
	double total = 0.;
	cplx back[MANY];

	MRLANG_UNROLL
	for (unsigned c = 0; c < MANY; c++)
		back[c] = (c < some) ? sums[c * f.some * f.P * f.nx + at] : czero();

	for (unsigned m = 0; m < f.first.many; m++) {

		cplx phase, w[MANY], v = czero();
		const size_t g = fallen(f, 0, m, a.row, a.j, &phase) * f.nx + a.x;

		MRLANG_UNROLL
		for (unsigned c = 0; c < MANY; c++)
			w[c] = (c < some) ? map(from + c, g) : czero();

		MRLANG_UNROLL
		for (unsigned c = 0; c < MANY; c++)
			v = cadd(v, cmulc(back[c], w[c]));

		v = cscale(cmulc(v, phase), f.scale);

		if (f.adds)
			v = cadd(v, f.dst[g]);

		if (nullptr != f.last.p)
			total += f.last(g, v);

		f.dst[g] = v;
	}

	return total;
}

/* Short lines there, by the weights, and back. */
template <class Kind>
MRLANG_DEVICE void short_block(const Folded& f, Kind l, const cplx* table, cplx* sums, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const unsigned L = f.along;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const size_t S = L ? f.nx : f.some * f.nx, x0 = bx * T;
	const size_t coil = by / f.some, row = f.from + by % f.some;
	cplx* const line = sums + coil * f.some * f.P * f.nx + by % f.some * (L ? f.P * f.nx : f.nx) + x0;
	cplx* tile = staged(smem, table, l, tid, nthreads);

	for (unsigned k = tid; k < f.P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);
		tile[(size_t)j * Q + c] = (x0 + c < f.nx) ? line[j * S + c] : czero();
	}

	MRLANG_SYNC();
	forward(tile, Q, T, l, turns, f.P, tid, nthreads);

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

	inverse(tile, Q, T, l, turns, f.P, tid, nthreads);

	for (unsigned k = tid; k < f.P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c < f.nx)
			line[j * S + c] = tile[(size_t)j * Q + c];
	}
}

#ifndef MRLANG_LINES_LIBRARY
/* The convolution along the readout: a value at a frequency by the function there. */
struct Along {

	const float* w;
	float scale;

	MRLANG_DEVICE cplx mid(size_t e, cplx v) const { return cscale(v, w[e] * scale); }
};

/* Of so many lines of the readout, in place; false where there is no transform for it. */
inline bool along_readout(const Folded& f, cplx* sums, size_t lines, cudaStream_t s)
{
	Length l;

	return (nullptr == f.along_x) ||
		(length_of(f.filled, &l) && pass_inner(sums, lines, f.nx, l, Outer{}, Along{ f.along_x, 1.f / (float)f.filled }, s));
}
#endif

/* The coils taken at a time: short arrays of half an image together. */
inline size_t at_a_time(const Folded& f, unsigned M) { return (M >= 4) ? M / 2 : 1; }

inline size_t at_a_time_any(const Folded& f) { return (f.first.many / 2 < MANY) ? f.first.many / 2 : (size_t)MANY; }

/* The same room for all coils and fewer of the short lines, which leaves the image to
 * those that have not been read: the answer can lie there.  A group of coils at a time
 * instead where so few lines are not enough for the card (`least` places), or where
 * there is but one line. */
struct Share {

	size_t coils;
	unsigned rows;
};

inline Share share_of(const Folded& f, size_t held, size_t least)
{
	if (f.coils <= held)
		return Share{ f.coils, f.rows };

	const size_t rows = held * f.rows / f.coils;

	if ((0 == rows) || (rows * f.P * f.nx < least))
		return Share{ held, f.rows };

	const size_t times = (f.rows + rows - 1) / rows;

	return Share{ f.coils, (unsigned)((f.rows + times - 1) / times) };
}

/* The three passes for one share after the other: `there(f, sums, coil, n)` and
 * `back(..)` for at most `many` coils a call, `lines(f, coils)` between them. */
template <class There, class Lines, class Back>
int shared(Folded f, const Share& share, size_t many, cplx* sums, There there, Lines lines, Back back)
{
	const Last last = f.last;
	const bool adds = f.adds;

	for (size_t from = 0; from < f.coils; from += share.coils)
		for (f.from = 0; f.from < f.rows; f.from += share.rows) {

			const size_t some = (f.coils - from < share.coils) ? f.coils - from : share.coils;

			f.some = (f.rows - f.from < share.rows) ? f.rows - f.from : share.rows;

			const size_t each = f.some * (size_t)f.P * f.nx;

			for (size_t c = 0; c < some; c += many)
				there(f, sums + c * each, from + c, (some - c < many) ? some - c : many);

			if (int error = lines(f, some))
				return error;

			for (size_t c = 0; c < some; c += many) {

				const size_t n = (some - c < many) ? some - c : many;

				f.adds = adds || (0 < from + c);
				f.last = (from + c + n == f.coils) ? last : Last{};
				back(f, sums + c * each, from + c, n);
			}
		}

	return 0;
}

/* Whether these passes may write the answer over the image. */
inline bool shared_in_place(const Folded& f, size_t held, size_t least) { return share_of(f, held, least).coils == f.coils; }

#ifdef __CUDACC__

/* The threads to a block at most, which leaves each its registers.  128 of them for
 * 512 threads: unbounded the compiler takes up to 255, for half the lines side by
 * side, and with 167 90 x 128 x 128 took 3.1 ms on an A40 for 0.74.  The transform
 * for all factors gets 255: with 128 it kept 450 to 1000 bytes a thread in memory for
 * 16 to 500, and 5 x 136 x 156 (lines of 68 = 4 x 17) took 0.88 for 0.53. */
template <class Kind>
constexpr int most_threads() { return std::is_same<Kind, Heavy>::value ? 256 : 512; }

template <unsigned B, unsigned M, Half H, class Map, class Kind>
__global__ void __launch_bounds__(most_threads<Kind>()) folded_kernel(Folded f, Kind l, const cplx* table, Map map, Acquired acquired, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	folded_block<B, M, H>(f, l, table, map, T, reinterpret_cast<cplx*>(smem), acquired, blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned B, unsigned M, Half H, class Map, class Kind>
int folded_as(const Folded& f, Kind l, const cplx* table, Map map, const Acquired& acquired, cudaStream_t s)
{
	cudaFuncAttributes can;

	if (cudaSuccess != cudaFuncGetAttributes(&can, folded_kernel<B, M, H, Map, Kind>)) {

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

	/* `spread`, down to pairs: a small image has fewer blocks than the card
	 * runs at once (39 for the 84 processors of an A40 at 5 x 136 x 156). */
	while ((0 == tune().strided) && (T > 2) && (2 * f.nx * f.rows < (size_t)5 * processors() * T))
		T /= 2;

	if ((f.P * T > most) || (shared_of(f.P, T) > MRLANG_LINES_SHARED))
		return 1;

	dim3 grid((unsigned)((f.nx + T - 1) / T), f.rows);
	folded_kernel<B, M, H, Map, Kind><<<grid, f.P * T, shared_of(f.P, T), s>>>(f, l, table, map, acquired, T);
	return (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

template <unsigned B, unsigned M, Half H = BOTH, class Map>
int folded(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s, const Acquired* acquired = nullptr)
{
	const Acquired all = (nullptr != acquired) ? *acquired : Acquired{ nullptr, 0, f.coils };
	int error = 0;

	by_length(l, [&](auto as) {
		error = folded_as<B, M, H>(f, as, table, map, all, s);
		return true;
	});
	return error;
}

template <unsigned M, class Map>
__global__ void direct_kernel(Folded f, Map map)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	double total = 0.;

	if (at < f.rows * (size_t)f.P * f.nx)
		total = direct_at<M>(f, map, at);

	f.last.total(total, reinterpret_cast<double*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <unsigned M, class Map>
int directly(Folded f, Map map, cudaStream_t s)
{
	f.some = f.rows;

	const size_t each = f.rows * (size_t)f.P * f.nx;
	const unsigned threads = 128;

	direct_kernel<M><<<(unsigned)((each + threads - 1) / threads), threads, threads * sizeof(double), s>>>(f, map);
	return (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

template <unsigned M, class Map>
__global__ void gather_kernel(Folded f, Map map, cplx* sums, size_t from, size_t some)
{
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	if (at < f.some * (size_t)f.P * f.nx)
		gather_at<M>(f, map, sums, from, some, at);
}

template <unsigned M, class Map>
__global__ void scatter_kernel(Folded f, Map map, const cplx* sums, size_t from, size_t some)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	double total = 0.;

	if (at < f.some * (size_t)f.P * f.nx)
		total = scatter_at<M>(f, map, sums, from, some, at);

	f.last.total(total, reinterpret_cast<double*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <class Kind>
__global__ MRLANG_REGISTERS(Kind) void short_kernel(Folded f, Kind l, const cplx* table, cplx* sums, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	short_block(f, l, table, sums, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* Places that keep the card at work: four blocks of 128 threads for a processor. */
inline size_t least_places(void) { return (size_t)512 * processors(); }

/* The short lines of so many coils, there and back. */
inline int short_lines(const Folded& f, Length l, const cplx* table, cplx* sums, size_t coils, unsigned T, cudaStream_t s)
{
	if (!along_readout(f, sums, coils * f.some * f.P, s))
		return 1;

	const dim3 grid((unsigned)((f.nx + T - 1) / T), (unsigned)(coils * f.some));

	if (f.transformed)
		by_length(l, [&](auto as) {
			short_kernel<<<grid, threads_for(f.P), shared_of(f.P, T), s>>>(f, as, table, sums, T);
			return true;
		});

	return (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

inline unsigned place_blocks(const Folded& f, unsigned threads) { return (unsigned)((f.some * (size_t)f.P * f.nx + threads - 1) / threads); }

template <unsigned M, class Map>
int in_three(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	const Share share = share_of(f, at_a_time(f, M), least_places());
	cplx* const sums = (cplx*)scratch(0, share.coils * share.rows * f.P * f.nx * sizeof(cplx));
	const unsigned T = tile_for(f.P, tune().strided), threads = 128;

	if ((nullptr == sums) || (0 == T))
		return 1;

	const int error = shared(f, share, share.coils, sums,
		[&](const Folded& g, cplx* to, size_t from, size_t some) {
			gather_kernel<M><<<place_blocks(g, threads), threads, 0, s>>>(g, map, to, from, some);
		},
		[&](const Folded& g, size_t coils) { return short_lines(g, l, table, sums, coils, T, s); },
		[&](const Folded& g, const cplx* of, size_t from, size_t some) {
			scatter_kernel<M><<<place_blocks(g, threads), threads, threads * sizeof(double), s>>>(g, map, of, from, some);
		});

	return error ? error : (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

template <class Map>
__global__ void gather_any_kernel(Folded f, Map map, cplx* sums, size_t from, unsigned some)
{
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;

	if (at < f.some * (size_t)f.P * f.nx)
		gather_any(f, map, sums, from, some, at);
}

template <class Map>
__global__ void scatter_any_kernel(Folded f, Map map, const cplx* sums, size_t from, unsigned some)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t at = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
	double total = 0.;

	if (at < f.some * (size_t)f.P * f.nx)
		total = scatter_any(f, map, sums, from, some, at);

	f.last.total(total, reinterpret_cast<double*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <class Map>
int in_three_any(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	const Share share = share_of(f, at_a_time_any(f), least_places());
	cplx* const sums = (cplx*)scratch(0, share.coils * share.rows * f.P * f.nx * sizeof(cplx));
	const unsigned T = f.transformed ? tile_for(f.P, tune().strided) : 1, threads = 128;

	if ((nullptr == sums) || (0 == T))
		return 1;

	const int error = shared(f, share, MANY, sums,
		[&](const Folded& g, cplx* to, size_t from, size_t some) {
			gather_any_kernel<<<place_blocks(g, threads), threads, 0, s>>>(g, map, to, from, (unsigned)some);
		},
		[&](const Folded& g, size_t coils) { return short_lines(g, l, table, sums, coils, T, s); },
		[&](const Folded& g, const cplx* of, size_t from, size_t some) {
			scatter_any_kernel<<<place_blocks(g, threads), threads, threads * sizeof(double), s>>>(g, map, of, from, (unsigned)some);
		});

	return error ? error : (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

#elif defined(MRLANG_LINES_LIBRARY)

/* The host as a target of its own.  A thread takes the places that fall on one
 * set of short lines, over a piece of the readout that its cache holds: the
 * image is read once and written once, and a coil costs one read of its map,
 * which is in the cache still on the way back.  A coil at a time the image was
 * read, and read and written, for every coil: 40 x 270 x 310, 12 coils, 1.6 GB,
 * against 0.4. */
#ifndef MRLANG_FOLD_CACHE
#define MRLANG_FOLD_CACHE (512 * 1024)
#endif

/* The rows of a map that one piece reads lie pages apart, where a processor does
 * not read ahead by itself: `ahead` rows on is asked for in time. */
#ifndef MRLANG_FOLD_AHEAD
#define MRLANG_FOLD_AHEAD 8
#endif

inline const void* line_of(const Maps& m, size_t c, size_t g) { return m.w + c * m.apart + g; }
inline const void* line_of(const PairMaps& m, size_t c, size_t g) { return m.w + c * m.apart + 2 * g; }

/* Written into its caller at once: a function that only asks has no effect that GCC
 * knows of, and it drops the calls. */
__attribute__((always_inline)) inline void ask_for(const void* from, size_t bytes)
{
	const uintptr_t end = (uintptr_t)from + bytes;

	for (uintptr_t at = (uintptr_t)from / 64 * 64; at < end; at += 64)
		__builtin_prefetch((const void*)at, 0, 3);
}

/* An array that a thread works in, from the border of a cache line on.  A register as wide
 * as a line would else be read from two of them, every time. */
template <class T>
struct AtBorder {

	typedef T value_type;

	AtBorder(void) = default;
	template <class U>
	AtBorder(const AtBorder<U>&) {}

	T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
	void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }

	bool operator==(const AtBorder&) const { return true; }
	bool operator!=(const AtBorder&) const { return false; }
};

template <class T>
using Working = std::vector<T, AtBorder<T>>;

/* Tiles of a volume, shared out one by one: `f` runs once on a thread, makes what it works
 * in, and asks for the next tile until there is none.  `over_threads` calls its function
 * for every eighth of a share, and with the few tiles of a readout that is every tile. */
template <class F>
void over_tiles(size_t tiles, F f)
{
	std::atomic<size_t> taken(0);

	over_threads(std::min(tiles, (size_t)mrlang_max_threads()), [&](size_t begin, size_t end) {

		if (begin < end)
			f([&](size_t& tile) { return (tile = taken.fetch_add(1, std::memory_order_relaxed)) < tiles; });
	}, true);
}

/* An entry by its two numbers: copied as a whole, clang takes it for one of
 * eight bytes and does not vectorize the loop around it. */
inline cplx at(const cplx* p, size_t i)
{
	const float* const f = (const float*)p;
	cplx v;

	v.x = f[2 * i];
	v.y = f[2 * i + 1];
	return v;
}

inline void put(cplx* p, size_t i, cplx v)
{
	float* const f = (float*)p;

	f[2 * i] = v.x;
	f[2 * i + 1] = v.y;
}

inline cplx at(const Maps& m, size_t c, size_t g) { return at(m.w + c * m.apart, g); }
inline cplx at(const PairMaps& m, size_t c, size_t g) { return m(c, g); }

/* sum += a map, and back; loops the compiler vectorizes. */
template <class Map>
void onto(cplx* __restrict sum, const cplx* __restrict in, const Map map, size_t coil, size_t g, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(sum, x, cadd(at(sum, x), cmul(at(in, x), at(map, coil, g + x))));
}

template <class Map>
void back_from(cplx* __restrict out, const cplx* __restrict sum, const Map map, size_t coil, size_t g, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(out, x, cadd(at(out, x), cmulc(at(sum, x), at(map, coil, g + x))));
}

inline void turned(cplx* __restrict v, const cplx* __restrict from, cplx by, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(v, x, cmul(at(from, x), by));
}

/* By the weights of neighbours, `step` apart: one for all, or one for each. */
inline void weighted(cplx* __restrict v, const float* __restrict w, size_t step, size_t n)
{
	const float all = w[0];

	if (0 == step)
		MRLANG_APART
		for (size_t x = 0; x < n; x++)
			put(v, x, cscale(at(v, x), all));

	else if (1 == step)
		MRLANG_APART
		for (size_t x = 0; x < n; x++)
			put(v, x, cscale(at(v, x), w[x]));

	else
		for (size_t x = 0; x < n; x++)
			put(v, x, cscale(at(v, x), w[x * step]));
}

/* `sets` times P short lines of n places side by side, along the lines. */
inline void along_lines(cplx* tile, size_t sets, size_t P, size_t n, bool fwd)
{
	const int64_t shape[3] = { (int64_t)sets, (int64_t)P, (int64_t)n };
	const int64_t strides[3] = { (int64_t)(P * n), (int64_t)n, 1 };

	mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, fwd ? 1 : 0, 1.0, 1);
}

/* The short lines that go together (`row`), n places of the readout wide from
 * x0 on: which places of the image fall on them, and room for these in and out. */
struct FoldedPiece {

	const Folded& f;
	unsigned row;
	size_t x0, n;
	size_t* place;
	cplx *phases, *in, *out;
	size_t given = n;	/* places that there are, the others being zero */

	size_t places(void) const { return (size_t)f.second.many * f.first.many * f.P; }

	void take(void) const
	{
		const size_t M = f.first.many, P = f.P;

		for (size_t b = 0, k = 0; b < f.second.many; b++)
			for (size_t m = 0; m < M; m++)
				for (size_t j = 0; j < P; j++, k++) {

					place[k] = fallen(f, b, m, row, j, &phases[k]) * f.nx + x0;
					turned(in + k * n, f.src + place[k], phases[k], n);
				}

		memset((void*)out, 0, sizeof(cplx) * places() * n);
	}

	/* The short lines of `coils` coils at the head of `room`, B P of them n wide for
	 * each, through what is between the folds; one more line of room behind them. */
	void short_lines(cplx* room, size_t coils = 1) const
	{
		const size_t B = f.second.many, P = f.P;

		if (f.transformed)
			along_lines(room, coils * B, P, n, true);

		for (size_t c = 0; c < coils; c++)
			between(room + c * B * P * n, room + coils * B * P * n);

		if (f.transformed)
			along_lines(room, coils * B, P, n, false);
	}

	/* The second fold's phase of set b at frequency e. */
	cplx turn(size_t b, size_t e) const
	{
		const size_t P = f.P, L = f.along;
		const size_t other = (size_t)f.second.to[2 * (b * (size_t)f.rows * P + (L ? (size_t)row * P : (size_t)row)) + (1 - L)];

		return f.second.phases[L ? other * P + e : e * f.N[1] + other];
	}

	const float* weights_at(size_t e) const
	{
		return f.weights + (f.along ? row : e) * f.apart[0] + (f.along ? e : row) * f.apart[1] + x0 * f.apart[2];
	}

	void between(cplx* tile, cplx* joined) const
	{
		const size_t B = f.second.many, P = f.P;

		for (size_t e = 0; e < P; e++) {

			cplx* line = tile + e * n;

			if (B > 1) {

				memset((void*)joined, 0, sizeof(cplx) * n);

				for (size_t b = 0; b < B; b++) {

					const cplx by = turn(b, e);
					const cplx* const from = tile + (b * P + e) * n;

					MRLANG_APART
					for (size_t x = 0; x < n; x++)
						put(joined, x, cadd(at(joined, x), cmul(at(from, x), by)));
				}

				line = joined;
			}

			if (nullptr != f.weights) {

				weighted(line, weights_at(e), f.apart[2], given);
			}


			for (size_t b = 0; (B > 1) && (b < B); b++) {

				cplx by = turn(b, e);
				by.y = -by.y;
				turned(tile + (b * P + e) * n, joined, by, n);
			}
		}
	}

	/* A coil there and back; `room` for its short lines. */
	template <class Map>
	void coil(const Map& map, size_t coil, cplx* room) const
	{
		const size_t B = f.second.many, M = f.first.many, P = f.P;
		cplx* const tile = room;

		memset((void*)tile, 0, sizeof(cplx) * B * P * n);

		for (size_t b = 0, k = 0; b < B; b++)
			for (size_t m = 0; m < M; m++)
				for (size_t j = 0; j < P; j++, k++) {

					const size_t next = k + MRLANG_FOLD_AHEAD, all = B * M * P;

					if (MRLANG_FOLD_AHEAD && ((next < all) || (coil + 1 < f.coils)))
						ask_for(line_of(map, coil + next / all, place[next % all]), n * map.bytes);

					onto(tile + (b * P + j) * n, in + k * n, map, coil, place[k], n);
				}

		short_lines(room);

		for (size_t b = 0, k = 0; b < B; b++)
			for (size_t m = 0; m < M; m++)
				for (size_t j = 0; j < P; j++, k++)
					back_from(out + k * n, tile + (b * P + j) * n, map, coil, place[k], n);
	}

	void put_down(void) const
	{
		/* The solver's sum (`Last`) is not asked of the host's kernels: ends_for. */
		for (size_t k = 0; k < places(); k++) {

			cplx* const __restrict to = f.dst + place[k];
			const cplx* const __restrict from = out + k * n;
			const cplx by = phases[k];
			const float scale = f.scale;
			const bool adds = f.adds;

			MRLANG_APART
			for (size_t x = 0; x < n; x++) {

				const cplx v = cscale(cmulc(at(from, x), by), scale);
				put(to, x, adds ? cadd(v, at(to, x)) : v);
			}
		}
	}
};

/* The convolution along the readout on a processor.  The lines wanted for it are whole,
 * and one set of them with all its places is more than a cache holds.  So the short lines
 * are written down, for as many rows as there are threads: those of several sets
 * transformed and joined, one set's as they are, and transformed whole (32 x 432 x 496,
 * 12 coils, 4 cores: 96 ms, in pieces 126).  The convolution goes over them in front of
 * the weights, and lines without any weight are left out. */
struct Convolved {

	const Folded& f;
	unsigned row;

	const float* weights(size_t e) const
	{
		return f.weights + (f.along ? row : e) * f.apart[0] + (f.along ? e : row) * f.apart[1];
	}

	bool empty(size_t e) const
	{
		const size_t apart = f.apart[2], n = (0 != apart) ? f.nx : 1;
		size_t x = 0;

		if (nullptr == f.weights)
			return false;

		while ((x < n) && (0.f == weights(e)[x * apart]))
			x++;

		return n == x;
	}

	/* The P lines of `lines`; `room` for BATCH zero-filled ones. */
	enum { BATCH = 8 };

	void operator()(cplx* lines, cplx* room) const
	{
		const bool whole = f.transformed && (1 == f.second.many);
		const size_t n = f.nx, Q = f.filled;
		const float scale = 1.f / (float)Q;
		size_t held = 0, which[BATCH];

		if (whole)
			along_lines(lines, 1, f.P, n, true);

		for (size_t e = 0; e <= f.P; e++) {

			if ((BATCH == held) || ((f.P == e) && (held > 0))) {

				transformed(room, held, (unsigned)Q, true);

				for (size_t k = 0; k < held; k++)
					weighted(room + k * Q, f.along_x, 1, Q);

				transformed(room, held, (unsigned)Q, false);

				for (size_t k = 0; k < held; k++) {

					const cplx* const __restrict from = room + k * Q;
					cplx* const __restrict to = lines + which[k] * n;

					MRLANG_APART
					for (size_t x = 0; x < n; x++)
						put(to, x, cscale(at(from, x), scale));

					if (nullptr != f.weights)
						weighted(to, weights(which[k]), f.apart[2], n);
				}

				held = 0;
			}

			if (f.P == e)
				break;

			if (empty(e)) {

				memset((void*)(lines + e * n), 0, sizeof(cplx) * n);
				continue;
			}

			memcpy((void*)(room + held * Q), lines + e * n, sizeof(cplx) * n);
			memset((void*)(room + held * Q + n), 0, sizeof(cplx) * (Q - n));
			which[held++] = e;
		}

		if (whole)
			along_lines(lines, 1, f.P, n, false);
	}
};

/* A piece of the short lines of several sets, transformed and added up, into the whole lines. */
inline void joined_to(const FoldedPiece& piece, const Convolved& by, cplx* tile, cplx* lines)
{
	const Folded& f = piece.f;
	const size_t B = f.second.many, P = f.P, n = piece.n;

	if (f.transformed)
		along_lines(tile, B, P, n, true);

	for (size_t e = 0; e < P; e++) {

		cplx* const to = lines + e * f.nx;

		if (by.empty(e))
			continue;

		memset((void*)to, 0, sizeof(cplx) * n);

		for (size_t b = 0; b < B; b++) {

			const cplx turn = piece.turn(b, e);
			const cplx* const from = tile + (b * P + e) * n;

			MRLANG_APART
			for (size_t x = 0; x < n; x++)
				put(to, x, cadd(at(to, x), cmul(at(from, x), turn)));
		}
	}
}

/* And back. */
inline void parted_from(const FoldedPiece& piece, const Convolved& by, cplx* tile, const cplx* lines)
{
	const Folded& f = piece.f;
	const size_t B = f.second.many, P = f.P, n = piece.n;

	for (size_t b = 0; b < B; b++)
		for (size_t e = 0; e < P; e++) {

			cplx* const to = tile + (b * P + e) * n;

			if (by.empty(e)) {

				memset((void*)to, 0, sizeof(cplx) * n);

			} else {

				cplx turn = piece.turn(b, e);
				turn.y = -turn.y;
				turned(to, lines + e * f.nx, turn, n);
			}
		}

	if (f.transformed)
		along_lines(tile, B, P, n, false);
}

template <class Map>
int folded_along_host(const Folded& given, const Map& map)
{
	const size_t B = given.second.many, M = given.first.many, P = given.P, nx = given.nx, places = B * M * P;
	const size_t threads = (size_t)mrlang_max_threads(), sets = (given.rows < threads) ? given.rows : threads;
	const size_t coils = (given.coils < 16) ? given.coils : 16, each = P * nx;
	size_t n = MRLANG_FOLD_CACHE / (3 * sizeof(cplx) * places) / 8 * 8;

	n = (n < 16) ? 16 : n;
	n = (n < nx) ? n : nx;

	const size_t pieces = (nx + n - 1) / n;
	cplx* const sums = (cplx*)mrlang_take(sizeof(cplx) * sets * coils * each);

	if (nullptr == sums)
		return 1;

	Folded f = given;

	for (size_t from = 0; from < f.coils; from += coils) {

		const size_t some = (f.coils - from < coils) ? f.coils - from : coils;

		for (size_t first = 0; first < f.rows; first += sets) {

			const size_t rows = (f.rows - first < sets) ? f.rows - first : sets;

			/* `there`: the places onto the short lines; else back. */
			const auto ends = [&](bool there) {

				over_threads(rows * pieces, [&](size_t begin, size_t end) {

					std::vector<size_t> place(places);
					std::vector<cplx> phases(places);
					cplx* const room = (cplx*)mrlang_take(sizeof(cplx) * (2 * places + B * P) * n);

					for (size_t t = begin; t < end; t++) {

						const size_t r = t / pieces, x0 = t % pieces * n, wide = (nx - x0 < n) ? nx - x0 : n;
						const FoldedPiece piece{ f, (unsigned)(first + r), x0, wide, place.data(), phases.data(), room, room + places * n };
						const Convolved by{ f, (unsigned)(first + r) };

						piece.take();

						for (size_t c = 0; c < some; c++) {

							cplx* const lines = sums + (r * coils + c) * each + x0;
							cplx* const tile = (B > 1) ? room + 2 * places * n : lines;
							const size_t apart = (B > 1) ? wide : nx;

							for (size_t j = 0; there && (j < B * P); j++)
								memset((void*)(tile + j * apart), 0, sizeof(cplx) * wide);

							if (!there && (B > 1))
								parted_from(piece, by, tile, lines);

							for (size_t b = 0, k = 0; b < B; b++)
								for (size_t m = 0; m < M; m++)
									for (size_t j = 0; j < P; j++, k++) {

										const size_t next = k + MRLANG_FOLD_AHEAD;

										if (MRLANG_FOLD_AHEAD && ((next < places) || (c + 1 < some)))
											ask_for(line_of(map, from + c + next / places, place[next % places]), wide * map.bytes);

										cplx* const line = tile + (b * P + j) * apart;

										if (there)
											onto(line, piece.in + k * wide, map, from + c, place[k], wide);
										else
											back_from(piece.out + k * wide, line, map, from + c, place[k], wide);
									}

							if (there && (B > 1))
								joined_to(piece, by, tile, lines);
						}

						if (!there)
							piece.put_down();
					}

					mrlang_give(room);
				});
			};

			ends(true);

			over_threads(rows * some, [&](size_t begin, size_t end) {

				cplx* const room = (cplx*)mrlang_take(sizeof(cplx) * Convolved::BATCH * (size_t)f.filled);

				for (size_t t = begin; t < end; t++)
					Convolved{ f, (unsigned)(first + t / some) }(sums + (t / some * coils + t % some) * each, room);

				mrlang_give(room);
			});

			ends(false);
		}

		f.adds = true;
	}

	mrlang_give(sums);
	return 0;
}

template <class Map>
void folded_piece(const Folded& f, const Map& map, unsigned row, size_t x0, size_t n, cplx* room, size_t* place, cplx* phases)
{
	const size_t held = (size_t)f.second.many * f.first.many * f.P * n;
	const FoldedPiece piece{ f, row, x0, n, place, phases, room, room + held };

	piece.take();

	for (size_t coil = 0; coil < f.coils; coil++)
		piece.coil(map, coil, room + 2 * held);

	piece.put_down();
}

template <class Map>
int folded_host(const Folded& f, const Map& map)
{
	if (nullptr != f.along_x)
		return folded_along_host(f, map);

	const size_t places = (size_t)f.second.many * f.first.many * f.P;
	size_t n = MRLANG_FOLD_CACHE / (3 * sizeof(cplx) * places) / 8 * 8;

	n = (n < 16) ? 16 : n;
	n = (n < f.nx) ? n : f.nx;

	/* With few pieces none of the threads waits for the last ones: 5 of them
	 * on 4 threads take as long as 8 (5 x 136 x 156). */
	const size_t threads = (size_t)mrlang_max_threads();
	const size_t all = (f.nx + n - 1) / n * f.rows, even = all / threads * threads;

	if ((all > threads) && (all < 4 * threads) && (0 == even % f.rows))
		n = (f.nx * f.rows + even - 1) / even;

	const size_t pieces = (f.nx + n - 1) / n, tasks = pieces * f.rows;

	over_threads(tasks, [&](size_t begin, size_t end) {

		std::vector<size_t> place(places);
		std::vector<cplx> phases(places);
		cplx* const room = (cplx*)malloc(sizeof(cplx) * n * (2 * places + (size_t)f.second.many * f.P + 1));

		for (size_t t = begin; t < end; t++) {

			const size_t x0 = (t % pieces) * n;

			folded_piece(f, map, (unsigned)(t / pieces), x0, (f.nx - x0 < n) ? f.nx - x0 : n, room, place.data(), phases.data());
		}

		free(room);
	});

	return 0;
}

/* What falls where in a plane, for all places along the readout alike. */
struct Run {

	size_t t, g, n;	/* from place t of the short lines on, place g of the image */
};

struct Falls {

	std::vector<Run> runs;
	std::vector<cplx> phases, turns;	/* of the image, and of the second fold */
	size_t each;	/* places of the short grid */

	explicit Falls(const Folded& f) : phases(f.N[0] * f.N[1]), each((size_t)f.rows * f.P)
	{
		const size_t B = f.second.many, L = f.along;

		for (size_t b = 0; b < B; b++)
			for (size_t m = 0; m < f.first.many; m++)
				for (size_t t = 0; t < each; t++) {

					const unsigned row = (unsigned)(L ? t / f.P : t % f.rows), j = (unsigned)(L ? t % f.P : t / f.rows);
					cplx phase;
					const size_t g = fallen(f, (unsigned)b, (unsigned)m, row, j, &phase);

					phases[g] = phase;

					if ((t > 0) && (runs.back().g + runs.back().n == g))
						runs.back().n++;
					else
						runs.push_back(Run{ b * each + t, g, 1 });
				}

		if (1 == B)
			return;

		turns.resize(B * each);

		for (size_t b = 0; b < B; b++)
			for (size_t t = 0; t < each; t++) {

				const size_t row = L ? t / f.P : t % f.rows, e = L ? t % f.P : t / f.rows;
				const size_t other = (size_t)f.second.to[2 * (b * each + (L ? row * f.P : row)) + (1 - L)];

				turns[b * each + t] = f.second.phases[L ? other * f.P + e : e * f.N[1] + other];
			}
	}
};

/* One place along the readout, whose plane, short lines and maps of a coil a
 * core's cache holds from the first step to the last. */
template <class Map>
void folded_plane(const Folded& f, const Falls& falls, const Map& map, cplx* room)
{
	const size_t B = f.second.many, S = falls.each, plane = f.N[0] * f.N[1];
	cplx *const in = room, *const out = in + plane, *const tile = out + plane, *const joined = tile + B * S;
	const cplx* const __restrict phases = falls.phases.data();
	const cplx* const __restrict src = f.src;

	MRLANG_APART
	for (size_t g = 0; g < plane; g++)
		put(in, g, cmul(at(src, g), at(phases, g)));

	memset((void*)out, 0, sizeof(cplx) * plane);

	const int64_t shape[3] = { (int64_t)B, (int64_t)f.P, (int64_t)f.rows };
	const int64_t strides[3] = { (int64_t)S, f.along ? 1 : (int64_t)f.rows, f.along ? (int64_t)f.P : 1 };

	for (size_t coil = 0; coil < f.coils; coil++) {

		memset((void*)tile, 0, sizeof(cplx) * B * S);

		for (const Run& r : falls.runs)
			onto(tile + r.t, in + r.g, map, coil, r.g, r.n);

		if (f.transformed)
			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 1, 1.0, 1);

		cplx* __restrict line = tile;

		if (B > 1) {

			memset((void*)joined, 0, sizeof(cplx) * S);

			for (size_t b = 0; b < B; b++)
				onto(joined, tile + b * S, Maps{ falls.turns.data(), S }, b, 0, S);

			line = joined;
		}

		if (nullptr != f.weights) {

			const size_t inner = f.along ? f.P : f.rows, step = f.apart[1];

			for (size_t t = 0; t < S; t += inner)
				weighted(line + t, f.weights + t / inner * f.apart[0], step, inner);
		}

		for (size_t b = 0; (B > 1) && (b < B); b++) {

			cplx* const __restrict to = tile + b * S;
			const cplx* const __restrict turn = falls.turns.data() + b * S;

			MRLANG_APART
			for (size_t t = 0; t < S; t++)
				put(to, t, cmulc(at(joined, t), at(turn, t)));
		}

		if (f.transformed)
			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 0, 1.0, 1);

		for (const Run& r : falls.runs)
			back_from(out + r.g, tile + r.t, map, coil, r.g, r.n);
	}

	cplx* const __restrict to = f.dst;
	const float scale = f.scale;
	const bool adds = f.adds;

	MRLANG_APART
	for (size_t g = 0; g < plane; g++) {

		const cplx v = cscale(cmulc(at(out, g), at(phases, g)), scale);
		put(to, g, adds ? cadd(v, at(to, g)) : v);
	}
}

inline Maps from_place(const Maps& m, size_t g) { return Maps{ m.w + g, m.apart }; }
inline PairMaps from_place(const PairMaps& m, size_t g) { return PairMaps{ m.w + 2 * g, m.apart }; }

/* The places along the readout in front of the plane (`_layout.Flat`): every
 * thread takes some of them. */
template <class Map>
int fold_planes(const Folded& f, size_t places, const Map& map)
{
	const size_t plane = f.N[0] * f.N[1];
	const Falls falls(f);

	over_threads(places, [&](size_t begin, size_t end) {

		Working<cplx> room(2 * plane + (f.second.many + 1) * falls.each);

		for (size_t at = begin; at < end; at++) {

			Folded one = f;

			one.src += at * plane;
			one.dst += at * plane;
			folded_plane(one, falls, from_place(map, at * plane), room.data());
		}
	});

	return 0;
}

inline int fold_normal(const Folded& f, const Maps& maps) { return folded_host(f, maps); }
inline int fold_normal(const Folded& f, const PairMaps& maps) { return folded_host(f, maps); }
#else

/* A block as one thread that has every place.  The tests also give each place its
 * own thread, as a card does (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <unsigned B, unsigned M, Half H = BOTH, class Map>
int folded(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t, const Acquired* acquired = nullptr)
{
	const Acquired all = (nullptr != acquired) ? *acquired : Acquired{ nullptr, 0, f.coils };
	const unsigned T = 4;
	std::vector<cplx> smem(f.P * (T + 2));

	for (unsigned row = 0; row < f.rows; row++)
		for (size_t bx = 0; bx < (f.nx + T - 1) / T; bx++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				folded_block<B, M, H>(f, l, table, map, T, smem.data(), all, bx, row, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(f.P * T, run);
		}

	return 0;
}

/* The sum of every place's part, where a solver asked for one. */
inline void counted(const Last& last, size_t at, double part)
{
	if (nullptr != last.p)
		last.parts[at % last.count] += part;
}

template <unsigned M, class Map>
int directly(Folded f, Map map, cudaStream_t)
{
	f.some = f.rows;

	for (size_t at = 0; at < f.rows * (size_t)f.P * f.nx; at++)
		counted(f.last, at, direct_at<M>(f, map, at));

	return 0;
}

/* As small as they are, all shares there can be. */
inline size_t least_places(void) { return 1; }

inline int short_lines(const Folded& f, Length l, const cplx* table, cplx* sums, size_t coils, cudaStream_t s)
{
	const unsigned T = 4;
	std::vector<cplx> smem(f.P * (T + 2));

	if (!along_readout(f, sums, coils * f.some * f.P, s))
		return 1;

	for (size_t by = 0; f.transformed && (by < coils * f.some); by++)
		for (size_t bx = 0; bx < (f.nx + T - 1) / T; bx++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				short_block(f, l, table, sums, T, smem.data(), bx, by, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(f.P * T, run);
		}

	return 0;
}

template <unsigned M, class Map>
int in_three(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	const Share share = share_of(f, at_a_time(f, M), least_places());
	std::vector<cplx> sums(share.coils * share.rows * f.P * f.nx);

	return shared(f, share, share.coils, sums.data(),
		[&](const Folded& g, cplx* to, size_t from, size_t some) {
			for (size_t at = 0; at < g.some * (size_t)g.P * g.nx; at++)
				gather_at<M>(g, map, to, from, some, at);
		},
		[&](const Folded& g, size_t coils) { return short_lines(g, l, table, sums.data(), coils, s); },
		[&](const Folded& g, const cplx* of, size_t from, size_t some) {
			for (size_t at = 0; at < g.some * (size_t)g.P * g.nx; at++)
				counted(g.last, at, scatter_at<M>(g, map, of, from, some, at));
		});
}

template <class Map>
int in_three_any(const Folded& f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	const Share share = share_of(f, at_a_time_any(f), least_places());
	std::vector<cplx> sums(share.coils * share.rows * f.P * f.nx);

	return shared(f, share, MANY, sums.data(),
		[&](const Folded& g, cplx* to, size_t from, size_t some) {
			for (size_t at = 0; at < g.some * (size_t)g.P * g.nx; at++)
				gather_any(g, map, to, from, (unsigned)some, at);
		},
		[&](const Folded& g, size_t coils) { return short_lines(g, l, table, sums.data(), coils, s); },
		[&](const Folded& g, const cplx* of, size_t from, size_t some) {
			for (size_t at = 0; at < g.some * (size_t)g.P * g.nx; at++)
				counted(g.last, at, scatter_any(g, map, of, from, (unsigned)some, at));
		});
}

#endif

#ifndef MRLANG_LINES_LIBRARY
/* With a convolution along the readout: on the lines that were acquired, the fewest
 * there are, between the two halves.  Of as many coils at once as fill about an image,
 * which each such group reads, and reads and writes: with four and more that is less
 * than their maps. */
template <unsigned B, unsigned M, class Map>
int folded_and_along(Folded f, Length l, const cplx* table, Map map, cudaStream_t s)
{
	const size_t each = f.rows * (size_t)f.P * f.nx, most = (B * M > 4) ? B * M : 4;
	const size_t held = (most < f.coils) ? most : f.coils;
	const Last last = f.last;
	cplx* const lines = (cplx*)scratch(0, held * each * sizeof(cplx));

	if (nullptr == lines)
		return 1;

	for (size_t from = 0; from < f.coils; from += held) {

		const Acquired now{ lines, from, (f.coils - from < held) ? f.coils - from : held };
		int error;

		f.last = (from + now.some == f.coils) ? last : Last{ nullptr, nullptr, 0.f, 1 };

		if (0 != (error = folded<B, M, THERE>(f, l, table, map, s, &now)))
			return error;

		if (!along_readout(f, lines, now.some * f.rows * f.P, s))
			return 1;

		if (0 != (error = folded<B, M, BACK>(f, l, table, map, s, &now)))
			return error;

		f.adds = true;
	}

	return 0;
}
#endif

/* The kernels, one for each number of sets and places: compiled once
 * (fold.cu), whatever the number of forms that call them.  0: done; 1: not one
 * of these, nothing written; 4: the card refused the launch. */
#ifndef MRLANG_LINES_LIBRARY
int fold_normal(const Folded& f, const Maps& maps);
int fold_normal(const Folded& f, const PairMaps& maps);
/* What they can do beside filling an array nobody reads (`Able`), or 1. */
int fold_able(const Folded& f);

/* The places in front of the plane: a processor's kernel only. */
template <class Map>
int fold_planes(const Folded&, size_t, const Map&) { return 1; }
#endif

} // namespace mrlang_lines
