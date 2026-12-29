/* What the blocks of the line kernels hold, and which lines and matrices they
 * take: asked before anything is allocated or launched. */
#pragma once

#include <cstddef>

#include "planes.h"
#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

/* The most coefficients a matrix in the innermost pass couples: on a processor also those
 * of slices excited together with two bases, 3 x 9. */
#ifdef MRLANG_LINES_LIBRARY
#define MRLANG_LINES_MOST 64
#else
#define MRLANG_LINES_MOST 16
#endif

/* The most coefficients that lie side by side in a block's tile (columns.cuh, series.cuh). */
#define MRLANG_COLUMNS_MOST 8

/* What a block may hold in shared memory on every card. */
#define MRLANG_LINES_SHARED (48 * 1024)

/* With cuFFTDx: the lengths compiled, by default the one of MRLANG_LINES_DX,
 * and the coefficients a matrix couples.  Everything else is refused before the
 * scratch volumes are taken and the first passes run: the library with our own
 * transform has volumes of its own, and both sets stay (A40, 192^3, a basis of
 * one row: 162 MiB). */
#ifndef MRLANG_LINES_DX_SIZES
#define MRLANG_LINES_DX_SIZES(X) X(MRLANG_LINES_DX)
#endif
#ifndef MRLANG_LINES_DX_RANK
#define MRLANG_LINES_DX_RANK 4
#endif

inline bool compiled_for(unsigned P)
{
#ifdef MRLANG_LINES_DX
#define MRLANG_LINES_DX_CASE(N) || (N == P)
	return false MRLANG_LINES_DX_SIZES(MRLANG_LINES_DX_CASE);
#undef MRLANG_LINES_DX_CASE
#else
	(void)P;
	return true;
#endif
}

/* What a block of T lines takes of the shared memory. */
inline size_t shared_of(unsigned P, unsigned T)
{
	return sizeof(cplx) * mrlang::planes::shared_values(P, T);
}

/* The same for a block of so many threads, which adds up a solver's sum there once its lines
 * are gone, one value of each thread (`Last::total`): more than short lines take. */
inline size_t shared_of(unsigned P, unsigned T, unsigned threads)
{
	const size_t lines = shared_of(P, T), sums = sizeof(double) * threads;

	return (lines > sums) ? lines : sums;
}

/* Lines of P side by side in a block: as many of 16, 8 or 4 as fit beside
 * the table (octet.cu's rule), or 0 where not even four do. */
inline unsigned tile_of(unsigned P)
{
#ifdef MRLANG_LINES_LIBRARY
	(void)P;
	return 16;	/* panels are sized by the cache, below */
#endif
	if (!compiled_for(P))
		return 0;

	for (unsigned T = 16; T >= 4; T /= 2)
		if (shared_of(P, T) <= MRLANG_LINES_SHARED)
			return T;

	return 0;
}

/* How a tile of T lines lies in the shared memory of `shared_of` (`Row`).  Lines
 * along an outer axis are visited across, all T at one place and then the next;
 * sixteen of them are spread as they are. */
MRLANG_DEVICE Row row_across(unsigned T)
{
	return Row(T, (T < 16) ? ((T > 1) ? T / 2 : 1) : 0);
}

/* Those along the innermost axis are visited along, by all threads of a warp in one
 * line.  Behind them T values more have room (`inner_block` of lines.cuh). */
MRLANG_DEVICE Row row_along(unsigned P, unsigned T)
{
	if (T >= 16)
		return Row(T + 1);

	return Row(T, ((P - 1) / 16 + (P - 1) / 8 * 3 + T <= P) ? 3 : 0);
}

/* The same for the innermost axis, whose lines are contiguous: a block may
 * hold one or two of them and still read whole lines of memory.  A readout is
 * often the long axis (wave encoding at three times 512), and it is here.  No more
 * lines than places: a line keeps where it starts beside a place of its number
 * (lines.cuh, inner_block). */
inline unsigned row_tile_of(unsigned P)
{
	const unsigned T = tile_of(P);

	if ((0 != T) || !compiled_for(P))
		return (T < P) ? T : P;

	return (shared_of(P, 2) <= MRLANG_LINES_SHARED) ? 2 : (shared_of(P, 1) <= MRLANG_LINES_SHARED) ? 1 : 0;
}

/* Whether the innermost pass takes a matrix across `count` coefficients. */
inline bool rows_fit(unsigned P, size_t count)
{
#ifdef MRLANG_LINES_DX
	if (MRLANG_LINES_DX_RANK != count)
		return false;
#endif
#ifdef MRLANG_LINES_LIBRARY
	return count <= MRLANG_LINES_MOST; /* there is no block to hold them */
#else
	return (count <= MRLANG_LINES_MOST) && (shared_of(P, (unsigned)count) <= MRLANG_LINES_SHARED);
#endif
}

/* How a tile lies that has T lines of each of R coefficients side by side.  A warp has a few places of eight neighbours along the lines, for
 * one coefficient at a time: with a multiple of eight lines these would share a bank. */
MRLANG_BOTH unsigned across_pitch(unsigned R, unsigned T)
{
	return (0 == R * T % 8) ? (R + 1) * T : R * T;
}

/* For flat images whose readout is not transformed (series.cuh): the most threads of a
 * block, and the most places each has.  What a thread keeps of them, map, image and sum, is
 * in its registers. */
#define MRLANG_SERIES_THREADS 256
#define MRLANG_SERIES_HELD 16

/* Places each thread of a block has, of as many threads as there may be; 0 where the block's
 * do not come out even. */
inline unsigned series_each(unsigned P, unsigned T)
{
	for (unsigned N : { 6, 8, 10, 12, MRLANG_SERIES_HELD })
		if ((0 == P * T % N) && (P * T / N <= MRLANG_SERIES_THREADS))
			return N;

	return 0;
}

/* The same with R coefficients: one number for each, so one kernel. */
constexpr unsigned series_each_of(unsigned R)
{
	return (R <= 2) ? 8 : (R <= 5) ? 4 : 2;
}

/* What a block is: places of the readout, threads, and how its tile lies. */
struct Strip {

	unsigned T, each, pitch;
	size_t shared;
};

/* As many places as the threads hold and the shared memory does; T is 0 where not one fits. */
inline Strip series_strip(unsigned P, unsigned R)
{
	for (unsigned T = 16; T > 0; T /= 2) {

		if (1 == R) {

			const unsigned each = series_each(P, T);

			if ((0 != each) && (shared_of(P, T) <= MRLANG_LINES_SHARED))
				return Strip{ T, each, 0, shared_of(P, T) };

			continue;
		}

		const unsigned each = series_each_of(R);

		/* Rather strips half as wide than so many threads that a processor has room for
		 * one block: A40, 32 x 256^2, 3 coefficients, 1.33 ms with 256 threads and 1.08
		 * with 128.  Strips of one place are slower again. */
		if ((0 != P * T % each) || (P * T / each > ((T > 2) ? 192 : MRLANG_SERIES_THREADS)))
			continue;

		for (unsigned pitch : { across_pitch(R, T), R * T + 1 })
			if (shared_of(P, pitch) <= MRLANG_LINES_SHARED)
				return Strip{ T, each, pitch, shared_of(P, pitch) };
	}

	return Strip{ 0, 0, 0, 0 };
}

/* Places that a block has of every coefficient: as many as its shared
 * memory holds, up to 8; 0 where not even two fit. */
inline unsigned columned_places(unsigned P, size_t rank)
{
	unsigned T = 8;

	while ((T > 1) && (shared_of(P, across_pitch((unsigned)rank, T)) > MRLANG_LINES_SHARED))
		T /= 2;

	return (T > 1) ? T : 0;
}

} // namespace mrlang_lines
