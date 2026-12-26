/* What the blocks of the line kernels hold, and which lines and matrices they
 * take: asked before anything is allocated or launched. */
#pragma once

#include <cstddef>

#include "planes.h"
#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

/* The most coefficients a matrix in the innermost pass couples. */
#define MRLANG_LINES_MOST 16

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
	return (count <= MRLANG_LINES_MOST) && (shared_of(P, (unsigned)count) <= MRLANG_LINES_SHARED);
}

} // namespace mrlang_lines
