/* Coil maps that a pass makes where it reads or writes the image, from their small k-space
 * kernels (`mri.expand`; `Made` in made.cuh is a processor's way).  With a matrix along each
 * axis a map is
 *
 *   map(z, y, x) = sum_k by_z(z, k) half(k, y, x),   half = by_y by_x kernel,
 *
 * and `half`, the kernel taken along two axes and still in k-space along the pass' own, is
 * small: 12.6 MiB for 24 samples of a coil at 256^3 where the map takes 128.  Row z of the
 * matrix is that of a transform about the centre, a geometric series, so what is left is a
 * polynomial in one root a place.  The lines of a pass that lie side by side need the same m
 * values, which wait in the first cache.
 *
 * Voxels n / 8 apart along the axis share most of it: their roots differ by eighths of a
 * turn, so that the terms k that are alike modulo 8 have one sum for all eight, and what is
 * left is a transform of length 8 (`eighths`).  For 24 samples and eight voxels that is 27
 * complex multiplications and 32 values read, where one by one takes 200 and 216. */
#ifndef MRLANG_HALF_MADE_CUH
#define MRLANG_HALF_MADE_CUH

#include "lines.cuh"
#include "short.h"

namespace mrlang_lines MRLANG_LOCAL {

/* Whether the matrix `by`, (n, m), turns by an eighth from row z to z + n / 8: it is that of
 * a transform of length n about the centre, and of no longer one. */
MRLANG_DEVICE bool in_eighths(const cplx* by, size_t n, size_t m)
{
	if ((0 != n % 8) || (0 != m % 8))
		return false;

	const cplx turn = by[(n / 2 + n / 8) * m + m / 2 + 1];
	const float all = by[(n / 2) * m + m / 2].x, square = .5f * all * all;

	return (turn.x > 0.f) && (turn.y > 0.f) && (fabsf(turn.x * turn.x - square) < 1e-3f * square)
		&& (fabsf(turn.y * turn.y - square) < 1e-3f * square);
}

/* sum_k by(z + j n / 8, k) term(k) for j = 0 .. 7; `row` is row z < n / 8 of the matrix. */
template <class Term>
MRLANG_DEVICE void eighths(const cplx* row, unsigned m, Term term, cplx (&v)[8])
{
	const cplx back = row[m / 2 - 1];
	const float size = 1.f / row[m / 2].x;
	const cplx root = { back.x * size, -back.y * size };
	const cplx two = cmul(root, root), four = cmul(two, two), eight = cmul(four, four);

	MRLANG_UNROLL
	for (unsigned a = 0; a < 8; a++)
		v[a] = term(m - 8 + a);

	for (unsigned b = m / 8 - 1; b-- > 0;) {

		MRLANG_UNROLL
		for (unsigned a = 0; a < 8; a++)
			v[a] = cadd(cmul(v[a], eight), term(8 * b + a));
	}

	MRLANG_UNROLL
	for (unsigned a = 0; a < 8; a++)
		v[a] = cmul(v[a], row[a]);

	brief<8, 1>::run(v);

	/* The frequencies are counted from the centre, m / 2 of them: half turns. */
	const float sign = (0 != m / 2 % 8) ? -1.f : 1.f;

	MRLANG_UNROLL
	for (unsigned j = 1; j < 8; j += 2)
		v[j] = cscale(v[j], sign);
}

struct HalfMade {

	const cplx* half;	/* of one coil */
	const cplx* by;		/* the matrix of the pass' axis, (n, m) */
	unsigned m, axis;	/* 0 or 2 */
	size_t s0, s1, s2, step;	/* from a place, and from a sample, to the next in `half` */

	MRLANG_DEVICE cplx at(size_t c0, size_t c1, size_t c2) const
	{
		const cplx* const row = by + ((0 == axis) ? c0 : c2) * m;
		const cplx* const from = half + c0 * s0 + c1 * s1 + c2 * s2;
		const cplx first = row[0], back = row[m / 2 - 1];
		const float size = 1.f / row[m / 2].x;
		const cplx root = { back.x * size, -back.y * size };
		cplx v = from[(m - 1) * step];

		for (unsigned k = m - 1; k-- > 0;)
			v = cadd(cmul(v, root), from[k * step]);

		return cmul(v, first);
	}

	/* The same for the eight voxels n / 8 apart from this one on, along the pass' axis. */
	MRLANG_DEVICE bool shared(size_t n) const { return in_eighths(by, n, m); }

	MRLANG_DEVICE void eight(size_t c0, size_t c1, size_t c2, cplx (&v)[8]) const
	{
		const cplx* const from = half + c0 * s0 + c1 * s1 + c2 * s2;

		eighths(by + ((0 == axis) ? c0 : c2) * m, m, [&](unsigned k) { return from[k * step]; }, v);
	}
};

/* The map at a voxel: made there, or handed over by who has made it. */
struct Here {};

MRLANG_DEVICE cplx map_at(const HalfMade& a, Here, size_t c0, size_t c1, size_t c2) { return a.at(c0, c1, c2); }
MRLANG_DEVICE cplx map_at(const HalfMade&, cplx map, size_t, size_t, size_t) { return map; }

/* The kernel of a coil, (m[0], m[1], m[2]), and the matrices of all, (n[d], m[d]). */
struct Bank {

	const cplx* core;
	const cplx* by[3];
	size_t m[3], n[3];
};

/* `half` of the coil for passes along `axis`, on its way; false where there is no memory
 * for it or the kernel is less than two samples wide. */
bool half_made(const Bank& a, unsigned axis, HalfMade* out, cudaStream_t stream);

} // namespace mrlang_lines

#endif /* MRLANG_HALF_MADE_CUH */
