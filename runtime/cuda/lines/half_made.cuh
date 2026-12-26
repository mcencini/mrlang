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
 * values, which wait in the first cache.  Counted for a voxel: 4 m multiplications and
 * additions in place of 8 bytes read, and the map is written nowhere. */
#ifndef MRLANG_HALF_MADE_CUH
#define MRLANG_HALF_MADE_CUH

#include "lines.cuh"

namespace mrlang_lines MRLANG_LOCAL {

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
};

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
