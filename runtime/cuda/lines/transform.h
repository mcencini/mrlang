/*
 * The transform of a tile of lines held in a block's shared memory: mrlang's
 * own, for lengths 2^k and 3 2^k read at run time, so a kernel is compiled
 * once and not once per length, on any card and under mrlang's license.
 *
 * It never reorders.  The forward transform is decimation in frequency
 * (Gentleman and Sande): natural order in, the frequencies out in the order
 * `order()` gives.  The inverse is decimation in time (Cooley and Tukey),
 * the same butterflies undone in reverse, and takes that order back to the
 * natural one.  What lies between the two -- a multiplication by a function
 * of frequency -- reads its function at `order(e)`, and a pass along another
 * axis does not care in which order the lines lie.  Unnormalised both ways:
 * forward then inverse multiplies by the length.
 *
 * The same code runs on a card and on the host: a card's block calls each
 * stage with its thread's index and the block's thread count and
 * synchronises between stages (MRLANG_SYNC); the host calls it as one
 * thread of one.  That is how the kernels are checked where there is no
 * card (tests/test_frontend.py, the generated line kernels on the host).
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define MRLANG_DEVICE __device__ inline
#define MRLANG_BOTH __host__ __device__ inline
#define MRLANG_SYNC() __syncthreads()
#else
#define MRLANG_DEVICE inline
#define MRLANG_BOTH inline
#define MRLANG_SYNC() ((void)0)
#endif

namespace mrlang_lines {

struct cplx { float x, y; };

MRLANG_DEVICE cplx cmul(cplx a, cplx b) { cplx c; c.x = a.x * b.x - a.y * b.y; c.y = a.x * b.y + a.y * b.x; return c; }
MRLANG_DEVICE cplx cmulc(cplx a, cplx b) { cplx c; c.x = a.x * b.x + a.y * b.y; c.y = a.y * b.x - a.x * b.y; return c; }	/* a conj(b) */
MRLANG_DEVICE cplx cscale(cplx a, float s) { a.x *= s; a.y *= s; return a; }
MRLANG_DEVICE cplx cadd(cplx a, cplx b) { a.x += b.x; a.y += b.y; return a; }
MRLANG_DEVICE cplx csub(cplx a, cplx b) { a.x -= b.x; a.y -= b.y; return a; }
MRLANG_DEVICE cplx czero(void) { cplx z; z.x = 0.f; z.y = 0.f; return z; }

/* A length: P = (three ? 3 : 1) << log2. */
struct Length {

	unsigned P;
	unsigned log2;
	unsigned three;
};

/* Whether a length is one the transform takes, and its parts. */
MRLANG_BOTH bool length_of(unsigned P, Length* l)
{
	unsigned rest = P, log2 = 0;

	while ((rest > 1) && (0 == (rest & 1))) {

		rest >>= 1;
		log2++;
	}

	if (((1 != rest) && (3 != rest)) || (log2 < 2))
		return false;

	l->P = P;
	l->log2 = log2;
	l->three = (3 == rest) ? 1 : 0;
	return true;
}

MRLANG_DEVICE unsigned reversed(unsigned v, unsigned bits)
{
	unsigned r = 0;

	for (unsigned i = 0; i < bits; i++)
		r |= ((v >> i) & 1u) << (bits - 1 - i);

	return r;
}

/* The frequency that the forward transform leaves at place `e`. */
MRLANG_DEVICE unsigned order(Length l, unsigned e)
{
	const unsigned N = 1u << l.log2;

	if (!l.three)
		return reversed(e, l.log2);

	/* The third r holds the frequencies 3 q + r, q bit-reversed. */
	return 3 * reversed(e % N, l.log2) + e / N;
}

/* The tile: element j of line c at tile[j * Q + c], T lines; `tw` holds
 * exp(-2 pi i k / P) for k < P.  One call does thread `tid`'s share of
 * `nthreads` of every stage, with a synchronisation after each. */
MRLANG_DEVICE void forward(cplx* tile, unsigned Q, unsigned T, Length l, const cplx* tw, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	unsigned N = P;

	if (l.three) {

		N = P / 3;

		/* y_r[j] = (a + w3^r b + w3^2r c) w^(r j): three sequences of a
		 * third the length, whose transforms are the frequencies 3 q + r. */
		for (unsigned k = tid; k < N * T; k += nthreads) {

			const unsigned c = k % T, j = k / T;
			cplx* p = tile + c;
			const cplx a = p[(size_t)j * Q], b = p[(size_t)(j + N) * Q], d = p[(size_t)(j + 2 * N) * Q];
			const cplx w3 = tw[N], w6 = tw[2 * N];

			p[(size_t)j * Q] = cadd(a, cadd(b, d));
			p[(size_t)(j + N) * Q] = cmul(cadd(a, cadd(cmul(b, w3), cmul(d, w6))), tw[j]);
			p[(size_t)(j + 2 * N) * Q] = cmul(cadd(a, cadd(cmul(b, w6), cmul(d, w3))), tw[(2 * j) % P]);
		}

		MRLANG_SYNC();
	}

	const unsigned thirds = P / N;

	for (unsigned h = N / 2; h >= 1; h /= 2) {

		const unsigned step = P / (2 * h);	/* w_(2h)^pos = tw[pos * step] */
		const unsigned items = (P / 2) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			const unsigned c = k % T, m = k / T;
			const unsigned group = m / h, pos = m % h;
			const size_t i0 = (size_t)group * 2 * h + pos;
			cplx* p = tile + c;
			const cplx a = p[i0 * Q], b = p[(i0 + h) * Q];

			p[i0 * Q] = cadd(a, b);
			p[(i0 + h) * Q] = cmul(csub(a, b), tw[pos * step]);
		}

		MRLANG_SYNC();
	}

	(void)thirds;
}

MRLANG_DEVICE void inverse(cplx* tile, unsigned Q, unsigned T, Length l, const cplx* tw, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const unsigned N = l.three ? P / 3 : P;

	for (unsigned h = 1; h <= N / 2; h *= 2) {

		const unsigned step = P / (2 * h);
		const unsigned items = (P / 2) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			const unsigned c = k % T, m = k / T;
			const unsigned group = m / h, pos = m % h;
			const size_t i0 = (size_t)group * 2 * h + pos;
			cplx* p = tile + c;
			const cplx a = p[i0 * Q], b = cmulc(p[(i0 + h) * Q], tw[pos * step]);

			p[i0 * Q] = cadd(a, b);
			p[(i0 + h) * Q] = csub(a, b);
		}

		MRLANG_SYNC();
	}

	if (l.three) {

		for (unsigned k = tid; k < N * T; k += nthreads) {

			const unsigned c = k % T, j = k / T;
			cplx* p = tile + c;
			const cplx w3 = tw[N], w6 = tw[2 * N];
			const cplx y0 = p[(size_t)j * Q];
			const cplx u1 = cmulc(p[(size_t)(j + N) * Q], tw[j]);
			const cplx u2 = cmulc(p[(size_t)(j + 2 * N) * Q], tw[(2 * j) % P]);

			p[(size_t)j * Q] = cadd(y0, cadd(u1, u2));
			p[(size_t)(j + N) * Q] = cadd(y0, cadd(cmulc(u1, w3), cmulc(u2, w6)));
			p[(size_t)(j + 2 * N) * Q] = cadd(y0, cadd(cmulc(u1, w6), cmulc(u2, w3)));
		}

		MRLANG_SYNC();
	}
}

} // namespace mrlang_lines
