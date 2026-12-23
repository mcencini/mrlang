/*
 * The transform of a tile of lines held in a block's shared memory: mrlang's
 * own, for lengths m 2^k with m odd and at most MRLANG_LINES_ODD (2^k, 3 2^k,
 * 5 2^k, 9 2^k, 15 2^k, 25 2^k, ...) read at run time, so a kernel is compiled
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

/* The largest odd factor of a length: its part of the transform is done
 * directly, m values at a time, so it costs m multiplications a value. */
#ifndef MRLANG_LINES_ODD
#define MRLANG_LINES_ODD 25
#endif

/* A length: P = odd << log2. */
struct Length {

	unsigned P;
	unsigned log2;
	unsigned odd;
};

/* Whether a length is one the transform takes, and its parts. */
MRLANG_BOTH bool length_of(unsigned P, Length* l)
{
	unsigned rest = P, log2 = 0;

	while ((rest > 1) && (0 == (rest & 1))) {

		rest >>= 1;
		log2++;
	}

	if ((rest > MRLANG_LINES_ODD) || (log2 < 2))
		return false;

	l->P = P;
	l->log2 = log2;
	l->odd = rest;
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

	/* Part r of the odd factor's m holds the frequencies m q + r, q
	 * bit-reversed. */
	return l.odd * reversed(e % N, l.log2) + e / N;
}

/* One stage over the whole tile, by its radix.  `h` is the half span of the
 * stage's first radix-2 step: stage<2> is the butterfly over (i, i + h) with
 * w_(2h)^pos; stage<4> is that one and the next (half span h / 2) in a
 * single pass over (i, i + h/2, i + h, i + 3h/2), the same arithmetic in the
 * same order, so the frequencies come out where the radix-2 stages put them. */
template <unsigned Radix> struct stage;

template <> struct stage<2> {

	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned h, const cplx* tw, unsigned tid, unsigned nthreads)
	{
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
	}

	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned h, const cplx* tw, unsigned tid, unsigned nthreads)
	{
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
	}
};

/* (a - b) (-i) and (a - b) i, the quarter turns between the two steps. */
MRLANG_DEVICE cplx cdown(cplx a) { cplx c; c.x = a.y; c.y = -a.x; return c; }
MRLANG_DEVICE cplx cup(cplx a) { cplx c; c.x = -a.y; c.y = a.x; return c; }

template <> struct stage<4> {

	/* h: half span of the first step (>= 2); quarter = h / 2. */
	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned h, const cplx* tw, unsigned tid, unsigned nthreads)
	{
		const unsigned q = h / 2;
		const unsigned step = P / (2 * h);
		const unsigned items = (P / 4) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			const unsigned c = k % T, m = k / T;
			const unsigned group = m / q, pos = m % q;
			const size_t i0 = (size_t)group * 2 * h + pos;
			cplx* p = tile + c;
			const cplx x0 = p[i0 * Q], x1 = p[(i0 + q) * Q], x2 = p[(i0 + h) * Q], x3 = p[(i0 + h + q) * Q];
			const cplx w1 = tw[pos * step], w2 = tw[2 * pos * step];
			const cplx s0 = cadd(x0, x2), s1 = cadd(x1, x3);
			const cplx d0 = cmul(csub(x0, x2), w1), d1 = cmul(cdown(csub(x1, x3)), w1);

			p[i0 * Q] = cadd(s0, s1);
			p[(i0 + q) * Q] = cmul(csub(s0, s1), w2);
			p[(i0 + h) * Q] = cadd(d0, d1);
			p[(i0 + h + q) * Q] = cmul(csub(d0, d1), w2);
		}
	}

	/* h: half span of the second (longer) step undone; the first has h / 2. */
	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned h, const cplx* tw, unsigned tid, unsigned nthreads)
	{
		const unsigned q = h / 2;
		const unsigned step = P / (2 * h);
		const unsigned items = (P / 4) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			const unsigned c = k % T, m = k / T;
			const unsigned group = m / q, pos = m % q;
			const size_t i0 = (size_t)group * 2 * h + pos;
			cplx* p = tile + c;
			const cplx w1 = tw[pos * step], w2 = tw[2 * pos * step];
			const cplx y0 = p[i0 * Q], y1 = cmulc(p[(i0 + q) * Q], w2);
			const cplx y2 = p[(i0 + h) * Q], y3 = cmulc(p[(i0 + h + q) * Q], w2);
			const cplx s0 = cadd(y0, y1), s1 = csub(y0, y1);
			const cplx d0 = cmulc(cadd(y2, y3), w1), d1 = cup(cmulc(csub(y2, y3), w1));

			p[i0 * Q] = cadd(s0, d0);
			p[(i0 + q) * Q] = cadd(s1, d1);
			p[(i0 + h) * Q] = csub(s0, d0);
			p[(i0 + h + q) * Q] = csub(s1, d1);
		}
	}
};

/* The tile: element j of line c at tile[j * Q + c], T lines; `tw` holds
 * exp(-2 pi i k / P) for k < P.  One call does thread `tid`'s share of
 * `nthreads` of every stage, with a synchronisation after each. */
MRLANG_DEVICE void forward(cplx* tile, unsigned Q, unsigned T, Length l, const cplx* tw, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	unsigned N = P;

	if (l.odd > 1) {

		const unsigned m = l.odd;

		N = P / m;

		/* y_r[j] = (sum_s a_s w_m^(r s)) w^(r j): m sequences of an m-th
		 * of the length, whose transforms are the frequencies m q + r. */
		for (unsigned k = tid; k < N * T; k += nthreads) {

			const unsigned c = k % T, j = k / T;
			cplx* p = tile + c;
			cplx a[MRLANG_LINES_ODD];

			for (unsigned t = 0; t < m; t++)
				a[t] = p[(size_t)(j + t * N) * Q];

			for (unsigned r = 0; r < m; r++) {

				cplx sum = a[0];

				for (unsigned t = 1; t < m; t++)
					sum = cadd(sum, cmul(a[t], tw[((r * t) % m) * N]));

				p[(size_t)(j + r * N) * Q] = (0 == r) ? sum : cmul(sum, tw[(r * j) % P]);
			}
		}

		MRLANG_SYNC();
	}

	/* Radix 4 while two stages are left, then one of radix 2 if the count
	 * is odd: half the synchronisations and half the passes over the tile. */
	unsigned h = N / 2;

	for (; h >= 2; h /= 4) {

		stage<4>::forward(tile, Q, T, P, h, tw, tid, nthreads);
		MRLANG_SYNC();
	}

	if (1 == h) {

		stage<2>::forward(tile, Q, T, P, h, tw, tid, nthreads);
		MRLANG_SYNC();
	}
}

MRLANG_DEVICE void inverse(cplx* tile, unsigned Q, unsigned T, Length l, const cplx* tw, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const unsigned N = P / l.odd;

	/* The forward stages undone in reverse: the radix-2 one first where
	 * the count is odd, then radix 4 from the shortest span up. */
	unsigned h = 1;

	if (l.log2 & 1) {

		stage<2>::inverse(tile, Q, T, P, h, tw, tid, nthreads);
		MRLANG_SYNC();
		h = 4;

	} else {

		h = 2;
	}

	for (; h <= N / 2; h *= 4) {

		stage<4>::inverse(tile, Q, T, P, h, tw, tid, nthreads);
		MRLANG_SYNC();
	}

	if (l.odd > 1) {

		const unsigned m = l.odd;

		for (unsigned k = tid; k < N * T; k += nthreads) {

			const unsigned c = k % T, j = k / T;
			cplx* p = tile + c;
			cplx u[MRLANG_LINES_ODD];

			u[0] = p[(size_t)j * Q];

			for (unsigned r = 1; r < m; r++)
				u[r] = cmulc(p[(size_t)(j + r * N) * Q], tw[(r * j) % P]);

			for (unsigned t = 0; t < m; t++) {

				cplx sum = u[0];

				for (unsigned r = 1; r < m; r++)
					sum = cadd(sum, cmulc(u[r], tw[((r * t) % m) * N]));

				p[(size_t)(j + t * N) * Q] = sum;
			}
		}

		MRLANG_SYNC();
	}
}

} // namespace mrlang_lines
