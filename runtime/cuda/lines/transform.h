/*
 * The transform of a tile of lines held in a block's shared memory: mrlang's
 * own, for even lengths m 2^k whose odd part m is one factor or a product of
 * two, each at most MRLANG_LINES_ODD (2^k, 3 2^k, 5 2^k, 25 2^k, 45 2^k, 87 2^k,
 * ...), read at run time, so a kernel is compiled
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

/* Each library keeps what its kernels share to itself: gcc makes a variable that is
 * static in an inline function one for all libraries of a process otherwise. */
#if defined(_WIN32) || defined(MRLANG_LINES_LTO)
#define MRLANG_LOCAL
#define MRLANG_SHARED
#else
#define MRLANG_LOCAL __attribute__((visibility("hidden")))
#define MRLANG_SHARED __attribute__((visibility("default")))	/* found in the runtime */
#endif

#ifdef __CUDACC__
#define MRLANG_DEVICE __device__ inline
#define MRLANG_BOTH __host__ __device__ inline
#define MRLANG_SYNC() __syncthreads()
/* One copy to a unit and not one to every kernel in it: the transform is
 * most of a kernel's code. */
#define MRLANG_ONCE static __device__ __noinline__
#else
#define MRLANG_ONCE inline
#define MRLANG_DEVICE inline
#define MRLANG_BOTH inline
#ifndef MRLANG_SYNC	/* the tests may run a block's threads as threads */
#define MRLANG_SYNC() ((void)0)
#endif
#endif

namespace mrlang_lines MRLANG_LOCAL {

/* On a card a complex number is one 64-bit word of memory, as CUDA's float2:
 * without the alignment the compiler moves its halves by two instructions,
 * each with an address of its own. */
#ifdef __CUDACC__
struct alignas(8) cplx { float x, y; };
#else
struct cplx { float x, y; };
#endif

MRLANG_DEVICE cplx cmul(cplx a, cplx b) { cplx c; c.x = a.x * b.x - a.y * b.y; c.y = a.x * b.y + a.y * b.x; return c; }
MRLANG_DEVICE cplx cmulc(cplx a, cplx b) { cplx c; c.x = a.x * b.x + a.y * b.y; c.y = a.y * b.x - a.x * b.y; return c; }	/* a conj(b) */
MRLANG_DEVICE cplx cscale(cplx a, float s) { a.x *= s; a.y *= s; return a; }
MRLANG_DEVICE cplx cadd(cplx a, cplx b) { a.x += b.x; a.y += b.y; return a; }
MRLANG_DEVICE cplx csub(cplx a, cplx b) { a.x -= b.x; a.y -= b.y; return a; }
MRLANG_DEVICE cplx czero(void) { cplx z; z.x = 0.f; z.y = 0.f; return z; }

/* The largest odd factor of a length: its part of the transform is done
 * directly, m values at a time, so it costs m multiply-adds a value.  An
 * odd part above MRLANG_LINES_ONCE is taken as two such stages where it is
 * a product (45 = 5 9: 14 multiplications, not 45).  Matrices that are not
 * cubes come at such lengths: 180, 216, 230. */
#ifndef MRLANG_LINES_ODD
#define MRLANG_LINES_ODD 31
#endif
#define MRLANG_LINES_ONCE 25

/* A length: P = odd << log2. */
struct Length {

	unsigned P;
	unsigned log2;
	unsigned odd;
	unsigned outer;	/* the odd part's first stage; odd / outer is the second, 1 if none */
	unsigned bare;	/* timing only: the passes without their transforms */
};

/* Whether a length is one the transform takes, and its parts. */
MRLANG_BOTH bool length_of(unsigned P, Length* l)
{
#ifdef MRLANG_LINES_LIBRARY
	/* The host with a library's transform: any length. */
	l->P = P;
	l->log2 = 0;
	l->odd = P;
	l->outer = P;
	l->bare = 0;
	return P >= 1;
#endif
	unsigned rest = P, log2 = 0;

	while ((rest > 1) && (0 == (rest & 1))) {

		rest >>= 1;
		log2++;
	}

	if (log2 < 1)
		return false;

	unsigned outer = (rest <= MRLANG_LINES_ONCE) ? rest : 0;

	/* The two factors nearest each other: the fewest multiplications. */
	for (unsigned a = 3; (0 == outer) && (a <= MRLANG_LINES_ODD); a += 2)
		if ((0 == rest % a) && (rest / a <= a))
			outer = a;

	if ((0 == outer) || (outer > MRLANG_LINES_ODD))
		return false;

	l->P = P;
	l->log2 = log2;
	l->odd = rest;
	l->outer = outer;
	l->bare = 0;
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

#if defined(MRLANG_LINES_DX) || defined(MRLANG_LINES_LIBRARY)
	return e;	/* cuFFTDx and the host's library leave the frequencies in their natural order */
#else
	/* Part r of the odd factor's m holds the frequencies m q + r, q
	 * bit-reversed; with two stages, part r of the first's holds a r' + r,
	 * r' the part of the second's. */
	const unsigned part = e / N, second = l.odd / l.outer;

	return l.odd * reversed(e % N, l.log2) + l.outer * (part % second) + part / second;
#endif
}

/* The place at which the forward transform leaves the frequency `k`: the
 * inverse of `order()`.  Passes along the innermost axis go through global
 * memory in ITS order and through the tile (shared memory, where order
 * costs nothing) in this one, so that the threads of a warp read and write
 * neighbours: one 128-byte line a warp, not a scattered element a thread. */
MRLANG_DEVICE unsigned spot(Length l, unsigned k)
{
#if defined(MRLANG_LINES_DX) || defined(MRLANG_LINES_LIBRARY)
	return k;
#else
	if (1 == l.odd)
		return reversed(k, l.log2);

	const unsigned r = k % l.odd, second = l.odd / l.outer;

	return ((r % l.outer) * second + r / l.outer) * (1u << l.log2) + reversed(k / l.odd, l.log2);
#endif
}

/* k = m * T + c, without a division where T is a power of two (the tiles
 * of 4, 8 and 16; the coefficients of a matrix may be any count). */
MRLANG_DEVICE unsigned log2_of(unsigned v)
{
#ifdef __CUDACC__
	return 31u - (unsigned)__clz((int)v);
#else
	return (unsigned)__builtin_ctz(v);
#endif
}

MRLANG_DEVICE void split(unsigned k, unsigned T, unsigned* c, unsigned* m)
{
	if (0 == (T & (T - 1))) {

		*c = k & (T - 1);
		*m = k >> log2_of(T);

	} else {

		*c = k % T;
		*m = k / T;
	}
}

/* (a - b) (-i) and (a - b) i, the quarter turns between two radix-2 steps. */
MRLANG_DEVICE cplx cdown(cplx a) { cplx c; c.x = a.y; c.y = -a.x; return c; }
MRLANG_DEVICE cplx cup(cplx a) { cplx c; c.x = -a.y; c.y = a.x; return c; }

/* Two radix-2 steps in one pass over the tile, through shared memory: the
 * butterflies over (i, i + h) with w_(2h)^pos and then those of half span
 * h / 2, on (i, i + h/2, i + h, i + 3h/2).  h is a power of two.
 *
 * `filled`: elements of a line from there on are zero and are not read (a
 * zero-filled line is loaded only as far as it is filled).  `wanted`: only
 * elements before it are written (a line cropped afterwards). */
struct shared4 {

	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned h, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned q = h / 2;
		const unsigned lq = log2_of(q);
		const unsigned step = P / (2 * h);
		const unsigned items = (P / 4) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, m;
			split(k, T, &c, &m);

			const unsigned group = m >> lq, pos = m & (q - 1);
			const unsigned i0 = group * 2 * h + pos;
			cplx* p = tile + c;
			const cplx x0 = (i0 < filled) ? p[(size_t)i0 * Q] : czero();
			const cplx x1 = (i0 + q < filled) ? p[(size_t)(i0 + q) * Q] : czero();
			const cplx x2 = (i0 + h < filled) ? p[(size_t)(i0 + h) * Q] : czero();
			const cplx x3 = (i0 + h + q < filled) ? p[(size_t)(i0 + h + q) * Q] : czero();
			const cplx w1 = tw[pos * step], w2 = tw[2 * pos * step];
			const cplx s0 = cadd(x0, x2), s1 = cadd(x1, x3);
			const cplx d0 = cmul(csub(x0, x2), w1), d1 = cmul(cdown(csub(x1, x3)), w1);

			p[(size_t)i0 * Q] = cadd(s0, s1);
			p[(size_t)(i0 + q) * Q] = cmul(csub(s0, s1), w2);
			p[(size_t)(i0 + h) * Q] = cadd(d0, d1);
			p[(size_t)(i0 + h + q) * Q] = cmul(csub(d0, d1), w2);
		}
	}

	/* h: half span of the second (longer) step undone; the first has h / 2. */
	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned h, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned q = h / 2;
		const unsigned lq = log2_of(q);
		const unsigned step = P / (2 * h);
		const unsigned items = (P / 4) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, m;
			split(k, T, &c, &m);

			const unsigned group = m >> lq, pos = m & (q - 1);
			const unsigned i0 = group * 2 * h + pos;

			if (i0 >= wanted)
				continue;

			cplx* p = tile + c;
			const cplx w1 = tw[pos * step], w2 = tw[2 * pos * step];
			const cplx y0 = p[(size_t)i0 * Q], y1 = cmulc(p[(size_t)(i0 + q) * Q], w2);
			const cplx y2 = p[(size_t)(i0 + h) * Q], y3 = cmulc(p[(size_t)(i0 + h + q) * Q], w2);
			const cplx s0 = cadd(y0, y1), s1 = csub(y0, y1);
			const cplx d0 = cmulc(cadd(y2, y3), w1), d1 = cup(cmulc(csub(y2, y3), w1));

			p[(size_t)i0 * Q] = cadd(s0, d0);

			if (i0 + q < wanted)
				p[(size_t)(i0 + q) * Q] = cadd(s1, d1);

			if (i0 + h < wanted)
				p[(size_t)(i0 + h) * Q] = csub(s0, d0);

			if (i0 + h + q < wanted)
				p[(size_t)(i0 + h + q) * Q] = csub(s1, d1);
		}
	}
};

/* The last S steps (half spans 2^(S-1) down to 1) on runs of 2^S
 * neighbours, each run in one thread's registers: read once, S steps
 * without a synchronisation, written once.  The same butterflies in the
 * same order as S steps through shared memory, so the frequencies come out
 * at the same places. */
template <unsigned S>
struct local {

	static constexpr unsigned run = 1u << S;

	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned items = (P >> S) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, g;
			split(k, T, &c, &g);

			const unsigned base = g << S;
			cplx* p = tile + c;
			cplx r[run];

			for (unsigned i = 0; i < run; i++)
				r[i] = (base + i < filled) ? p[(size_t)(base + i) * Q] : czero();

			for (unsigned h = run / 2; h >= 1; h /= 2) {

				const unsigned step = P / (2 * h);

				for (unsigned i0 = 0; i0 < run; i0 += 2 * h) {

					for (unsigned pos = 0; pos < h; pos++) {

						const cplx a = r[i0 + pos], b = r[i0 + pos + h];

						r[i0 + pos] = cadd(a, b);
						r[i0 + pos + h] = (0 == pos) ? csub(a, b) : cmul(csub(a, b), tw[pos * step]);
					}
				}
			}

			for (unsigned i = 0; i < run; i++)
				p[(size_t)(base + i) * Q] = r[i];
		}
	}

	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned items = (P >> S) * T;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, g;
			split(k, T, &c, &g);

			const unsigned base = g << S;
			cplx* p = tile + c;
			cplx r[run];

			for (unsigned i = 0; i < run; i++)
				r[i] = p[(size_t)(base + i) * Q];

			for (unsigned h = 1; h <= run / 2; h *= 2) {

				const unsigned step = P / (2 * h);

				for (unsigned i0 = 0; i0 < run; i0 += 2 * h) {

					for (unsigned pos = 0; pos < h; pos++) {

						const cplx a = r[i0 + pos];
						const cplx b = (0 == pos) ? r[i0 + pos + h] : cmulc(r[i0 + pos + h], tw[pos * step]);

						r[i0 + pos] = cadd(a, b);
						r[i0 + pos + h] = csub(a, b);
					}
				}
			}

			for (unsigned i = 0; i < run; i++)
				if (base + i < wanted)
					p[(size_t)(base + i) * Q] = r[i];
		}
	}
};

/* An odd factor's transform of the m values `a`, handed to `put(r, value)`.
 * Values t and m - t go in as their sum and difference, and frequencies r
 * and m - r come out of the same two real sums: a quarter of the arithmetic
 * of the plain matrix (as FFTW's dft/generic.c).  `tw[k * step]` is
 * exp(-2 pi i k / m); SIGN -1 is the forward transform.  M is the factor
 * where it is known (the values then stay in registers), 0 where not. */
template <int M, int SIGN>
struct odd {

	enum { ROOM = M ? M : MRLANG_LINES_ODD };

	template <class Put>
	MRLANG_DEVICE static void run(cplx (&a)[ROOM], unsigned factor, const cplx* tw, unsigned step, Put put)
	{
		const unsigned m = M ? M : factor, h = m / 2;
		cplx all = a[0];

		for (unsigned t = 1; t <= h; t++) {

			const cplx b = a[t], c = a[m - t];
			a[t] = cadd(b, c);
			a[m - t] = csub(b, c);
			all = cadd(all, a[t]);
		}

		put(0, all);

		for (unsigned r = 1; r <= h; r++) {

			cplx even = a[0], uneven = czero();

			for (unsigned t = 1, k = r; t <= h; t++) {

				const cplx w = tw[k * step];

				even.x += a[t].x * w.x;
				even.y += a[t].y * w.x;
				uneven.x += a[m - t].x * w.y;
				uneven.y += a[m - t].y * w.y;

				k += r;
				if (k >= m)
					k -= m;
			}

			/* even + i uneven, and even - i uneven at m - r */
			cplx one, two;
			one.x = even.x - uneven.y;
			one.y = even.y + uneven.x;
			two.x = even.x + uneven.y;
			two.y = even.y - uneven.x;

			put(r, (SIGN < 0) ? one : two);
			put(m - r, (SIGN < 0) ? two : one);
		}
	}
};

/* A stage of an odd factor m, on runs of L = m N values, done directly:
 * y_r[j] = (sum_s a_s w_m^(r s)) w_L^(r j), m sequences of an m-th of the
 * run, whose transforms are the frequencies m q + r. */
template <int M>
MRLANG_ONCE void odd_forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const unsigned m = M ? M : factor, N = L / m, step = P / L;

	for (unsigned k = tid; k < (P / m) * T; k += nthreads) {

		unsigned c, at;
		split(k, T, &c, &at);

		const unsigned j = at % N, base = (at / N) * L + j;
		cplx* p = tile + c;
		cplx a[odd<M, -1>::ROOM];

		for (unsigned t = 0; t < m; t++)
			a[t] = (base + t * N < filled) ? p[(size_t)(base + t * N) * Q] : czero();

		odd<M, -1>::run(a, m, tw, N * step, [=] (unsigned r, cplx v) {

			p[(size_t)(base + r * N) * Q] = (0 == r) ? v : cmul(v, tw[(r * j) * step]);
		});
	}
}

template <int M>
MRLANG_ONCE void odd_inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const unsigned m = M ? M : factor, N = L / m, step = P / L;

	for (unsigned k = tid; k < (P / m) * T; k += nthreads) {

		unsigned c, at;
		split(k, T, &c, &at);

		const unsigned j = at % N, base = (at / N) * L + j;
		cplx* p = tile + c;
		cplx u[odd<M, 1>::ROOM];

		u[0] = p[(size_t)base * Q];

		for (unsigned r = 1; r < m; r++)
			u[r] = cmulc(p[(size_t)(base + r * N) * Q], tw[(r * j) * step]);

		odd<M, 1>::run(u, m, tw, N * step, [=] (unsigned t, cplx v) {

			if (base + t * N < wanted)
				p[(size_t)(base + t * N) * Q] = v;
		});
	}
}

/* The factors that come up most have code of their own; more of them would
 * make every kernel larger. */
struct direct {

	template <class... Args>
	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned L, unsigned m, Args... args)
	{
		switch (m) {
		case 3: odd_forward<3>(tile, Q, T, P, L, m, args...); break;
		case 5: odd_forward<5>(tile, Q, T, P, L, m, args...); break;
		default: odd_forward<0>(tile, Q, T, P, L, m, args...);
		}
	}

	template <class... Args>
	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned L, unsigned m, Args... args)
	{
		switch (m) {
		case 3: odd_inverse<3>(tile, Q, T, P, L, m, args...); break;
		case 5: odd_inverse<5>(tile, Q, T, P, L, m, args...); break;
		default: odd_inverse<0>(tile, Q, T, P, L, m, args...);
		}
	}
};

/* How many of a power of two's steps are taken in registers: four (runs of
 * sixteen), or three where that leaves an even number for the passes of two
 * steps through shared memory; all of them for the shortest lengths. */
MRLANG_DEVICE unsigned local_steps(unsigned log2)
{
	return (log2 <= 4) ? log2 : ((0 == ((log2 - 4) & 1)) ? 4 : 3);
}

/* The tile: element j of line c at tile[j * Q + c], T lines; `tw` holds
 * exp(-2 pi i k / P) for k < P.  One call does thread `tid`'s share of
 * `nthreads` of every stage, with a synchronisation after each.
 *
 * Forward: only the first `filled` elements of a line need be in the tile,
 * the rest count as zero.  Inverse: only the first `wanted` are sure to be
 * right afterwards. */
MRLANG_ONCE void forward(cplx* tile, unsigned Q, unsigned T, Length l, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	unsigned N = P;

	if (l.bare) {	/* timing only: the traffic of a pass without its transform */

		for (unsigned k = tid; k < (P - filled) * T; k += nthreads)
			tile[(size_t)(filled + k / T) * Q + k % T] = czero();

		MRLANG_SYNC();
		return;
	}

	if (l.odd > 1) {

		direct::forward(tile, Q, T, P, P, l.outer, tw, filled, tid, nthreads);
		N = P / l.odd;

		if (l.outer != l.odd) {

			MRLANG_SYNC();
			direct::forward(tile, Q, T, P, P / l.outer, l.odd / l.outer, tw, P, tid, nthreads);
		}

		MRLANG_SYNC();
		filled = P;
	}

	const unsigned S = local_steps(l.log2);

	for (unsigned h = N / 2; h >= (1u << S); h /= 4) {

		shared4::forward(tile, Q, T, P, h, tw, filled, tid, nthreads);
		MRLANG_SYNC();
		filled = P;
	}

	switch (S) {

	case 1: local<1>::forward(tile, Q, T, P, tw, filled, tid, nthreads); break;
	case 2: local<2>::forward(tile, Q, T, P, tw, filled, tid, nthreads); break;
	case 3: local<3>::forward(tile, Q, T, P, tw, filled, tid, nthreads); break;
	default: local<4>::forward(tile, Q, T, P, tw, filled, tid, nthreads); break;
	}

	MRLANG_SYNC();
}

MRLANG_ONCE void inverse(cplx* tile, unsigned Q, unsigned T, Length l, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const unsigned N = P / l.odd;

	if (l.bare)
		return;

	/* The forward stages undone in reverse. */
	const unsigned S = local_steps(l.log2);
	const unsigned top = 1u << (S + 1);	/* the first pass through shared memory */
	const bool more = (top <= N / 2) || (l.odd > 1);

	switch (S) {

	case 1: local<1>::inverse(tile, Q, T, P, tw, more ? P : wanted, tid, nthreads); break;
	case 2: local<2>::inverse(tile, Q, T, P, tw, more ? P : wanted, tid, nthreads); break;
	case 3: local<3>::inverse(tile, Q, T, P, tw, more ? P : wanted, tid, nthreads); break;
	default: local<4>::inverse(tile, Q, T, P, tw, more ? P : wanted, tid, nthreads); break;
	}

	MRLANG_SYNC();

	for (unsigned h = top; h <= N / 2; h *= 4) {

		const bool last = (4 * h > N / 2) && (1 == l.odd);

		shared4::inverse(tile, Q, T, P, h, tw, last ? wanted : P, tid, nthreads);
		MRLANG_SYNC();
	}

	if (l.odd > 1) {

		if (l.outer != l.odd) {

			direct::inverse(tile, Q, T, P, P / l.outer, l.odd / l.outer, tw, P, tid, nthreads);
			MRLANG_SYNC();
		}

		direct::inverse(tile, Q, T, P, P, l.outer, tw, wanted, tid, nthreads);
		MRLANG_SYNC();
	}
}

} // namespace mrlang_lines
