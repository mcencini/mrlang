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

#include <type_traits>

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

/* A loop of constant count, unrolled on the card. */
#ifdef __CUDACC__
#define MRLANG_UNROLL _Pragma("unroll")
#else
#define MRLANG_UNROLL
#endif

namespace mrlang_lines {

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

/* A card gives every thread of a kernel the registers of its hungriest stage,
 * and holds fewer threads the more they are.  So the lengths that come up most,
 * powers of two times 3, 5, 7 or two of these, have kernels of their own
 * (`Light`), without the stage for any factor up to 31, which `Heavy` has for
 * all the others.  `Length` alone is every length in one kernel. */
struct Light : Length {};
struct Heavy : Length {};

MRLANG_BOTH bool is_light(const Length& l)
{
	const unsigned second = l.odd / l.outer;

	return (l.outer <= 7) && (second <= 7);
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

/* v exp(SIGN 2 pi i k / 16), k < 8: the turns inside a butterfly of up to
 * sixteen.  They are numbers in the code; k is known once the loops around
 * it are unrolled. */
template <int SIGN>
MRLANG_DEVICE cplx turned(cplx v, unsigned k)
{
	const float c = 0.92387953251128675613f, s = 0.38268343236508977173f, r = 0.70710678118654752440f;
	cplx o;

	switch (k) {
	case 0: return v;
	case 1: o.x = c * v.x - SIGN * s * v.y; o.y = c * v.y + SIGN * s * v.x; return o;
	case 2: o.x = r * (v.x - SIGN * v.y); o.y = r * (v.y + SIGN * v.x); return o;
	case 3: o.x = s * v.x - SIGN * c * v.y; o.y = s * v.y + SIGN * c * v.x; return o;
	case 4: o.x = -SIGN * v.y; o.y = SIGN * v.x; return o;
	case 5: o.x = -s * v.x - SIGN * c * v.y; o.y = -s * v.y + SIGN * c * v.x; return o;
	case 6: o.x = -r * (v.x + SIGN * v.y); o.y = r * (SIGN * v.x - v.y); return o;
	default: o.x = -c * v.x - SIGN * s * v.y; o.y = -c * v.y + SIGN * s * v.x; return o;
	}
}

/* The transform of 2^S values in a thread's registers, S <= 4: natural order
 * in and bit-reversed out, or the reverse of that. */
template <unsigned S>
struct butterfly {

	static constexpr unsigned run = 1u << S;

	template <unsigned H>
	MRLANG_DEVICE static void down(cplx (&r)[run])
	{
		MRLANG_UNROLL
		for (unsigned i = 0; i < run / 2; i++) {

			const unsigned pos = i % H, at = (i / H) * 2 * H + pos;
			const cplx a = r[at], b = r[at + H];

			r[at] = cadd(a, b);
			r[at + H] = turned<-1>(csub(a, b), pos * (8 / H));
		}

		if constexpr (H > 1)
			down<H / 2>(r);
	}

	template <unsigned H>
	MRLANG_DEVICE static void up(cplx (&r)[run])
	{
		if constexpr (H > 1)
			up<H / 2>(r);

		MRLANG_UNROLL
		for (unsigned i = 0; i < run / 2; i++) {

			const unsigned pos = i % H, at = (i / H) * 2 * H + pos;
			const cplx a = r[at], b = turned<1>(r[at + H], pos * (8 / H));

			r[at] = cadd(a, b);
			r[at + H] = csub(a, b);
		}
	}

	MRLANG_DEVICE static void forward(cplx (&r)[run]) { down<run / 2>(r); }
	MRLANG_DEVICE static void inverse(cplx (&r)[run]) { up<run / 2>(r); }

	/* w^k for the frequency k that place i of the run holds: w, w^2, w^4 and
	 * w^8 are read, the others are products of at most four of them. */
	MRLANG_DEVICE static void powers(cplx (&w)[run], const cplx* tw, unsigned step)
	{
		w[0].x = 1.f;
		w[0].y = 0.f;

		/* bit b of the place is bit S - 1 - b of the frequency */
		MRLANG_UNROLL
		for (unsigned b = 0; b < S; b++) {

			const unsigned one = 1u << b;

			w[one] = tw[(size_t)step << (S - 1 - b)];

			MRLANG_UNROLL
			for (unsigned i = 1; i < one; i++)
				w[one + i] = cmul(w[one], w[i]);
		}
	}
};

/* k = c * n + m: neighbouring threads along a line, not across lines. */
MRLANG_DEVICE void split_rows(unsigned k, unsigned n, unsigned* c, unsigned* m)
{
	*c = k / n;
	*m = k - *c * n;
}

/* The tile as an end of a stage. */
struct Tile {

	static constexpr bool rows_first = false;

	cplx* tile;
	unsigned Q;

	MRLANG_DEVICE cplx get(unsigned c, unsigned e) const { return tile[(size_t)e * Q + c]; }
	MRLANG_DEVICE void set(unsigned c, unsigned e, cplx v) const { tile[(size_t)e * Q + c] = v; }
};

/* S radix-2 steps in one pass over the tile: each thread takes runs of 2^S
 * values that lie q apart in a part of L = 2^S q, all in registers.  For the
 * last pass q is 1 and nothing is multiplied afterwards.  The order the
 * frequencies come out in is that of the steps one by one, whichever way
 * they are grouped.
 *
 * `filled`: elements of a line from there on are zero and are not read (a
 * zero-filled line is loaded only as far as it is filled).  `wanted`: only
 * elements before it are written (a line cropped afterwards). */
template <unsigned S>
struct steps {

	static constexpr unsigned run = 1u << S;

	/* `from.get(c, e)` and `to.set(c, e, v)`: element e of line c, in the tile
	 * or anywhere else. */
	template <class From, class To>
	MRLANG_DEVICE static void forward_through(const From& from, const To& to, unsigned T, unsigned P, unsigned lq, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned items = (P >> S) * T, q = 1u << lq;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, m;
			From::rows_first ? split_rows(k, P >> S, &c, &m) : split(k, T, &c, &m);

			const unsigned pos = m & (q - 1);
			const unsigned base = ((m >> lq) << (S + lq)) + pos;
			cplx r[run];

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = (base + (i << lq) < filled) ? from.get(c, base + (i << lq)) : czero();

			butterfly<S>::forward(r);

			if (0 != pos) {

				cplx w[run];
				butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = cmul(r[i], w[i]);
			}

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				to.set(c, base + (i << lq), r[i]);
		}
	}

	template <class From, class To>
	MRLANG_DEVICE static void inverse_through(const From& from, const To& to, unsigned T, unsigned P, unsigned lq, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned items = (P >> S) * T, q = 1u << lq;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, m;
			To::rows_first ? split_rows(k, P >> S, &c, &m) : split(k, T, &c, &m);

			const unsigned pos = m & (q - 1);
			const unsigned base = ((m >> lq) << (S + lq)) + pos;

			if (base >= wanted)
				continue;

			cplx r[run];

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = from.get(c, base + (i << lq));

			if (0 != pos) {

				cplx w[run];
				butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = cmulc(r[i], w[i]);
			}

			butterfly<S>::inverse(r);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				if (base + (i << lq) < wanted)
					to.set(c, base + (i << lq), r[i]);
		}
	}

	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned lq, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const Tile t = { tile, Q };
		forward_through(t, t, T, P, lq, tw, filled, tid, nthreads);
	}

	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned lq, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const Tile t = { tile, Q };
		inverse_through(t, t, T, P, lq, tw, wanted, tid, nthreads);
	}
};

/* The passes a power of two is taken in: as few as there are with sixteen
 * values to a thread at most, the shorter ones first (8 8 for 64, 8 16 for
 * 128, 16 16 for 256, 8 8 8 for 512). */
struct Passes {

	unsigned count, least, longer;	/* `longer` of them have a step more */

	/* Steps of the i-th pass, the forward transform's first being 0. */
	MRLANG_DEVICE unsigned steps(unsigned i) const { return least + ((i + longer >= count) ? 1 : 0); }
};

MRLANG_DEVICE Passes passes_of(unsigned log2)
{
	Passes p;

	p.count = (log2 + 3) / 4;
	p.least = log2 / p.count;
	p.longer = log2 % p.count;
	return p;
}

/* A stage of an odd factor m, on runs of L = m N values, done directly:
 * y_r[j] = (sum_s a_s w_m^(r s)) w_L^(r j), m sequences of an m-th of the
 * run, whose transforms are the frequencies m q + r.
 *
 * Values t and m - t go in as their sum and difference, and frequencies r
 * and m - r come out of the same two real sums: a quarter of the arithmetic
 * of the plain matrix (as FFTW's dft/generic.c).  All of them stay in a
 * thread's registers, whatever m is: the loops over t are written out up to
 * the largest factor and left at m / 2, so that no register is asked for by
 * a number known only at run time, which would put the values into the
 * card's memory.  M is the factor where it is known, 0 where not. */
template <int M, int SIGN>
struct odd {

	enum { HALF = (M ? M : MRLANG_LINES_ODD) / 2 };

	/* `take(t)` gives value t, `put(r, v)` takes frequency r; `tw[k * step]`
	 * is exp(-2 pi i k / m).  SIGN -1 is the forward transform. */
	template <class Take, class Put>
	MRLANG_DEVICE static void run(unsigned factor, const cplx* tw, unsigned step, Take take, Put put)
	{
		const unsigned m = M ? M : factor, h = m / 2;
		const cplx first = take(0);
		cplx even[HALF], uneven[HALF], all = first;

		MRLANG_UNROLL
		for (unsigned t = 0; t < HALF; t++) {

			if (!M && (t >= h))
				break;

			const cplx b = take(t + 1), c = take(m - 1 - t);

			even[t] = cadd(b, c);
			uneven[t] = csub(b, c);
			all = cadd(all, even[t]);
		}

		put(0, all);

		for (unsigned r = 1; r <= h; r++) {

			cplx e = first, u = czero();
			unsigned k = r;

			MRLANG_UNROLL
			for (unsigned t = 0; t < HALF; t++) {

				if (!M && (t >= h))
					break;

				const cplx w = tw[k * step];

				e.x += even[t].x * w.x;
				e.y += even[t].y * w.x;
				u.x += uneven[t].x * w.y;
				u.y += uneven[t].y * w.y;

				k += r;
				if (k >= m)
					k -= m;
			}

			/* e + i u, and e - i u at m - r */
			cplx one, two;
			one.x = e.x - u.y;
			one.y = e.y + u.x;
			two.x = e.x + u.y;
			two.y = e.y - u.x;

			put(r, (SIGN < 0) ? one : two);
			put(m - r, (SIGN < 0) ? two : one);
		}
	}
};

template <int M, class From, class To>
MRLANG_DEVICE void odd_forward_through(const From& from, const To& to, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const unsigned m = M ? M : factor, N = L / m, step = P / L;

	for (unsigned k = tid; k < (P / m) * T; k += nthreads) {

		unsigned c, at;
		From::rows_first ? split_rows(k, P / m, &c, &at) : split(k, T, &c, &at);

		const unsigned j = at % N, base = (at / N) * L + j;

		odd<M, -1>::run(m, tw, N * step, [&] (unsigned t) {

			return (base + t * N < filled) ? from.get(c, base + t * N) : czero();

		}, [&] (unsigned r, cplx v) {

			to.set(c, base + r * N, (0 == r) ? v : cmul(v, tw[(r * j) * step]));
		});
	}
}

template <int M, class From, class To>
MRLANG_DEVICE void odd_inverse_through(const From& from, const To& to, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const unsigned m = M ? M : factor, N = L / m, step = P / L;

	for (unsigned k = tid; k < (P / m) * T; k += nthreads) {

		unsigned c, at;
		To::rows_first ? split_rows(k, P / m, &c, &at) : split(k, T, &c, &at);

		const unsigned j = at % N, base = (at / N) * L + j;

		odd<M, 1>::run(m, tw, N * step, [&] (unsigned r) {

			const cplx v = from.get(c, base + r * N);

			return (0 == r) ? v : cmulc(v, tw[(r * j) * step]);

		}, [&] (unsigned t, cplx v) {

			if (base + t * N < wanted)
				to.set(c, base + t * N, v);
		});
	}
}

template <int M>
MRLANG_ONCE void odd_forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const Tile t = { tile, Q };
	odd_forward_through<M>(t, t, T, P, L, factor, tw, filled, tid, nthreads);
}

template <int M>
MRLANG_ONCE void odd_inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const Tile t = { tile, Q };
	odd_inverse_through<M>(t, t, T, P, L, factor, tw, wanted, tid, nthreads);
}

/* The factors that come up most have code of their own; more of them would
 * make every kernel larger. */
template <class L>
struct direct {

	static constexpr bool light = std::is_same<L, Light>::value, heavy = std::is_same<L, Heavy>::value;

	template <class... Args>
	MRLANG_DEVICE static void forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned len, unsigned m, Args... args)
	{
		if constexpr (!heavy) {

			if (3 == m)
				return odd_forward<3>(tile, Q, T, P, len, m, args...);

			if (5 == m)
				return odd_forward<5>(tile, Q, T, P, len, m, args...);
		}

		odd_forward<light ? 7 : 0>(tile, Q, T, P, len, m, args...);
	}

	template <class... Args>
	MRLANG_DEVICE static void inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned len, unsigned m, Args... args)
	{
		if constexpr (!heavy) {

			if (3 == m)
				return odd_inverse<3>(tile, Q, T, P, len, m, args...);

			if (5 == m)
				return odd_inverse<5>(tile, Q, T, P, len, m, args...);
		}

		odd_inverse<light ? 7 : 0>(tile, Q, T, P, len, m, args...);
	}
};

/* The part of a transform that a power of two is: every run of 2^log2 values
 * by itself, each pass with a synchronisation after it. */
MRLANG_DEVICE void power_forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned log2, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const Passes passes = passes_of(log2);
	unsigned left = log2;	/* steps still to take */

	for (unsigned i = 0; i < passes.count; i++) {

		const unsigned S = passes.steps(i);

		left -= S;

		switch (S) {

		case 1: steps<1>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		case 2: steps<2>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		case 3: steps<3>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		default: steps<4>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		}

		MRLANG_SYNC();
		filled = P;
	}
}

MRLANG_DEVICE void power_inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned log2, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const Passes passes = passes_of(log2);
	unsigned done = 0;	/* steps undone */

	for (unsigned i = passes.count; i-- > 0; ) {

		const unsigned S = passes.steps(i);
		const unsigned written = (0 == i) ? wanted : P;

		switch (S) {

		case 1: steps<1>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		case 2: steps<2>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		case 3: steps<3>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		default: steps<4>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		}

		MRLANG_SYNC();
		done += S;
	}
}

/* The tile: element j of line c at tile[j * Q + c], T lines; `tw` holds
 * exp(-2 pi i k / P) for k < P.  One call does thread `tid`'s share of
 * `nthreads` of every stage, with a synchronisation after each.
 *
 * Forward: only the first `filled` elements of a line need be in the tile,
 * the rest count as zero.  Inverse: only the first `wanted` are sure to be
 * right afterwards. */
template <class L>
MRLANG_ONCE void forward(cplx* tile, unsigned Q, unsigned T, L l, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;

	if (l.bare) {	/* timing only: the traffic of a pass without its transform */

		for (unsigned k = tid; k < (P - filled) * T; k += nthreads)
			tile[(size_t)(filled + k / T) * Q + k % T] = czero();

		MRLANG_SYNC();
		return;
	}

	if (l.odd > 1) {

		direct<L>::forward(tile, Q, T, P, P, l.outer, tw, filled, tid, nthreads);

		if (l.outer != l.odd) {

			MRLANG_SYNC();
			direct<L>::forward(tile, Q, T, P, P / l.outer, l.odd / l.outer, tw, P, tid, nthreads);
		}

		MRLANG_SYNC();
		filled = P;
	}

	power_forward(tile, Q, T, P, l.log2, tw, filled, tid, nthreads);
}

template <class L>
MRLANG_ONCE void inverse(cplx* tile, unsigned Q, unsigned T, L l, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;

	if (l.bare)
		return;

	/* The forward passes undone in reverse. */
	power_inverse(tile, Q, T, P, l.log2, tw, (1 == l.odd) ? wanted : P, tid, nthreads);

	if (l.odd > 1) {

		if (l.outer != l.odd) {

			direct<L>::inverse(tile, Q, T, P, P / l.outer, l.odd / l.outer, tw, P, tid, nthreads);
			MRLANG_SYNC();
		}

		direct<L>::inverse(tile, Q, T, P, P, l.outer, tw, wanted, tid, nthreads);
		MRLANG_SYNC();
	}
}

#ifdef MRLANG_STRAIGHT	/* on trial: 2.6 times the code (docs/design/fitting-the-processor.md) */

/* exp(-2 pi i k / (m 2^S)) for m of 3 and 5, as numbers in the code. */
template <int M, unsigned S>
MRLANG_DEVICE cplx inner_turn(unsigned k)
{
	const float c24[24] = { 1.f, 0.96592582628906828675f, 0.86602540378443864676f, 0.70710678118654752440f, 0.5f, 0.25881904510252076235f, 0.f, -0.25881904510252076235f, -0.5f, -0.70710678118654752440f, -0.86602540378443864676f, -0.96592582628906828675f, -1.f, -0.96592582628906828675f, -0.86602540378443864676f, -0.70710678118654752440f, -0.5f, -0.25881904510252076235f, 0.f, 0.25881904510252076235f, 0.5f, 0.70710678118654752440f, 0.86602540378443864676f, 0.96592582628906828675f };
	const float c20[20] = { 1.f, 0.95105651629515357212f, 0.80901699437494742410f, 0.58778525229247312917f, 0.30901699437494742410f, 0.f, -0.30901699437494742410f, -0.58778525229247312917f, -0.80901699437494742410f, -0.95105651629515357212f, -1.f, -0.95105651629515357212f, -0.80901699437494742410f, -0.58778525229247312917f, -0.30901699437494742410f, 0.f, 0.30901699437494742410f, 0.58778525229247312917f, 0.80901699437494742410f, 0.95105651629515357212f };
	const unsigned n = (3 == M) ? 24 : 20;
	const float* c = (3 == M) ? c24 : c20;
	const unsigned at = (k % (M << S)) * (n / (M << S));
	cplx w;

	w.x = c[at];
	w.y = c[(at + n / 4) % n];	/* -sin a = cos(a + pi / 2) */
	return w;
}

/* The stage of an odd factor and the first S steps of the power of two in one
 * pass: m 2^S values to a thread, 192 = 12 16, 384 = 24 16, 320 = 20 16.  Value
 * (t, u) lies at (t 2^S + u) q, and the frequency r + m i goes to part r, place
 * i bit-reversed: where the two passes one after the other would leave it. */
template <int M, unsigned S>
struct joined {

	static constexpr unsigned R = 1u << S;
	static constexpr unsigned run = M * R;

	MRLANG_DEVICE static unsigned frequency(unsigned at)
	{
		unsigned r = 0;

		MRLANG_UNROLL
		for (unsigned b = 0; b < S; b++)
			r |= ((at >> b) & 1u) << (S - 1 - b);

		return at / R + M * r;
	}

	/* w^f for the frequencies at their places. */
	MRLANG_DEVICE static void powers(cplx (&w)[run], const cplx* tw, unsigned step)
	{
		cplx v[run];

		v[0].x = 1.f;
		v[0].y = 0.f;

		MRLANG_UNROLL
		for (unsigned f = 1; f < run; f++) {

			const unsigned high = (f >= 16) ? 16 : (f >= 8) ? 8 : (f >= 4) ? 4 : (f >= 2) ? 2 : 1;

			v[f] = (f == high) ? tw[(size_t)f * step] : cmul(v[high], v[f - high]);
		}

		MRLANG_UNROLL
		for (unsigned at = 0; at < run; at++)
			w[at] = v[frequency(at)];
	}

	/* The matrix of the odd factor on the values a, stride 1. */
	template <int SIGN>
	MRLANG_DEVICE static void small(cplx (&a)[M])
	{
		cplx sum = a[0], even[M / 2 + 1], uneven[M / 2 + 1];

		MRLANG_UNROLL
		for (unsigned t = 1; t <= M / 2; t++) {

			even[t] = cadd(a[t], a[M - t]);
			uneven[t] = csub(a[t], a[M - t]);
			sum = cadd(sum, even[t]);
		}

		const cplx first = a[0];

		a[0] = sum;

		MRLANG_UNROLL
		for (unsigned r = 1; r <= M / 2; r++) {

			cplx e = first, o = czero();

			MRLANG_UNROLL
			for (unsigned t = 1; t <= M / 2; t++) {

				const cplx w = inner_turn<M, 0>(r * t);

				e.x += even[t].x * w.x;
				e.y += even[t].y * w.x;
				o.x += uneven[t].x * w.y;
				o.y += uneven[t].y * w.y;
			}

			cplx one, two;
			one.x = e.x - o.y;
			one.y = e.y + o.x;
			two.x = e.x + o.y;
			two.y = e.y - o.x;

			a[r] = (SIGN < 0) ? one : two;
			a[M - r] = (SIGN < 0) ? two : one;
		}
	}

	template <class From, class To>
	MRLANG_DEVICE static void forward_through(const From& from, const To& to, unsigned T, unsigned P, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned q = P / run;

		for (unsigned k = tid; k < q * T; k += nthreads) {

			unsigned c, pos;
			From::rows_first ? split_rows(k, q, &c, &pos) : split(k, T, &c, &pos);

			cplx v[run];

			MRLANG_UNROLL
			for (unsigned u = 0; u < R; u++) {

				cplx a[M];

				MRLANG_UNROLL
				for (unsigned t = 0; t < M; t++) {

					const unsigned at = pos + (t * R + u) * q;
					a[t] = (at < filled) ? from.get(c, at) : czero();
				}

				small<-1>(a);

				MRLANG_UNROLL
				for (unsigned r = 0; r < M; r++)
					v[r * R + u] = (0 == r * u) ? a[r] : cmul(a[r], inner_turn<M, S>(r * u));
			}

			MRLANG_UNROLL
			for (unsigned r = 0; r < M; r++) {

				cplx b[R];

				MRLANG_UNROLL
				for (unsigned u = 0; u < R; u++)
					b[u] = v[r * R + u];

				butterfly<S>::forward(b);

				MRLANG_UNROLL
				for (unsigned u = 0; u < R; u++)
					v[r * R + u] = b[u];
			}

			if (0 != pos) {

				cplx w[run];
				powers(w, tw, pos);

				MRLANG_UNROLL
				for (unsigned at = 1; at < run; at++)
					v[at] = cmul(v[at], w[at]);
			}

			MRLANG_UNROLL
			for (unsigned at = 0; at < run; at++)
				to.set(c, pos + at * q, v[at]);
		}
	}

	template <class From, class To>
	MRLANG_DEVICE static void inverse_through(const From& from, const To& to, unsigned T, unsigned P, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned q = P / run;

		for (unsigned k = tid; k < q * T; k += nthreads) {

			unsigned c, pos;
			To::rows_first ? split_rows(k, q, &c, &pos) : split(k, T, &c, &pos);

			if (pos >= wanted)
				continue;

			cplx v[run];

			MRLANG_UNROLL
			for (unsigned at = 0; at < run; at++)
				v[at] = from.get(c, pos + at * q);

			if (0 != pos) {

				cplx w[run];
				powers(w, tw, pos);

				MRLANG_UNROLL
				for (unsigned at = 1; at < run; at++)
					v[at] = cmulc(v[at], w[at]);
			}

			MRLANG_UNROLL
			for (unsigned r = 0; r < M; r++) {

				cplx b[R];

				MRLANG_UNROLL
				for (unsigned u = 0; u < R; u++)
					b[u] = v[r * R + u];

				butterfly<S>::inverse(b);

				MRLANG_UNROLL
				for (unsigned u = 0; u < R; u++)
					v[r * R + u] = b[u];
			}

			MRLANG_UNROLL
			for (unsigned u = 0; u < R; u++) {

				cplx a[M];

				MRLANG_UNROLL
				for (unsigned r = 0; r < M; r++)
					a[r] = (0 == r * u) ? v[r * R + u] : cmulc(v[r * R + u], inner_turn<M, S>(r * u));

				small<1>(a);

				MRLANG_UNROLL
				for (unsigned t = 0; t < M; t++) {

					const unsigned at = pos + (t * R + u) * q;

					if (at < wanted)
						to.set(c, at, a[t]);
				}
			}
		}
	}
};

/* The transform from one place to another through the tile: the first stage
 * takes its values from `from`, the last leaves them at `to`, and the tile
 * holds them in between.  Two accesses of shared memory a value fewer for each
 * end that is not the tile, and a synchronisation less, as cuFFTDx loads
 * (cufftdx.hpp).  For the lengths that `straight` says; `from` and `to` are not
 * the same memory unless each line is a block's alone. */
/* Whether the odd factor takes a step of two with it: 384 = 6 8 8, not 3 8 16,
 * as cuFFTDx splits it. */
MRLANG_DEVICE bool joins(const Length& l)
{
	return (1 != l.odd) && (1 == l.log2 % 3) && (l.log2 > 1);
}

MRLANG_DEVICE bool straight(const Length& l)
{
	const Passes p = passes_of(l.log2 - (joins(l) ? 1 : 0));
	const unsigned last = p.steps(p.count - 1), first = p.steps(0);

	if ((0 != l.bare) || (3 != last))
		return false;

	return (1 == l.odd) ? ((p.count > 1) && (3 == first)) : ((3 == l.odd) || (5 == l.odd));
}

MRLANG_ONCE void step_forward(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned S, unsigned lq, const cplx* tw, unsigned tid, unsigned nthreads)
{
	switch (S) {
	case 2: steps<2>::forward(tile, Q, T, P, lq, tw, P, tid, nthreads); break;
	default: steps<3>::forward(tile, Q, T, P, lq, tw, P, tid, nthreads); break;	/* none is longer than the last */
	}

	MRLANG_SYNC();
}

MRLANG_ONCE void step_inverse(cplx* tile, unsigned Q, unsigned T, unsigned P, unsigned S, unsigned lq, const cplx* tw, unsigned tid, unsigned nthreads)
{
	switch (S) {
	case 2: steps<2>::inverse(tile, Q, T, P, lq, tw, P, tid, nthreads); break;
	default: steps<3>::inverse(tile, Q, T, P, lq, tw, P, tid, nthreads); break;	/* none is longer than the last */
	}

	MRLANG_SYNC();
}

template <class From, class To>
MRLANG_DEVICE void forward_across(const From& from, const To& to, cplx* tile, unsigned Q, unsigned T, const Length& l, const cplx* tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const Tile t = { tile, Q };
	const bool join = joins(l);
	const Passes p = passes_of(l.log2 - (join ? 1 : 0));
	const unsigned P = l.P;
	unsigned left = l.log2 - (join ? 1 : 0), i = 0;

	if (join && (3 == l.odd)) {

		joined<3, 1>::forward_through(from, t, T, P, tw, filled, tid, nthreads);

	} else if (join) {

		joined<5, 1>::forward_through(from, t, T, P, tw, filled, tid, nthreads);

	} else if (3 == l.odd) {

		odd_forward_through<3>(from, t, T, P, P, 3, tw, filled, tid, nthreads);

	} else if (5 == l.odd) {

		odd_forward_through<5>(from, t, T, P, P, 5, tw, filled, tid, nthreads);

	} else {

		left -= p.steps(i++);
		steps<3>::forward_through(from, t, T, P, left, tw, filled, tid, nthreads);
	}

	MRLANG_SYNC();

	for (; i + 1 < p.count; i++) {

		left -= p.steps(i);
		step_forward(tile, Q, T, P, p.steps(i), left, tw, tid, nthreads);
	}

	steps<3>::forward_through(t, to, T, P, 0, tw, P, tid, nthreads);
}

template <class From, class To>
MRLANG_DEVICE void inverse_across(const From& from, const To& to, cplx* tile, unsigned Q, unsigned T, const Length& l, const cplx* tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const Tile t = { tile, Q };
	const bool join = joins(l);
	const Passes p = passes_of(l.log2 - (join ? 1 : 0));
	const unsigned P = l.P, stop = (1 == l.odd) ? 1 : 0;
	unsigned i = p.count - 1, done = p.steps(i);

	steps<3>::inverse_through(from, t, T, P, 0, tw, P, tid, nthreads);

	MRLANG_SYNC();

	while (i-- > stop) {

		step_inverse(tile, Q, T, P, p.steps(i), done, tw, tid, nthreads);
		done += p.steps(i);
	}

	if (join && (3 == l.odd))
		joined<3, 1>::inverse_through(t, to, T, P, tw, wanted, tid, nthreads);
	else if (join)
		joined<5, 1>::inverse_through(t, to, T, P, tw, wanted, tid, nthreads);
	else if (3 == l.odd)
		odd_inverse_through<3>(t, to, T, P, P, 3, tw, wanted, tid, nthreads);
	else if (5 == l.odd)
		odd_inverse_through<5>(t, to, T, P, P, 5, tw, wanted, tid, nthreads);
	else
		steps<3>::inverse_through(t, to, T, P, done, tw, wanted, tid, nthreads);
}

#endif /* MRLANG_STRAIGHT */

} // namespace mrlang_lines
