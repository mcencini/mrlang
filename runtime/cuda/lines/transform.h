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
#define MRLANG_BOTH_MEMBER __host__ __device__
#define MRLANG_SYNC() __syncthreads()
/* One copy to a unit and not one to every kernel in it: the transform is
 * most of a kernel's code. */
#define MRLANG_ONCE static __device__ __noinline__
/* What a kernel is mostly made of, within it: as a function of its own, which the compiler may
 * choose when it is long, it finds the kernel's arguments through a stack in the card's memory
 * (A40: 30 ms for 11). */
#define MRLANG_WITHIN __device__ __forceinline__
/* Pointers into shared memory go to such a function as plain arguments and not inside
 * a structure: with kernels of two different tables in a unit (plane.cuh) ptxas would
 * load all of its tables through generic addresses. */
#else
#define MRLANG_ONCE inline
#define MRLANG_WITHIN inline
#define MRLANG_DEVICE inline
#define MRLANG_BOTH inline
#define MRLANG_BOTH_MEMBER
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

namespace mrlang_lines MRLANG_LOCAL {

/* On a card a complex number is one 64-bit word of memory, as CUDA's float2:
 * without the alignment the compiler moves its halves by two instructions,
 * each with an address of its own. */
#ifdef __CUDACC__
struct alignas(8) cplx { float x, y; };
#else
/* Written by halves: GCC 12 leaves a loop that writes such a number whole at one number at a
 * time (0.65 for 0.20 ns a product with AVX-512, 0.65 for 0.24 with AVX2). */
struct cplx {

	float x, y;

	cplx& operator=(const cplx& v) { x = v.x; y = v.y; return *this; }	/* no constructor: still an aggregate */
};
#endif

MRLANG_DEVICE cplx cmul(cplx a, cplx b) { cplx c; c.x = a.x * b.x - a.y * b.y; c.y = a.x * b.y + a.y * b.x; return c; }
MRLANG_DEVICE cplx cmulc(cplx a, cplx b) { cplx c; c.x = a.x * b.x + a.y * b.y; c.y = a.y * b.x - a.x * b.y; return c; }	/* a conj(b) */
MRLANG_DEVICE cplx cscale(cplx a, float s) { a.x *= s; a.y *= s; return a; }
MRLANG_DEVICE cplx cadd(cplx a, cplx b) { a.x += b.x; a.y += b.y; return a; }
MRLANG_DEVICE cplx csub(cplx a, cplx b) { a.x -= b.x; a.y -= b.y; return a; }
MRLANG_DEVICE cplx czero(void) { cplx z; z.x = 0.f; z.y = 0.f; return z; }

/* The largest odd factor of a length: its part of the transform is done
 * directly, m values at a time, so it costs m multiply-adds a value.  An
 * odd part above MRLANG_LINES_ONCE is taken as two or three such stages where it is
 * a product (45 = 5 3 3: 11 multiplications, not 45).  Matrices that are not
 * cubes come at such lengths: 180, 216, 230.  At once 9, 15, 21 and 25 would need the
 * kernel for all factors (`Heavy`), which has too few registers: A40, 256 x 240^2, 8
 * coils, 33.8 ms with 15 and 11.8 with 3 5. */
#ifndef MRLANG_LINES_ODD
#define MRLANG_LINES_ODD 31
#endif
#define MRLANG_LINES_ONCE 7

/* A length: P = odd << log2. */
struct Length {

	unsigned P;
	unsigned log2;
	unsigned odd;
	uint8_t outer;	/* the odd part's first stage */
	uint8_t second;	/* its second, 1 if none, */
	uint8_t joined;	/* steps of two taken in one pass with the factor 3 (`twelve`), 0 if none */
	uint8_t bare;	/* timing only: the passes without their transforms */
	uint8_t third;	/* odd / (outer second) */
	uint16_t by_outer, by_second, by_third;	/* one over these, in parts of 2^16, */
	unsigned by_odd;	/* and of 2^32: `order` and `spot` */
};
static_assert(28 == sizeof(Length), "a launch over planes has no room for more");

/* k / d with one over d, rounded up: right for k below 2^B / d, and there are at most 31 x 31
 * parts.  A card divides whole numbers in some fifteen steps, which a loop over values should
 * not have. */
template <unsigned B>
MRLANG_BOTH unsigned over(unsigned d) { return (d < 2) ? 0 : (unsigned)((1ull << B) / d) + 1; }
template <unsigned B>
MRLANG_BOTH unsigned times_over(unsigned k, unsigned by) { return (0 == by) ? k : (unsigned)(((unsigned long long)k * by) >> B); }

/* Whether a length is one the transform takes, and its parts.  `least`: the factors of two
 * it has to have; 0 where an odd length goes too, all of it in the stages of its factors. */
MRLANG_BOTH bool length_of(unsigned P, Length* l, unsigned least = 1)
{
#ifdef MRLANG_LINES_LIBRARY
	/* The host with a library's transform: any length. */
	l->P = P;
	l->log2 = 0;
	l->odd = P;
	l->outer = l->second = l->third = 1;	/* nobody asks: the natural order */
	l->joined = 0;
	l->bare = 0;
	l->by_outer = l->by_second = l->by_third = 0;
	l->by_odd = 0;
	return P >= 1;
#endif
	unsigned rest = P, log2 = 0;

	while ((rest > 1) && (0 == (rest & 1))) {

		rest >>= 1;
		log2++;
	}

	if ((P < 2) || (log2 < least))
		return false;

	unsigned outer = (rest <= MRLANG_LINES_ONCE) ? rest : 0, second = 1;

	/* Three factors where all are short, 27, 45, 63, 75, 105, 125, ...: they stay with the
	 * kernel for short ones. */
	for (unsigned a = 7; (0 == outer) && (a >= 3); a -= 2)
		for (unsigned b = a; (0 == outer) && (b >= 3); b -= 2)
			if ((0 == rest % (a * b)) && (1 < rest / (a * b)) && (rest / (a * b) <= b)) {

				outer = a;
				second = b;
			}

	/* Else the two nearest each other: the fewest multiplications. */
	for (unsigned a = 3; (0 == outer) && (a <= MRLANG_LINES_ODD); a += 2)
		if ((0 == rest % a) && (rest / a <= a)) {

			outer = a;
			second = rest / a;
		}

	if ((0 == outer) || (outer > MRLANG_LINES_ODD))
		return false;

	l->P = P;
	l->log2 = log2;
	l->odd = rest;
	l->outer = outer;
	l->second = second;

	/* 96 is 12 x 8 and not 3 x 4 x 8, 192 is 12 x 16 and not 3 x 8 x 8, as are
	 * their multiples by 16.  384 has three passes either way. */
	l->joined = ((3 == rest) && (log2 > 4) && ((1 == log2 % 4) || (2 == log2 % 4))) ? 2 : 0;
	l->bare = 0;
	l->third = rest / (outer * second);
	l->by_outer = over<16>(l->outer);
	l->by_second = over<16>(l->second);
	l->by_third = over<16>(l->third);
	l->by_odd = over<32>(l->odd);
	return true;
}

/* A card gives every thread of a kernel the registers of its hungriest stage,
 * and holds fewer threads the more they are.  So the lengths that come up most,
 * powers of two times 3, 5, 7 or two or three of these, have kernels of their own
 * (`Light`).  Those with an 11 or a 13 too (`Wide`): in `Light` these stages cost
 * volumes of 96^3 and 128^3 4 % on an A40, in `Heavy` they took 256 x 176^2 from 6.2 ms
 * to 9.6.  `Heavy` has the stage for any factor up to 31, for all the others.
 * `Length` alone is every length in one kernel. */
struct Light : Length {};
struct Wide : Length {};
struct Heavy : Length {};

MRLANG_BOTH bool is_light(const Length& l)
{
	return (l.outer <= 7) && (l.second <= 7);
}

/* `Wide` takes the lengths of `Light` as well, for two lengths in one kernel. */
MRLANG_BOTH bool is_wide(const Length& l)
{
	const auto short_one = [](unsigned m) { return (m <= 7) || (11 == m) || (13 == m); };

	return short_one(l.outer) && short_one(l.second);
}

MRLANG_BOTH unsigned reversed(unsigned v, unsigned bits)
{
#if defined(__CUDA_ARCH__) && !defined(MRLANG_BIT_BY_BIT)
	return (0 == bits) ? 0 : (__brev(v) >> (32 - bits));	/* one instruction, the loop some five a bit */
#endif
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
	 * r' the part of the second's, and so on with three. */
	const unsigned part = e >> l.log2, inner = l.second * l.third;
	const unsigned r = times_over<16>(times_over<16>(part, l.by_third), l.by_second), at = part - r * inner;
	const unsigned q = times_over<16>(at, l.by_third);

	return l.odd * reversed(e & (N - 1), l.log2) + l.outer * (q + l.second * (at - q * l.third)) + r;
#endif
}

/* The part of the odd factor's m that holds the frequencies m q + r. */
MRLANG_BOTH unsigned part_of(Length l, unsigned r)
{
	const unsigned at = times_over<16>(r, l.by_outer), q = times_over<16>(at, l.by_second);

	return (r - at * l.outer) * l.second * l.third + (at - q * l.second) * l.third + q;
}

/* The place at which the forward transform leaves the frequency `k`: the
 * inverse of `order()`.  Passes along the innermost axis go through global
 * memory in ITS order and through the tile (shared memory, where order
 * costs nothing) in this one, so that the threads of a warp read and write
 * neighbours: one 128-byte line a warp, not a scattered element a thread. */
MRLANG_BOTH unsigned spot(Length l, unsigned k)
{
#if defined(MRLANG_LINES_DX) || defined(MRLANG_LINES_LIBRARY)
	return k;
#else
	if (1 == l.odd)
		return reversed(k, l.log2);

	const unsigned q = times_over<32>(k, l.by_odd);

	return (part_of(l, k - q * l.odd) << l.log2) + reversed(q, l.log2);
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

/* Where the values of a tile lie in shared memory: element e of line c at
 * e * pitch + (e >> 3) * jump + c, written `e * row + c`.
 *
 * Shared memory has 32 banks of four bytes and serves the threads of a warp one
 * after the other where they ask one bank.  The threads of a transform's last
 * pass start their runs 8 or 16 places apart, those of the other passes one, and
 * loads and stores go along a line: with a pitch alone, one of these always finds
 * its threads at a few banks.  A few values left free every eight places spread
 * all of them.  Turns at shared memory a value, counted from the addresses, four
 * rows of the innermost pass (128, 256, 512): 30, 30, 34 with a pitch of T + 1,
 * 14, 14, 24 so; eight lines along another axis at 384 43 and 26. */
struct Row {

	unsigned pitch, jump;

	MRLANG_BOTH_MEMBER Row(unsigned p, unsigned j = 0) : pitch(p), jump(j) {}
};

MRLANG_DEVICE size_t operator*(size_t e, Row row)
{
	return (unsigned)e * row.pitch + ((unsigned)e >> 3) * row.jump;
}

/* The values of a run, 2^lq places apart from place `base` on.  A run begins at a
 * multiple of its length or goes in steps of eight and more, so its addresses are
 * an even row, but for the free values between the halves of sixteen neighbours
 * (`Halves`): two numbers in registers and not one for every value. */
template <bool Halves>
struct Spots {

	size_t first;
	unsigned by, half;

	MRLANG_BOTH_MEMBER unsigned operator[](unsigned i) const { return i * by + (Halves ? (i >> 3) * half : 0); }
};

/* The same places for the way back.  The compiler does not see that they are the
 * same, and so does not hold sixteen addresses beside the sixteen values of a run
 * where the registers are few. */
template <bool Halves>
MRLANG_DEVICE Spots<Halves> again(Spots<Halves> p)
{
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
	asm volatile("mov.u32 %0, %1;" : "=r"(p.by) : "r"(p.by));
#endif
	return p;
}

template <bool Halves>
MRLANG_DEVICE Spots<Halves> spots_of(Row row, unsigned base, unsigned lq, unsigned c)
{
	Spots<Halves> p;

	p.first = (size_t)base * row + c;
	p.by = (unsigned)((size_t)(1u << lq) * row);
	p.half = Halves ? row.jump : 0;
	return p;
}

/* The table exp(-2 pi i k / P), with a value left free every sixteen: the steps of
 * a pass read it P / 2, P / 4, .. apart, and asked for one bank as well. */
struct Roots {

	const cplx* at;

	MRLANG_BOTH_MEMBER static size_t place(size_t k) { return k + (k >> 4); }
	MRLANG_BOTH_MEMBER cplx operator[](size_t k) const { return at[place(k)]; }
};

/* Where a table starts, laid out as above or one value after the other. */
MRLANG_BOTH const cplx* start_of(const Roots& t) { return t.at; }
MRLANG_BOTH const cplx* start_of(const cplx* t) { return t; }

template <class W>
using Laid = std::conditional_t<std::is_same<W, Roots>::value, Roots, const cplx*>;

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
	template <class W>
	MRLANG_DEVICE static void powers(cplx (&w)[run], W tw, unsigned step)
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

/* S radix-2 steps in one pass over the tile: each thread takes runs of 2^S
 * values that lie q apart in a part of L = 2^S q, all in registers.  For the
 * last pass q is 1 and nothing is multiplied afterwards.  The order the
 * frequencies come out in is that of the steps one by one, whichever way
 * they are grouped.
 *
 * `filled`: elements of a line from there on are zero and are not read (a
 * zero-filled line is loaded only as far as it is filled).  `wanted`: only
 * elements before it are written (a line cropped afterwards).
 *
 * `Halves`: the last pass of sixteen values.  All others share their code, as a
 * library holds it once for every kernel. */
template <unsigned S, bool Halves = false>
struct steps {

	static constexpr unsigned run = 1u << S;

	template <class W>
	MRLANG_DEVICE static void forward(cplx* tile, Row Q, unsigned T, unsigned P, unsigned lq, W tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned items = (P >> S) * T, q = 1u << lq;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, m;
			split(k, T, &c, &m);

			const unsigned pos = m & (q - 1);
			const unsigned base = ((m >> lq) << (S + lq)) + pos;
			const auto p = spots_of<Halves>(Q, base, lq, c);
			cplx* const at = tile + p.first;
			cplx r[run];

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = (base + (i << lq) < filled) ? at[p[i]] : czero();

			butterfly<S>::forward(r);

			if (0 != pos) {

				cplx w[run];
				butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = cmul(r[i], w[i]);
			}

			const auto back = again(p);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				at[back[i]] = r[i];
		}
	}

	template <class W>
	MRLANG_DEVICE static void inverse(cplx* tile, Row Q, unsigned T, unsigned P, unsigned lq, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned items = (P >> S) * T, q = 1u << lq;

		for (unsigned k = tid; k < items; k += nthreads) {

			unsigned c, m;
			split(k, T, &c, &m);

			const unsigned pos = m & (q - 1);
			const unsigned base = ((m >> lq) << (S + lq)) + pos;

			if (base >= wanted)
				continue;

			const auto p = spots_of<Halves>(Q, base, lq, c);
			cplx* const at = tile + p.first;
			cplx r[run];

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = at[p[i]];

			if (0 != pos) {

				cplx w[run];
				butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = cmulc(r[i], w[i]);
			}

			butterfly<S>::inverse(r);

			const auto back = again(p);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				if (base + (i << lq) < wanted)
					at[back[i]] = r[i];
		}
	}
};

/* The forward transform's last pass, `op.mid(g, v)` at every frequency and the
 * inverse's first, in a thread's registers: a trip there and back through shared
 * memory less for each of the three.  Frequency k of line c, of the first `live`,
 * is at g = start(c) + k, a number or what stands for one, or half a period on (`centred`, as in `period`). */
template <unsigned S, class L, class Start, class Op>
MRLANG_DEVICE void turned_round(cplx* tile, Row Q, unsigned T, L l, unsigned centred, unsigned live, unsigned tid, unsigned nthreads,
		const Start& start, const Op& op)
{
	constexpr unsigned run = 1u << S;
	const unsigned items = (l.P >> S) * T;
	const unsigned apart = l.P >> S;	/* of a run's frequencies, bit-reversed */
	const unsigned half = centred ? l.P / 2 : 0;

	for (unsigned k = tid; k < items; k += nthreads) {

		unsigned c, m;
		split(k, T, &c, &m);

		if (c >= live)
			continue;

		const unsigned base = m << S;
		const auto p = spots_of<(S > 3)>(Q, base, 0, c);
		cplx* const at = tile + p.first;
		cplx r[run];

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++)
			r[i] = at[p[i]];

		butterfly<S>::forward(r);

		/* the odd places hold the upper half of the frequencies */
		const auto row = start(c);
		const unsigned low = order(l, base) + half, high = low - 2 * half;

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++)
			r[i] = op.mid(row + (((i & 1) ? high : low) + reversed(i, S) * apart), r[i]);

		butterfly<S>::inverse(r);

		const auto back = again(p);

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++)
			at[back[i]] = r[i];
	}
}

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

	/* None for an odd length, whose stages are all.  A branch for it here cost the kernel of
	 * planes 2.3 KB of spilled registers (A40: a product took 18 to 41 % longer). */
	const unsigned some = (0 == log2) ? 1 : (log2 + 3) / 4;

	p.count = (log2 + 3) / 4;
	p.least = log2 / some;
	p.longer = log2 % some;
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
	template <class W, class Take, class Put>
	MRLANG_DEVICE static void run(unsigned factor, W tw, unsigned step, Take take, Put put)
	{
		const unsigned m = M ? M : factor, h = m / 2;
		const cplx first = take(0);
		/* Zeros first: what is left as it was, of a smaller factor, is kept by the compiler from
		 * one round of every loop around this to the next, 60 registers of a kernel that goes
		 * over coils.  Up to 368 bytes a thread were on its stack, and 24 are left (nvcc). */
		cplx even[HALF] = {}, uneven[HALF] = {}, all = first;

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

template <int M, class W>
MRLANG_ONCE void odd_forward_once(cplx* tile, Row Q, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* table, unsigned filled, unsigned tid, unsigned nthreads)
{
	const Laid<W> tw{ table };
	const unsigned m = M ? M : factor, N = L / m, step = P / L;

	for (unsigned k = tid; k < (P / m) * T; k += nthreads) {

		unsigned c, at;
		split(k, T, &c, &at);

		const unsigned j = at % N, base = (at / N) * L + j;

		odd<M, -1>::run(m, tw, N * step, [&] (unsigned t) {

			return (base + t * N < filled) ? tile[(size_t)(base + t * N) * Q + c] : czero();

		}, [&] (unsigned r, cplx v) {

			tile[(size_t)(base + r * N) * Q + c] = (0 == r) ? v : cmul(v, tw[(r * j) * step]);
		});
	}
}

template <int M, class W>
MRLANG_DEVICE void odd_forward(cplx* tile, Row Q, unsigned T, unsigned P, unsigned L, unsigned factor, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	odd_forward_once<M, W>(tile, Q, T, P, L, factor, start_of(tw), filled, tid, nthreads);
}

template <int M, class W>
MRLANG_ONCE void odd_inverse_once(cplx* tile, Row Q, unsigned T, unsigned P, unsigned L, unsigned factor, const cplx* table, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const Laid<W> tw{ table };
	const unsigned m = M ? M : factor, N = L / m, step = P / L;

	for (unsigned k = tid; k < (P / m) * T; k += nthreads) {

		unsigned c, at;
		split(k, T, &c, &at);

		const unsigned j = at % N, base = (at / N) * L + j;

		odd<M, 1>::run(m, tw, N * step, [&] (unsigned r) {

			const cplx v = tile[(size_t)(base + r * N) * Q + c];

			return (0 == r) ? v : cmulc(v, tw[(r * j) * step]);

		}, [&] (unsigned t, cplx v) {

			if (base + t * N < wanted)
				tile[(size_t)(base + t * N) * Q + c] = v;
		});
	}
}

template <int M, class W>
MRLANG_DEVICE void odd_inverse(cplx* tile, Row Q, unsigned T, unsigned P, unsigned L, unsigned factor, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	odd_inverse_once<M, W>(tile, Q, T, P, L, factor, start_of(tw), wanted, tid, nthreads);
}

/* The factors that come up most have code of their own; more of them would
 * make every kernel larger. */
template <class L>
struct direct {

	static constexpr bool light = std::is_same<L, Light>::value, heavy = std::is_same<L, Heavy>::value;
	static constexpr bool wide = std::is_same<L, Wide>::value;

	template <class... Args>
	MRLANG_DEVICE static void forward(cplx* tile, Row Q, unsigned T, unsigned P, unsigned len, unsigned m, Args... args)
	{
		if constexpr (!heavy) {

			if (3 == m)
				return odd_forward<3>(tile, Q, T, P, len, m, args...);

			if (5 == m)
				return odd_forward<5>(tile, Q, T, P, len, m, args...);
		}

		if constexpr (wide) {

			if (11 == m)
				return odd_forward<11>(tile, Q, T, P, len, m, args...);

			if (13 == m)
				return odd_forward<13>(tile, Q, T, P, len, m, args...);
		}

		odd_forward<(light || wide) ? 7 : 0>(tile, Q, T, P, len, m, args...);
	}

	template <class... Args>
	MRLANG_DEVICE static void inverse(cplx* tile, Row Q, unsigned T, unsigned P, unsigned len, unsigned m, Args... args)
	{
		if constexpr (!heavy) {

			if (3 == m)
				return odd_inverse<3>(tile, Q, T, P, len, m, args...);

			if (5 == m)
				return odd_inverse<5>(tile, Q, T, P, len, m, args...);
		}

		if constexpr (wide) {

			if (11 == m)
				return odd_inverse<11>(tile, Q, T, P, len, m, args...);

			if (13 == m)
				return odd_inverse<13>(tile, Q, T, P, len, m, args...);
		}

		odd_inverse<(light || wide) ? 7 : 0>(tile, Q, T, P, len, m, args...);
	}
};

/* The part of a transform that a power of two is: every run of 2^log2 values
 * by itself, each pass with a synchronisation after it.  `but`: 1 leaves out the
 * pass at the frequencies, which `there_and_back` does with what is between. */
template <class W>
MRLANG_DEVICE void power_forward(cplx* tile, Row Q, unsigned T, unsigned P, unsigned log2, W tw, unsigned filled, unsigned tid, unsigned nthreads, unsigned but = 0)
{
	const Passes passes = passes_of(log2);
	unsigned left = log2;	/* steps still to take */

	for (unsigned i = 0; i + but < passes.count; i++) {

		const unsigned S = passes.steps(i);

		left -= S;

		switch (S) {

		case 1: steps<1>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		case 2: steps<2>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		case 3: steps<3>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads); break;
		default:
			if (0 == left)
				steps<4, true>::forward(tile, Q, T, P, 0, tw, filled, tid, nthreads);
			else
				steps<4>::forward(tile, Q, T, P, left, tw, filled, tid, nthreads);
		}

		MRLANG_SYNC();
		filled = P;
	}
}

template <class W>
MRLANG_DEVICE void power_inverse(cplx* tile, Row Q, unsigned T, unsigned P, unsigned log2, W tw, unsigned wanted, unsigned tid, unsigned nthreads, unsigned but = 0)
{
	const Passes passes = passes_of(log2);
	unsigned done = but ? passes.steps(passes.count - 1) : 0;	/* steps undone */

	for (unsigned i = passes.count - but; i-- > 0; ) {

		const unsigned S = passes.steps(i);
		const unsigned written = (0 == i) ? wanted : P;

		switch (S) {

		case 1: steps<1>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		case 2: steps<2>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		case 3: steps<3>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads); break;
		default:
			if (0 == done)
				steps<4, true>::inverse(tile, Q, T, P, 0, tw, written, tid, nthreads);
			else
				steps<4>::inverse(tile, Q, T, P, done, tw, written, tid, nthreads);
		}

		MRLANG_SYNC();
		done += S;
	}
}

/* A line of which no more than a half is filled, or wanted, has its outermost
 * step of two with zeros: nothing to add, a turn for each value.  Taken by itself
 * it leaves 16 x 16 of 512 and not 8 x 8 x 8, a trip through shared memory less
 * for half of the values.  bartorch's octet kernel (octet.cu) saved one by loading
 * into registers.  Only where it makes the passes fewer, and without an odd
 * factor, whose stage comes first. */
MRLANG_DEVICE unsigned halved(Length l, unsigned filled)
{
	return ((1 == l.odd) && (2 * filled <= l.P) && (l.log2 > 4) && (1 == l.log2 % 4)) ? 1 : 0;
}

template <class W>
MRLANG_DEVICE void half_forward(cplx* tile, Row Q, unsigned T, unsigned P, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	for (unsigned k = tid; k < P / 2 * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		cplx* const low = tile + (size_t)j * Q + c;
		const cplx v = (j < filled) ? *low : czero();

		if (j >= filled)
			*low = v;

		tile[(size_t)(P / 2 + j) * Q + c] = cmul(v, tw[j]);
	}
}

template <class W>
MRLANG_DEVICE void half_inverse(cplx* tile, Row Q, unsigned T, unsigned P, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	for (unsigned k = tid; k < wanted * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		cplx* const low = tile + (size_t)j * Q + c;
		*low = cadd(*low, cmulc(tile[(size_t)(P / 2 + j) * Q + c], tw[j]));
	}
}

/* The factor 3 and the first two steps of two in one pass, twelve values to
 * a thread, where the passes after it are fewer for that (`joined`).
 *
 * No turn between the two factors (the prime factor algorithm, Good 1958): value
 * i = (4 a + 3 b) mod 12, frequency k is k mod 3 of the one and k mod 4 of the
 * other.  They come out in the places of the two stages one by one: part k mod 3,
 * k / 3 bit-reversed in it. */
struct twelve {

	MRLANG_DEVICE static constexpr unsigned value(unsigned a, unsigned b) { return (4 * a + 3 * b) % 12; }

	/* The frequency that is p mod 3 and f mod 4, less p, by 3. */
	MRLANG_DEVICE static constexpr unsigned within(unsigned p, unsigned f) { return ((f + 4 - p) * 3) % 4; }

	/* `reversed` without its loop, or the compiler sees too late that the places are
	 * known and puts the turns on the thread's stack. */
	MRLANG_DEVICE static constexpr unsigned mirrored(unsigned b) { return ((b & 1) << 1) | (b >> 1); }

	/* SIGN -1: one of the threes; the same back with 1. */
	template <int SIGN>
	MRLANG_DEVICE static void three(cplx& a, cplx& b, cplx& c)
	{
		const float half = .5f, s = SIGN * 0.86602540378443864676f;
		const cplx sum = cadd(b, c), less = csub(b, c);
		const cplx e = { a.x - half * sum.x, a.y - half * sum.y };

		a = cadd(a, sum);
		b = { e.x - s * less.y, e.y + s * less.x };
		c = { e.x + s * less.y, e.y - s * less.x };
	}

	/* The turns of a value at place j of its N: w^(j p), and w^(3 j q) for q < 4. */
	template <class W>
	MRLANG_DEVICE static void turns(cplx (&part)[3], cplx (&step)[4], W tw, unsigned j)
	{
		part[1] = tw[j];
		part[2] = tw[2 * j];
		step[1] = tw[3 * j];
		step[2] = tw[6 * j];
		step[3] = cmul(step[1], step[2]);
	}

	template <class W>
	MRLANG_DEVICE static void forward(cplx* tile, Row Q, unsigned T, unsigned P, W tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned N = P / 12, by = (unsigned)((size_t)N * Q);

		for (unsigned k = tid; k < N * T; k += nthreads) {

			unsigned c, j;
			split(k, T, &c, &j);

			cplx* const at = tile + (size_t)j * Q + c;
			cplx r[12], part[3], step[4];

			MRLANG_UNROLL
			for (unsigned i = 0; i < 12; i++)
				r[i] = (j + i * N < filled) ? at[i * by] : czero();

			MRLANG_UNROLL
			for (unsigned b = 0; b < 4; b++)
				three<-1>(r[value(0, b)], r[value(1, b)], r[value(2, b)]);

			turns(part, step, tw, j);

			MRLANG_UNROLL
			for (unsigned p = 0; p < 3; p++) {

				cplx v[4];

				MRLANG_UNROLL
				for (unsigned b = 0; b < 4; b++)
					v[b] = r[value(p, b)];

				butterfly<2>::forward(v);

				MRLANG_UNROLL
				for (unsigned b = 0; b < 4; b++) {

					const unsigned q = within(p, mirrored(b));
					cplx o = v[b];

					if (0 != q)
						o = cmul(o, step[q]);

					if (0 != p)
						o = cmul(o, part[p]);

					at[(p * 4 + mirrored(q)) * by] = o;
				}
			}
		}
	}

	template <class W>
	MRLANG_DEVICE static void inverse(cplx* tile, Row Q, unsigned T, unsigned P, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned N = P / 12, by = (unsigned)((size_t)N * Q);

		for (unsigned k = tid; k < N * T; k += nthreads) {

			unsigned c, j;
			split(k, T, &c, &j);

			if (j >= wanted)
				continue;

			cplx* const at = tile + (size_t)j * Q + c;
			cplx r[12], part[3], step[4];

			turns(part, step, tw, j);

			MRLANG_UNROLL
			for (unsigned p = 0; p < 3; p++) {

				cplx v[4];

				MRLANG_UNROLL
				for (unsigned b = 0; b < 4; b++) {

					const unsigned q = within(p, mirrored(b));
					cplx o = at[(p * 4 + mirrored(q)) * by];

					if (0 != q)
						o = cmulc(o, step[q]);

					if (0 != p)
						o = cmulc(o, part[p]);

					v[b] = o;
				}

				butterfly<2>::inverse(v);

				MRLANG_UNROLL
				for (unsigned b = 0; b < 4; b++)
					r[value(p, b)] = v[b];
			}

			MRLANG_UNROLL
			for (unsigned b = 0; b < 4; b++)
				three<1>(r[value(0, b)], r[value(1, b)], r[value(2, b)]);

			MRLANG_UNROLL
			for (unsigned i = 0; i < 12; i++)
				if (j + i * N < wanted)
					at[i * by] = r[i];
		}
	}
};

template <class W>
MRLANG_ONCE void twelve_forward_once(cplx* tile, Row Q, unsigned T, unsigned P, const cplx* table, unsigned filled, unsigned tid, unsigned nthreads)
{
	const Laid<W> tw{ table };
	twelve::forward(tile, Q, T, P, tw, filled, tid, nthreads);
}

template <class W>
MRLANG_DEVICE void twelve_forward(cplx* tile, Row Q, unsigned T, unsigned P, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	twelve_forward_once<W>(tile, Q, T, P, start_of(tw), filled, tid, nthreads);
}

template <class W>
MRLANG_ONCE void twelve_inverse_once(cplx* tile, Row Q, unsigned T, unsigned P, const cplx* table, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const Laid<W> tw{ table };
	twelve::inverse(tile, Q, T, P, tw, wanted, tid, nthreads);
}

template <class W>
MRLANG_DEVICE void twelve_inverse(cplx* tile, Row Q, unsigned T, unsigned P, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	twelve_inverse_once<W>(tile, Q, T, P, start_of(tw), wanted, tid, nthreads);
}

/* Steps of two that a pass before the others takes. */
template <class L>
MRLANG_DEVICE unsigned before(L l, unsigned filled)
{
	if constexpr (std::is_same<L, Heavy>::value)
		return halved(l, filled);

	return halved(l, filled) + l.joined;
}

/* The tile: element j of line c at tile[j * Q + c], T lines; `tw` holds
 * exp(-2 pi i k / P) for k < P.  One call does thread `tid`'s share of
 * `nthreads` of every stage, with a synchronisation after each.
 *
 * Forward: only the first `filled` elements of a line need be in the tile,
 * the rest count as zero.  Inverse: only the first `wanted` are sure to be
 * right afterwards.  `but`: as above. */
template <class L, class W>
MRLANG_ONCE void forward_once(cplx* tile, Row Q, unsigned T, L l, const cplx* table, unsigned filled, unsigned tid, unsigned nthreads, unsigned but)
{
	const Laid<W> tw{ table };
	const unsigned P = l.P;

	if (l.bare) {	/* timing only: the traffic of a pass without its transform */

		for (unsigned k = tid; k < (P - filled) * T; k += nthreads)
			tile[(size_t)(filled + k / T) * Q + k % T] = czero();

		MRLANG_SYNC();
		return;
	}

	const unsigned two = before(l, filled);

	if (l.odd > 1) {

		if (0 == two)
			direct<L>::forward(tile, Q, T, P, P, l.outer, tw, filled, tid, nthreads);
		else if constexpr (!std::is_same<L, Heavy>::value)
			twelve_forward(tile, Q, T, P, tw, filled, tid, nthreads);

		if (l.outer != l.odd) {

			MRLANG_SYNC();
			direct<L>::forward(tile, Q, T, P, P / l.outer, l.second, tw, P, tid, nthreads);

			const unsigned both = l.outer * l.second;

			if (both != l.odd) {

				MRLANG_SYNC();
				direct<L>::forward(tile, Q, T, P, P / both, l.odd / both, tw, P, tid, nthreads);
			}
		}

		MRLANG_SYNC();
		filled = P;

	} else if (0 != two) {

		half_forward(tile, Q, T, P, tw, filled, tid, nthreads);
		MRLANG_SYNC();
		filled = P;
	}

	power_forward(tile, Q, T, P, l.log2 - two, tw, filled, tid, nthreads, but);
}

template <class L, class W>
MRLANG_DEVICE void forward(cplx* tile, Row Q, unsigned T, L l, W tw, unsigned filled, unsigned tid, unsigned nthreads, unsigned but = 0)
{
	forward_once<L, W>(tile, Q, T, l, start_of(tw), filled, tid, nthreads, but);
}

template <class L, class W>
MRLANG_ONCE void inverse_once(cplx* tile, Row Q, unsigned T, L l, const cplx* table, unsigned wanted, unsigned tid, unsigned nthreads, unsigned but)
{
	const Laid<W> tw{ table };
	const unsigned P = l.P;

	if (l.bare)
		return;

	/* The forward passes undone in reverse. */
	const unsigned two = before(l, wanted);

	power_inverse(tile, Q, T, P, l.log2 - two, tw, ((1 == l.odd) && !two) ? wanted : P, tid, nthreads, but);

	if (l.odd > 1) {

		if (l.outer != l.odd) {

			const unsigned both = l.outer * l.second;

			if (both != l.odd) {

				direct<L>::inverse(tile, Q, T, P, P / both, l.odd / both, tw, P, tid, nthreads);
				MRLANG_SYNC();
			}

			direct<L>::inverse(tile, Q, T, P, P / l.outer, l.second, tw, P, tid, nthreads);
			MRLANG_SYNC();
		}

		if (0 == two)
			direct<L>::inverse(tile, Q, T, P, P, l.outer, tw, wanted, tid, nthreads);
		else if constexpr (!std::is_same<L, Heavy>::value)
			twelve_inverse(tile, Q, T, P, tw, wanted, tid, nthreads);

		MRLANG_SYNC();

	} else if (0 != two) {

		half_inverse(tile, Q, T, P, tw, wanted, tid, nthreads);
		MRLANG_SYNC();
	}
}

template <class L, class W>
MRLANG_DEVICE void inverse(cplx* tile, Row Q, unsigned T, L l, W tw, unsigned wanted, unsigned tid, unsigned nthreads, unsigned but = 0)
{
	inverse_once<L, W>(tile, Q, T, l, start_of(tw), wanted, tid, nthreads, but);
}

/* `forward`, `op.mid` at every frequency as in `turned_round`, `inverse`, and a
 * synchronisation.  The function is written into a run of eight or sixteen
 * values, once for each: not for the few lengths with a last pass of two or four,
 * nor where that pass is all and its line is not full. */
template <class L, class W, class Start, class Op>
MRLANG_DEVICE void there_and_back(cplx* tile, Row Q, unsigned T, L l, W tw, unsigned filled, unsigned centred, unsigned live,
		unsigned tid, unsigned nthreads, const Start& start, const Op& op)
{
	const Passes passes = passes_of(l.log2 - before(l, filled));
	const unsigned last = passes.steps(passes.count - 1);
	const bool round = !l.bare && (last >= 3) && (l.P > (1u << last));

	forward(tile, Q, T, l, tw, filled, tid, nthreads, round ? 1 : 0);

	if (!round) {

		const unsigned up = centred ? l.P / 2 : 0;

		for (unsigned k = tid; k < l.P * T; k += nthreads) {

			unsigned c, e;
			split(k, T, &c, &e);

			if (c >= live)
				continue;

			cplx* const at = tile + (size_t)e * Q + c;
			const unsigned f = order(l, e) + up;

			*at = op.mid(start(c) + ((f < l.P) ? f : f - l.P), *at);
		}

	} else if (3 == last) {

		turned_round<3>(tile, Q, T, l, centred, live, tid, nthreads, start, op);

	} else {

		turned_round<4>(tile, Q, T, l, centred, live, tid, nthreads, start, op);
	}

	MRLANG_SYNC();
	inverse(tile, Q, T, l, tw, filled, tid, nthreads, round ? 1 : 0);
}

} // namespace mrlang_lines
