/*
 * Passes that read at run time which weights they have, for products without a kernel of
 * their own (runtime/common/compose.h says which passes).
 *
 * The transforms are those of lines.cuh.  A generated kernel has the weights beside them in
 * its text; here a list says what they are.  On a processor a weight is a loop over a run of
 * neighbours that lies in the first cache, its kind chosen once a run.  On a card it is
 * chosen for every value, alike for all threads, so none waits for another.  The weights of
 * a list are members and no array: an array read at a run-time index goes to the thread's
 * stack, in the card's memory.
 */
#pragma once

#include <type_traits>

#include "lines.cuh"
#include "cube.cuh"
#ifdef __CUDACC__
#include "turned.cuh"
#endif
#include "../../common/compose.h"
#include "../../common/score.h"

namespace mrlang_lines MRLANG_LOCAL {

namespace compose = mrlang::compose;

#ifndef __CUDACC__
/* The upper 64 bits of a product of 64 by 32. */
inline unsigned long long mrlang_upper_half(unsigned long long a, unsigned long long b)
{
	return ((a >> 32) * b + ((a & 0xffffffffull) * b >> 32)) >> 32;
}
#endif

#ifdef MRLANG_LINES_LIBRARY
/* Weights that only the first `images` of a group have count in the upper bits of their address,
 * where no array has any: up to 0 at the first image without them.  All of the group share them.
 * On a card they are put on in a pass of their own (`Limits::firsts`). */
inline const char* counted(const char* w, int64_t images) { return (const char*)((uintptr_t)w - ((uintptr_t)images << compose::COUNTED)); }
inline const cplx* first_of(const char* from) { return (const cplx*)((uintptr_t)from & (((uintptr_t)1 << compose::COUNTED) - 1)); }
#endif

/* `v` times the number at place `k` from `from` on, of a kind (`compose::Number`). */
MRLANG_DEVICE cplx weighed(cplx v, const char* from, size_t k, unsigned kind)
{
	switch (kind) {
	case compose::COMPLEX: return cmul(v, ((const cplx*)from)[k]);
	case compose::COMPLEX + 1: return cmulc(v, ((const cplx*)from)[k]);
	case compose::REALS: return cscale(v, ((const float*)from)[k]);
	case compose::BF16: return cscale(v, widen(((const __nv_bfloat16*)from)[k]));
	case compose::PAIRS: return cmul(v, pair_of((const __nv_bfloat16*)from, k));
	case compose::PAIRS + 1: return cmulc(v, pair_of((const __nv_bfloat16*)from, k));
	case compose::REAL_PART: v.y = 0.f; return v;
	case compose::SQUARES: { const float w = ((const float*)from)[k]; return cscale(v, w * w); }
	case compose::BF16_SQUARES: { const float w = widen(((const __nv_bfloat16*)from)[k]); return cscale(v, w * w); }
#ifdef MRLANG_LINES_LIBRARY
	case compose::REAL_FIRST: v.y = ((ptrdiff_t)from < 0) ? 0.f : v.y; return v;
	case compose::COMPLEX_FIRST: return ((ptrdiff_t)from < 0) ? cmul(v, first_of(from)[k]) : v;
	case compose::COMPLEX_FIRST + 1: return ((ptrdiff_t)from < 0) ? cmulc(v, first_of(from)[k]) : v;
#endif
	default: return v;
	}
}

/* Bytes of a number of a kind (compose::bytes_of, for a card). */
template <unsigned KIND>
constexpr size_t SIZE = (compose::COMPLEX == KIND / 2 * 2) ? 8 : (compose::BF16 == KIND || compose::BF16_SQUARES == KIND) ? 2 : 4;

/* `what` with the kind of a matrix as a constant: asked once for a row and not at every
 * entry. */
template <class F>
MRLANG_DEVICE void of_kind(unsigned kind, F what)
{
	switch (kind) {
	case compose::COMPLEX: what(std::integral_constant<unsigned, compose::COMPLEX>{}); return;
	case compose::COMPLEX + 1: what(std::integral_constant<unsigned, compose::COMPLEX + 1>{}); return;
	case compose::REALS: what(std::integral_constant<unsigned, compose::REALS>{}); return;
	case compose::BF16: what(std::integral_constant<unsigned, compose::BF16>{}); return;
	case compose::PAIRS: what(std::integral_constant<unsigned, compose::PAIRS>{}); return;
	case compose::PAIRS + 1: what(std::integral_constant<unsigned, compose::PAIRS + 1>{}); return;
	default: return;
	}
}

/* Where place `g` of a volume lies, by multiplying: a card takes longer to divide than to
 * read the value (docs/design/fitting-the-processor.md).  `up` is 2^64 / n rounded up, and
 * the upper half of its product with a number of 32 bits is the quotient (Lemire, Kaser and
 * Kurz, Faster remainder by direct computation, 2019).  More places are divided. */
struct Divisor {

	unsigned n;
	unsigned long long up;

	Divisor() = default;
	MRLANG_BOTH_MEMBER explicit Divisor(unsigned n) : n(n), up((n > 1) ? ~0ull / n + 1 : 0) {}

	MRLANG_DEVICE size_t operator()(size_t g, unsigned& rest) const
	{
		if (n <= 1) {

			rest = 0;
			return g;
		}
#ifdef __CUDACC__
		const size_t q = (0 == g >> 32) ? __umul64hi(up, g) : g / n;
#else
		const size_t q = (0 == g >> 32) ? mrlang_upper_half(up, g) : g / n;
#endif
		rest = (unsigned)(g - q * n);
		return q;
	}

	/* The same for a number known to have 32 bits: no division is even compiled. */
	MRLANG_DEVICE unsigned few(unsigned g, unsigned& rest) const
	{
#ifdef __CUDACC__
		const unsigned q = (n <= 1) ? g : (unsigned)__umul64hi(up, g);
#else
		const unsigned q = (n <= 1) ? g : (unsigned)mrlang_upper_half(up, g);
#endif
		rest = g - q * n;
		return q;
	}
};

struct Listed {

	const char* w;
	ptrdiff_t step;		/* bytes to those of the next image of a group */
	unsigned s0, s1, s2;	/* entries for a step along each axis */
	unsigned kind;
#ifdef MRLANG_LINES_LIBRARY
	const unsigned* only[2] = { nullptr, nullptr };	/* of weights for some places alone: which one a place is */

	size_t at(unsigned a, unsigned b, unsigned c) const
	{
		return (size_t)((nullptr != only[0]) ? only[0][a] : a) * s0 + (size_t)((nullptr != only[1]) ? only[1][b] : b) * s1 + (size_t)c * s2;
	}
#else
	MRLANG_DEVICE size_t at(unsigned a, unsigned b, unsigned c) const { return (size_t)a * s0 + (size_t)b * s1 + (size_t)c * s2; }
#endif
};

/* Weights that follow from their place (compose::Phase), of which only what a line moves by is
 * kept, in the room of a `Listed`: exp(-2 pi i f t) at the frequency f of a line, with t a
 * straight function of its place on the two other axes, the numbers in the steps. */
struct Moving {

	unsigned P, axis;
	float k0, k1, k2;	/* of the line's own axis: t at the origin */
#ifdef MRLANG_LINES_LIBRARY
	unsigned start = 0;	/* the first place along that axis, where a thread has some of them */
#endif

	Moving() = default;
	Moving(const compose::Phase& p, const double* numbers)
		: P((unsigned)p.of[p.axis]), axis((unsigned)p.axis)
	{
		const int lo = p.lo(), hi = p.hi();
		double k[3] = {};

		k[lo] = numbers[0];
		k[hi] = numbers[1];
		k[p.axis] = numbers[2] + numbers[0] * (double)(p.from[lo] - p.of[lo] / 2) + numbers[1] * (double)(p.from[hi] - p.of[hi] / 2);

		const double by = (double)p.sign / (double)P;

		k0 = (float)(by * k[0]);
		k1 = (float)(by * k[1]);
		k2 = (float)(by * k[2]);
#ifdef MRLANG_LINES_LIBRARY
		start = (unsigned)p.from[p.axis];
#endif
	}
#ifdef MRLANG_LINES_LIBRARY
	explicit Moving(const Listed& l)
		: P((unsigned)((uintptr_t)l.w >> 2) & 0xFFFFFFu), axis((unsigned)((uintptr_t)l.w & 3)), k0(number(l.s0)), k1(number(l.s1)), k2(number(l.s2)), start((unsigned)((uint64_t)(uintptr_t)l.w >> 32)) {}

	operator Listed() const { return { (const char*)(uintptr_t)(((uint64_t)start << 32) | ((uint64_t)P << 2) | axis), 0, bits(k0), bits(k1), bits(k2), compose::PHASES }; }
#else
	MRLANG_BOTH_MEMBER explicit Moving(const Listed& l)
		: P((unsigned)((uintptr_t)l.w >> 2)), axis((unsigned)((uintptr_t)l.w & 3)), k0(number(l.s0)), k1(number(l.s1)), k2(number(l.s2)) {}

	operator Listed() const { return { (const char*)(((uintptr_t)P << 2) | axis), 0, bits(k0), bits(k1), bits(k2), compose::PHASES }; }
#endif

	static MRLANG_BOTH_MEMBER float number(unsigned b) { union { unsigned b; float x; } u; u.b = b; return u.x; }
	static MRLANG_BOTH_MEMBER unsigned bits(float x) { union { unsigned b; float x; } u; u.x = x; return u.b; }

	/* The frequency, below zero in the second half of a line. */
	MRLANG_BOTH_MEMBER int frequency(unsigned f) const
	{
#ifdef MRLANG_LINES_LIBRARY
		f += start;
#endif
		return (f < (P + 1) / 2) ? (int)f : (int)f - (int)P;
	}

	/* t of the line through a place. */
	MRLANG_BOTH_MEMBER float line(unsigned a, unsigned b, unsigned c) const
	{
		const float x0 = (0 == axis) ? 1.f : (float)a, x1 = (1 == axis) ? 1.f : (float)b, x2 = (2 == axis) ? 1.f : (float)c;

		return k0 * x0 + k1 * x1 + k2 * x2;
	}
#ifdef __CUDACC__
	static MRLANG_DEVICE cplx turn(float turns) { cplx v; sincospif(-2.f * turns, &v.y, &v.x); return v; }
#else
	static cplx turn(float turns) { const double x = -2. * M_PI * (double)turns; return { (float)cos(x), (float)sin(x) }; }
#endif

	/* As the middle of `there_and_back`, which asks for frequency f of a line at `line + f`. */
	struct At {

		float t;
		unsigned f;

		MRLANG_DEVICE At operator+(unsigned k) const { return { t, f + k }; }
	};
	MRLANG_DEVICE cplx mid(At at, cplx v) const { return cmul(v, turn((float)frequency(at.f) * at.t)); }

	/* Two moves along an axis, one after the other. */
	Moving operator+(const Moving& b) const
	{
		Moving m = *this;

		m.k0 += b.k0;
		m.k1 += b.k1;
		m.k2 += b.k2;
		return m;
	}

	void beside(const Moving&) {}	/* the items of a group move alike */
	MRLANG_DEVICE void go(const Moving&, size_t) {}
};

#define MRLANG_LISTED 4

/* The most images a matrix holds in a pass of its own.  One in the innermost pass holds whole
 * lines of them (`MRLANG_LINES_MOST`). */
#define MRLANG_ANY_MOST 64

struct List {

	Listed f0, f1, f2, f3;
	unsigned n;

	/* The fields come as values, read whether there is such a weight or not: read under
	 * the condition, the compiler joins the reads of several into one through a chosen
	 * address, and the list goes to the thread's stack. */
	MRLANG_DEVICE cplx operator()(cplx v, unsigned image, unsigned a, unsigned b, unsigned c) const
	{
#ifdef MRLANG_LINES_LIBRARY
		for (const Listed* const l : { &f0, &f1, &f2, &f3 })
			if ((l - &f0 < (ptrdiff_t)n) && (compose::PHASES == l->kind)) {

				const Moving m(*l);
				const unsigned f = (0 == m.axis) ? a : (1 == m.axis) ? b : c;

				v = cmul(v, Moving::turn((float)m.frequency(f) * m.line(a, b, c)));
			}
#endif
		const Listed l0 = f0, l1 = f1, l2 = f2, l3 = f3;
		const unsigned many = n;

		if (0 == many)
			return v;

		v = weighed(v, l0.w + (ptrdiff_t)image * l0.step, l0.at(a, b, c), l0.kind);

		if (1 == many)
			return v;

		v = weighed(v, l1.w + (ptrdiff_t)image * l1.step, l1.at(a, b, c), l1.kind);

		if (many > 2) v = weighed(v, l2.w + (ptrdiff_t)image * l2.step, l2.at(a, b, c), l2.kind);
		if (many > 3) v = weighed(v, l3.w + (ptrdiff_t)image * l3.step, l3.at(a, b, c), l3.kind);
		return v;
	}

	/* From the weights of item 0 to those of item i, `b` being item 1's. */
	/* The same for images i, i + 1, ... of the group. */
	List from(unsigned i) const
	{
		List l = *this;

		l.f0.w += i * f0.step;
		l.f1.w += i * f1.step;
		l.f2.w += i * f2.step;
		l.f3.w += i * f3.step;
		return l;
	}
	void beside(const List& b)
	{
		f0.step = b.f0.w - f0.w;
		f1.step = b.f1.w - f1.w;
		f2.step = b.f2.w - f2.w;
		f3.step = b.f3.w - f3.w;
	}
	MRLANG_DEVICE void go(const List& b, size_t i)
	{
		stepped(f0.w, f0.w, b.f0.w, i);
		stepped(f1.w, f1.w, b.f1.w, i);
		stepped(f2.w, f2.w, b.f2.w, i);
		stepped(f3.w, f3.w, b.f3.w, i);
	}
};

/* An image that is the sum of `many` as it is loaded, each times a number, or goes to that many
 * (compose::Row). */
struct Rowed {

	const char* w;
	ptrdiff_t next;		/* bytes to the next number */
	ptrdiff_t each;		/* to the next image */
	unsigned kind, many;	/* none: 0 */
};

/* An image of an array, or a group of them, and the weights it is read or written with.
 * Along the axis of a transform it begins at `from` of the line. */
struct Side {

	cplx* p;
	size_t image;		/* to the next of a group */
	unsigned e1, e2;	/* entries of a plane and of a row */
	unsigned from, n;
	unsigned adds;
	List w;
	unsigned lacks = 0;	/* of a pair: 1 the first image, 2 the second */
	Rowed row = { nullptr, 0, 0, 0, 0 };

	MRLANG_BOTH_MEMBER size_t at(unsigned a, unsigned b, unsigned c) const { return ((size_t)a * e1 + b) * e2 + c; }
	void beside(const Side& b)
	{
		image = (size_t)(b.p - p);
		w.beside(b.w);
	}
	MRLANG_DEVICE void go(const Side& b, size_t i)
	{
		stepped(p, p, b.p, i);
		w.go(b.w, i);

		if (i > 0)
			adds = b.adds;	/* what the first one wrote is there */
	}
};

/* A store that is not the last at its place, or whose answer nobody asked a sum of. */
struct Nothing {

	MRLANG_DEVICE bool full(cplx&) const { return true; }
	MRLANG_DEVICE unsigned adds(unsigned own) const { return own; }
	MRLANG_DEVICE double operator()(const cplx*, cplx&) const { return 0.; }
	MRLANG_DEVICE void total(double, double*, size_t, unsigned, unsigned) const {}
};

/* The store that makes an answer whole: a solver's sums in it (`Ends`, lines.cuh).  `q`: where
 * the answer begins. */
struct Ending {

	const Last& last;
	cplx* q;
	bool now;

	MRLANG_DEVICE bool full(cplx&) const { return true; }
	MRLANG_DEVICE unsigned adds(unsigned own) const { return own; }
	MRLANG_DEVICE double operator()(const cplx* to, cplx& v) const { return now ? last((size_t)(to - q), v) : 0.; }
	MRLANG_DEVICE void total(double sum, double* room, size_t block, unsigned tid, unsigned nthreads) const
	{
		if (now)
			last.total(sum, room, block, tid, nthreads);
	}
};

/* What a block keeps in shared memory while it goes over the coils, so that it reads an image
 * once and writes their sum once: a thread takes the same places in the same order for each
 * coil, so its values follow one another.  `image` may be null: read again for each. */
struct Keeper {

	Ending end;
	cplx *sums, *image;
	unsigned apart, before;	/* the block's threads; whether the sum is added to what is there */
	bool first, whole;	/* coil */
	mutable unsigned stored, loaded;

	MRLANG_DEVICE cplx operator()(const cplx* from) const
	{
		if (nullptr == image)
			return *from;

		cplx& kept = image[apart * loaded++];

		if (first)
			kept = *from;

		return kept;
	}
	/* Takes a coil's value, and says whether it is now that of all. */
	MRLANG_DEVICE bool full(cplx& v) const
	{
		cplx& sum = sums[apart * stored++];

		v = first ? v : cadd(sum, v);

		if (!whole)
			sum = v;

		return whole;
	}
	MRLANG_DEVICE unsigned adds(unsigned) const { return whole ? before : 0; }
	MRLANG_DEVICE double operator()(const cplx* to, cplx& v) const { return end(to, v); }
	MRLANG_DEVICE void total(double sum, double* room, size_t block, unsigned tid, unsigned nthreads) const { end.total(sum, room, block, tid, nthreads); }
};

/* How a value of the image is read. */
struct Direct {

	MRLANG_DEVICE cplx operator()(const cplx* from) const { return *from; }
};

template <class Line, class End>
MRLANG_DEVICE cplx loaded_by(const Line& line, unsigned j, unsigned row, unsigned col, const End&) { return line.load(0, j, row, col); }
template <class Line>
MRLANG_DEVICE cplx loaded_by(const Line& line, unsigned j, unsigned row, unsigned col, const Keeper& keeper) { return line.load_by(j, row, col, keeper); }

/* A pass whose stores end like that. */
template <class Op, class End = Ending>
struct Finishing {

	const Op& f;
	End end;

	MRLANG_DEVICE cplx load(size_t g, unsigned line, unsigned row, unsigned col) const { return f.load(g, line, row, col); }
	MRLANG_DEVICE double store(size_t, cplx v, unsigned line, unsigned row, unsigned col) const { return f.store_then(v, line, row, col, end); }
	MRLANG_DEVICE const End& last(void) const { return end; }
};

template <class Op, class End>
struct asks<Finishing<Op, End>> : asks<Op> {};

template <bool LOADS, class Op, class End, class Run>
MRLANG_DEVICE void settled(const Finishing<Op, End>& op, const Run& run)
{
	settled<LOADS>(op.f, [&](const auto& f) { run(Finishing<std::decay_t<decltype(f)>, End>{ f, op.end }); });
}

/* A transform along axis AX of an image.  Places are counted over lines of the transform's
 * length, whatever part of them is kept. */
template <int AX>
struct AnyLine {

	static constexpr int axis = AX;

	Side in, out;
	unsigned d1, d2;	/* of the image as the pass counts it */
	cplx scale;
	unsigned item;

	MRLANG_DEVICE cplx load(size_t, unsigned line, unsigned row, unsigned col) const
	{
		if (0 == AX) return take(line, row, col);
		if (1 == AX) return take(row, line, col);
		return take(line, row, col);
	}

	MRLANG_DEVICE void store(size_t, cplx v, unsigned line, unsigned row, unsigned col) const
	{
		if (0 == AX) put(v, line, row, col);
		else if (1 == AX) put(v, row, line, col);
		else put(v, line, row, col);
	}

	template <class Read>
	MRLANG_DEVICE cplx load_by(unsigned line, unsigned row, unsigned col, const Read& read) const
	{
		return take((1 == AX) ? row : line, (1 == AX) ? line : row, col, read);
	}

	MRLANG_DEVICE cplx take(unsigned a, unsigned b, unsigned c) const { return take(a, b, c, Direct{}); }
	template <class Read>
	MRLANG_DEVICE cplx take(unsigned a, unsigned b, unsigned c, const Read& read) const
	{
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;

		j -= in.from;

		if (j >= in.n)
			return czero();

		return in.w(read(in.p + in.at(a, b, c) + item * in.image), item, a, b, c);
	}

	/* `weigh(list, value, item, place)`: how the weights are put on; `end`: what is done with
	 * what is written, and gives a part of a sum (`Ending`). */
	template <class Weigh, class End>
	MRLANG_DEVICE double given(cplx v, unsigned a, unsigned b, unsigned c, const Weigh& weigh, const End& end) const
	{
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;

		j -= out.from;

		if (j >= out.n)
			return 0.;

		v = weigh(out.w, v, item, a, b, c);

		if (!end.full(v))
			return 0.;

		v = cmul(v, scale);	/* of the sum, where a block keeps one: all its coils have the same */

		cplx* const to = out.p + out.at(a, b, c) + item * out.image;

		v = end.adds(out.adds) ? cadd(*to, v) : v;

		const double sum = end(to, v);

		*to = v;
		return sum;
	}

	static MRLANG_DEVICE cplx any(const List& w, cplx v, unsigned item, unsigned a, unsigned b, unsigned c) { return w(v, item, a, b, c); }
	MRLANG_DEVICE void put(cplx v, unsigned a, unsigned b, unsigned c) const { given(v, a, b, c, any, Nothing{}); }
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned line, unsigned row, unsigned col, const End& end) const
	{
		return given(v, (1 == AX) ? row : line, (1 == AX) ? line : row, col, any, end);
	}

	/* A pass has one image, so the steps to the next of a group are those to the next item:
	 * where it lies is found from its number, and takes no register for every pointer. */
	void beside(const AnyLine& b) { in.beside(b.in); out.beside(b.out); }
	MRLANG_DEVICE void go(const AnyLine& b, size_t i)
	{
		item = (unsigned)i;
		out.adds = (i > 0) ? b.out.adds : out.adds;
	}

	/* To where the `i`-th begins of those that `b` is the second of, with items of its own. */
	MRLANG_DEVICE void move(const AnyLine& b, size_t i)
	{
		in.go(b.in, i);
		out.go(b.out, i);
	}

	/* From the place alone. */
	MRLANG_DEVICE cplx load(size_t g) const
	{
		return take((unsigned)(g / d2 / d1), (unsigned)(g / d2 % d1), (unsigned)(g % d2));
	}
	MRLANG_DEVICE void store(size_t g, cplx v) const
	{
		put(v, (unsigned)(g / d2 / d1), (unsigned)(g / d2 % d1), (unsigned)(g % d2));
	}

#ifdef MRLANG_LINES_LIBRARY
	void load_many(size_t g, size_t n, cplx* v) const;
	void store_many(size_t g, size_t n, const cplx* v) const;
	/* From a place on, times a number `h` on the way. */
	void load_at(unsigned a, unsigned b, unsigned c, size_t n, cplx* v, float h) const;
	void store_at(unsigned a, unsigned b, unsigned c, size_t n, const cplx* v, float h) const;
#endif
};

template <int AX>
struct asks<AnyLine<AX>> : std::true_type {};

/* `AnyLine` with one weight on this side at most, stored as K says.  With the kind asked at every
 * value a choice lies between any two reads, and a card waits for one before it asks for
 * the next: the way in of a volume of 256^3 took 5.90 ms for 3.56 (A40), the same
 * number of blocks, threads and bytes. */
template <int AX, unsigned K>
struct KnownLine {

	const AnyLine<AX>& f;

	static MRLANG_DEVICE cplx once(const List& w, cplx v, unsigned item, unsigned a, unsigned b, unsigned c)
	{
		if constexpr (compose::AS_IT_IS == K)
			return v;
		else
			return weighed(v, w.f0.w + (ptrdiff_t)item * w.f0.step, w.f0.at(a, b, c), K);
	}
	/* Beyond what is there the first place is read and dropped: all threads read the same
	 * one, and no choice is left. */
	MRLANG_DEVICE cplx load(size_t, unsigned line, unsigned row, unsigned col) const { return load_by(line, row, col, Direct{}); }
	template <class Read>
	MRLANG_DEVICE cplx load_by(unsigned line, unsigned row, unsigned col, const Read& read) const
	{
		unsigned a = (1 == AX) ? row : line, b = (1 == AX) ? line : row, c = col;
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;
		const bool there = j - f.in.from < f.in.n;

		j = there ? j - f.in.from : 0;

		const cplx v = once(f.in.w, read(f.in.p + f.in.at(a, b, c) + f.item * f.in.image), f.item, a, b, c);

		return { there ? v.x : 0.f, there ? v.y : 0.f };
	}
	MRLANG_DEVICE void store(size_t, cplx v, unsigned line, unsigned row, unsigned col) const
	{
		store_then(v, line, row, col, Nothing{});
	}
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned line, unsigned row, unsigned col, const End& end) const
	{
		return f.given(v, (1 == AX) ? row : line, (1 == AX) ? line : row, col, once, end);
	}
};

/* `run` with the operation that knows; false where there are more weights. */
template <class Make, class Run>
MRLANG_DEVICE bool by_weight(const List& w, const Make& make, const Run& run)
{
	switch ((0 == w.n) ? (unsigned)compose::AS_IT_IS : (1 == w.n) ? w.f0.kind : ~0u) {
	case compose::COMPLEX: run(make(std::integral_constant<unsigned, compose::COMPLEX>{})); return true;
	case compose::COMPLEX + 1: run(make(std::integral_constant<unsigned, compose::COMPLEX + 1>{})); return true;
	case compose::REALS: run(make(std::integral_constant<unsigned, compose::REALS>{})); return true;
	case compose::BF16: run(make(std::integral_constant<unsigned, compose::BF16>{})); return true;
	case compose::PAIRS: run(make(std::integral_constant<unsigned, compose::PAIRS>{})); return true;
	case compose::PAIRS + 1: run(make(std::integral_constant<unsigned, compose::PAIRS + 1>{})); return true;
	case compose::AS_IT_IS: run(make(std::integral_constant<unsigned, compose::AS_IT_IS>{})); return true;
	case compose::SQUARES: run(make(std::integral_constant<unsigned, compose::SQUARES>{})); return true;
	case compose::BF16_SQUARES: run(make(std::integral_constant<unsigned, compose::BF16_SQUARES>{})); return true;
	default: return false;
	}
}

template <bool LOADS, int AX, class Run>
MRLANG_DEVICE void settled(const AnyLine<AX>& op, const Run& run)
{
	if (!by_weight(LOADS ? op.in.w : op.out.w, [&](auto known) { return KnownLine<AX, decltype(known)::value>{ op }; }, run))
		run(op);
}

/* `AnyLine` whose image is a sum of several, or goes to several. */
template <int AX>
struct RowedLine {

	const AnyLine<AX>& f;

	MRLANG_DEVICE cplx load(size_t, unsigned line, unsigned row, unsigned col) const { return load_by(line, row, col, Direct{}); }
	/* Such an image is not kept from coil to coil: the coils of one have it made before. */
	template <class Read>
	MRLANG_DEVICE cplx load_by(unsigned line, unsigned row, unsigned col, const Read&) const
	{
		unsigned a = (1 == AX) ? row : line, b = (1 == AX) ? line : row, c = col;
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;

		j -= f.in.from;

		if (j >= f.in.n)
			return czero();

		const cplx* const from = f.in.p + f.in.at(a, b, c) + f.item * f.in.image;
		const Rowed& r = f.in.row;
		cplx sum = czero();

		of_kind(r.kind, [&](auto known) {

			for (unsigned k = 0; k < r.many; k++)
				sum = cadd(sum, weighed(from[(ptrdiff_t)k * r.each], r.w + (ptrdiff_t)k * r.next, 0, decltype(known)::value));
		});

		return f.in.w(sum, f.item, a, b, c);
	}
	MRLANG_DEVICE void store(size_t, cplx v, unsigned line, unsigned row, unsigned col) const
	{
		unsigned a = (1 == AX) ? row : line, b = (1 == AX) ? line : row, c = col;
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;

		j -= f.out.from;

		if (j >= f.out.n)
			return;

		cplx* const to = f.out.p + f.out.at(a, b, c) + f.item * f.out.image;
		const Rowed& r = f.out.row;

		v = cmul(f.out.w(v, f.item, a, b, c), f.scale);

		of_kind(r.kind, [&](auto known) {

			for (unsigned k = 0; k < r.many; k++) {

				cplx* const at = to + (ptrdiff_t)k * r.each;
				const cplx w = weighed(v, r.w + (ptrdiff_t)k * r.next, 0, decltype(known)::value);

				*at = (0 != f.out.adds) ? cadd(*at, w) : w;
			}
		});
	}
	/* No sums: nobody asks for them where there are several images. */
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned line, unsigned row, unsigned col, const End&) const
	{
		store(0, v, line, row, col);
		return 0.;
	}
};

/* A line with a row where it loads, stores, or both.  A type of its own: as one more way of an
 * `AnyLine` it gave the kernels of all others 120 to 900 bytes of a stack. */
template <int AX>
struct AnyRows : AnyLine<AX> {};

template <int AX>
struct asks<AnyRows<AX>> : std::true_type {};

template <bool LOADS, int AX, class Run>
MRLANG_DEVICE void settled(const AnyRows<AX>& op, const Run& run)
{
	if (0 != (LOADS ? op.in : op.out).row.many)
		run(RowedLine<AX>{ op });
	else if (0 == (LOADS ? op.in : op.out).w.n)
		run(KnownLine<AX, compose::AS_IT_IS>{ op });
	else
		run(static_cast<const AnyLine<AX>&>(op));
}

/* The weights are read by the list, a kind asked for at every value.  Unrolled over samples or
 * items that is code of a MiB and more than 255 registers (ptxas -v, sm_86), so then one goes
 * after the other. */
enum { MIXED = ~0u };

/* The samples of each place of a short grid, which has some at all of them (compose::Place). */
struct Gathered {

	const int *start, *entries;	/* no start, where it stores: one sample a place, in their order */
	unsigned t0, t1, t2;	/* the place in the table: a step along each axis */
	Divisor r1, r2;		/* extents of the samples along the axes of the table, 1 along others */
	unsigned most;		/* samples of a place */
	const int* others;	/* samples that no place goes to, `each` for a place, which get zeros */
	unsigned each;		/* 0: nobody writes those here */

	MRLANG_DEVICE size_t which(unsigned a, unsigned b, unsigned c) const { return ((size_t)a * t0 + (size_t)b * t1) + (size_t)c * t2; }
	/* Its samples where it stores: how many, and the first of them. */
	MRLANG_DEVICE int samples(size_t which, int& from) const
	{
		if (nullptr == start) {

			from = (int)which;
			return 1;
		}

		from = start[which];
		return start[which + 1] - from;
	}
	/* Sample number `entry` of a place, which is given and goes to that of the sample. */
	MRLANG_DEVICE void sample(int entry, unsigned& a, unsigned& b, unsigned& c) const { at(entries[entry], a, b, c); }
	MRLANG_DEVICE void at(int sample, unsigned& a, unsigned& b, unsigned& c) const
	{
		/* Some samples a value, so no division: one is some twenty instructions. */
		unsigned x, y;
		const unsigned first = r1.few(r2.few((unsigned)sample, x), y);

		c = (0 != t2) ? x : c;
		b = (0 != t1) ? y : b;
		a = (0 != t0) ? first : a;
	}
};

/* `AnyLine` that adds up the samples of its places as it loads (FALLS), or takes its places back
 * to the samples as it stores (RISES).  `from` and `n` of the line's sides are those of its
 * places; the weights are the samples'. */
template <int AX, bool FALLS, bool RISES>
struct AnyGathering {

	static constexpr int axis = AX;

	AnyLine<AX> line;
	Gathered fall, rise;

	MRLANG_DEVICE cplx load(size_t g, unsigned j, unsigned row, unsigned col) const { return line.load(g, j, row, col); }
	template <class Read>
	MRLANG_DEVICE cplx load_by(unsigned j, unsigned row, unsigned col, const Read& read) const { return line.load_by(j, row, col, read); }
	MRLANG_DEVICE void store(size_t g, cplx v, unsigned j, unsigned row, unsigned col) const { line.store(g, v, j, row, col); }
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned j, unsigned row, unsigned col, const End& end) const { return line.store_then(v, j, row, col, end); }

	void beside(const AnyGathering& b) { line.beside(b.line); }
	MRLANG_DEVICE void go(const AnyGathering& b, size_t i) { line.go(b.line, i); }
	MRLANG_DEVICE void move(const AnyGathering& b, size_t i) { line.move(b.line, i); }
};

template <int AX> using AnyFalling = AnyGathering<AX, true, false>;
template <int AX> using AnyRising = AnyGathering<AX, false, true>;
template <int AX> using AnyBetween = AnyGathering<AX, true, true>;

/* Its way in or out, M samples at a time, each with one weight stored as K says and with MORE a
 * complex number beside it (the phase of a shift), or with K = MIXED a list of them. */
template <int AX, unsigned K, bool MORE, unsigned M>
struct Gathers {

	const AnyLine<AX>& f;
	const Gathered& t;

	/* A weight as it is stored, or its conjugate. */
	template <unsigned KIND>
	static MRLANG_DEVICE cplx one(const Listed& w, unsigned item, unsigned a, unsigned b, unsigned c)
	{
		const cplx u = weighed({ 1.f, 0.f }, w.w + (ptrdiff_t)item * w.step, w.at(a, b, c), KIND);

		return { u.x, (0 != (w.kind & 1u)) ? -u.y : u.y };
	}
	static MRLANG_DEVICE cplx weigh(const List& w, cplx v, unsigned item, unsigned a, unsigned b, unsigned c)
	{
		if constexpr (MIXED == K) {

			return w(v, item, a, b, c);

		} else {

			if constexpr (compose::AS_IT_IS != K)
				v = cmul(v, one<K>(w.f0, item, a, b, c));

			if constexpr (MORE)
				v = cmul(v, one<compose::COMPLEX>(w.f1, item, a, b, c));

			return v;
		}
	}

	/* Where there are fewer samples the first is read once more and counts nothing, and so
	 * for places beyond what is there: no choice lies between two reads. */
	MRLANG_DEVICE cplx load(size_t, unsigned line, unsigned row, unsigned col) const { return load_by(line, row, col, Direct{}); }
	template <class Read>
	MRLANG_DEVICE cplx load_by(unsigned line, unsigned row, unsigned col, const Read& read) const
	{
		unsigned a = (1 == AX) ? row : line, b = (1 == AX) ? line : row, c = col;
		unsigned& j = (0 == AX) ? a : b;
		const bool there = j - f.in.from < f.in.n;

		j = there ? j - f.in.from : 0;

		const size_t which = t.which(a, b, c);
		const int from = t.start[which], n = t.start[which + 1] - from;
		cplx sum = czero();

		for (int done = 0; done < n; done += (int)M) {

			cplx v[M];

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++) {

				const bool some = done + (int)m < n;
				unsigned x = a, y = b, z = c;

				t.sample(from + (some ? done + (int)m : 0), x, y, z);
				v[m] = cscale(weigh(f.in.w, read(f.in.p + f.in.at(x, y, z) + f.item * f.in.image), f.item, x, y, z), some ? 1.f : 0.f);
			}

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++)
				sum = cadd(sum, v[m]);
		}

		return { there ? sum.x : 0.f, there ? sum.y : 0.f };
	}

	MRLANG_DEVICE void store(size_t, cplx v, unsigned line, unsigned row, unsigned col) const { store_then(v, line, row, col, Nothing{}); }

	/* No solver's sums (`answers`): with them the loop over the samples spills 1.6 KiB. */
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned line, unsigned row, unsigned col, const End& end) const
	{
		unsigned a = (1 == AX) ? row : line, b = (1 == AX) ? line : row, c = col;
		unsigned& j = (0 == AX) ? a : b;

		j -= f.out.from;

		if (j >= f.out.n)
			return 0.;

		const size_t which = t.which(a, b, c);
		int from;
		const int n = t.samples(which, from);

		const bool adds = 0 != end.adds(f.out.adds);

		v = cmul(v, f.scale);

		for (int done = 0; done < n; done += (int)M) {

			cplx u[M], was[M];
			cplx* to[M];

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++) {

				const bool some = done + (int)m < n;
				unsigned x = a, y = b, z = c;

				t.sample(from + (some ? done + (int)m : 0), x, y, z);
				to[m] = f.out.p + f.out.at(x, y, z) + f.item * f.out.image;
				u[m] = weigh(f.out.w, v, f.item, x, y, z);
				was[m] = adds ? *to[m] : czero();
			}

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++)
				if ((done + (int)m < n) && end.full(u[m]))
					*to[m] = cadd(was[m], u[m]);
		}

		for (unsigned m = 0; m < t.each; m++) {

			const int entry = t.others[which * t.each + m];

			if (entry < 0)
				break;

			unsigned x = a, y = b, z = c;

			t.at(entry, x, y, z);
			f.out.p[f.out.at(x, y, z) + f.item * f.out.image] = czero();
		}

		return 0.;
	}
};

/* A place of several samples is as many reads as a thread waits for at once. */
template <int AX, bool FALLS, bool RISES>
struct asks<AnyGathering<AX, FALLS, RISES>> : std::true_type {};
template <int AX, unsigned K, bool MORE, unsigned M>
struct asks<Gathers<AX, K, MORE, M>> : std::integral_constant<bool, (M > 1) || (MIXED == K)> {};

template <bool LOADS, int AX, bool FALLS, bool RISES, class Run>
MRLANG_DEVICE void settled(const AnyGathering<AX, FALLS, RISES>& op, const Run& run)
{
	if constexpr (LOADS ? FALLS : RISES) {

		const AnyLine<AX>& f = op.line;
		const List& w = LOADS ? f.in.w : f.out.w;
		const Gathered& t = LOADS ? op.fall : op.rise;

		const auto with = [&](auto known, auto more) {

			if (1 == t.most)
				run(Gathers<AX, decltype(known)::value, decltype(more)::value, 1>{ f, t });
			else
				run(Gathers<AX, decltype(known)::value, decltype(more)::value, 4>{ f, t });
		};
		const std::integral_constant<unsigned, compose::COMPLEX> whole{};
		const std::integral_constant<unsigned, compose::PAIRS> half{};
		const bool more = (2 == w.n) && (compose::COMPLEX == (w.f1.kind & ~1u));

		if (0 == w.n)
			with(std::integral_constant<unsigned, compose::AS_IT_IS>{}, std::false_type{});
		else if ((1 == w.n) && (compose::COMPLEX == (w.f0.kind & ~1u)))
			with(whole, std::false_type{});
		else if ((1 == w.n) && (compose::PAIRS == (w.f0.kind & ~1u)))
			with(half, std::false_type{});
		else if (more && (compose::COMPLEX == (w.f0.kind & ~1u)))
			with(whole, std::true_type{});
		else if (more && (compose::PAIRS == (w.f0.kind & ~1u)))
			with(half, std::true_type{});
		else
			run(Gathers<AX, MIXED, false, 1>{ f, t });

	} else {

		settled<LOADS>(op.line, run);
	}
}

/* The matrices of a place are found by a step along each axis or, kept only where they are
 * not zero, in a table: of every place, or of the run that is kept of a line (`Mix`). */
struct Table {

	static constexpr size_t NOWHERE = ~(size_t)0;

	const char* p;
	ptrdiff_t row, column;	/* bytes */
	unsigned s0, s1, s2;
	unsigned kind, packed;
	const int* kept;
	unsigned line, begin;	/* of a table of runs */

	MRLANG_DEVICE unsigned along(void) const { return (nullptr != kept) ? 1 : s2; }

	/* `v` times the entry of row `i` and column `j`. */
	MRLANG_DEVICE cplx operator()(cplx v, unsigned i, unsigned j, size_t k) const
	{
		if (0 == packed)
			return weighed(v, p + (ptrdiff_t)i * row + (ptrdiff_t)j * column, k, kind);

		const unsigned lo = (i < j) ? i : j, hi = (i < j) ? j : i;

		return weighed(v, p + (ptrdiff_t)(lo + hi * (hi + 1) / 2) * row, k, ((i > j) && (compose::REALS != kind) && (compose::BF16 != kind)) ? kind ^ 1u : kind);
	}
	MRLANG_DEVICE size_t at(unsigned a, unsigned b, unsigned c) const
	{
		const size_t k = (size_t)a * s0 + (size_t)b * s1 + (size_t)c * s2;

		if (nullptr == kept)
			return k;

		if (0 == line)
			return (kept[k] < 0) ? NOWHERE : (size_t)kept[k];

		const unsigned run = (unsigned)kept[k + 1], first = run & 0xffff;
		const unsigned to = c + begin, e = (to < first) ? to + line - first : to - first;

		return (e < run >> 16) ? (size_t)kept[k] + e : NOWHERE;
	}

	/* Row `i` times the `many` images `v`, `S` apart. */
	template <unsigned R>
	MRLANG_DEVICE cplx row_times(const cplx* v, unsigned S, unsigned i, unsigned many, size_t k) const
	{
		const unsigned count = (0 != R) ? R : many;
		cplx s = czero();

		if (0 != packed) {

			MRLANG_UNROLL
			for (unsigned j = 0; j < count; j++)
				s = cadd(s, (*this)(v[j * S], i, j, k));

			return s;
		}

		const char* const from = p + (ptrdiff_t)i * row;
		const ptrdiff_t next = column;

		of_kind(kind, [&](auto known) {

			s = row_of<R, decltype(known)::value>(v, S, from, next, count, k);
		});
		return s;
	}

	/* The same where the kind is known: a row that begins at `from`. */
	template <unsigned R, unsigned K>
	static MRLANG_DEVICE cplx row_of(const cplx* v, unsigned S, const char* from, ptrdiff_t next, unsigned many, size_t k)
	{
		const unsigned count = (0 != R) ? R : many;
		const char* at = from + k * SIZE<K>;
		cplx s = czero();

		MRLANG_UNROLL
		for (unsigned j = 0; j < count; j++, at += next)
			s = cadd(s, weighed(v[j * S], at, 0, K));

		return s;
	}
	template <unsigned R, unsigned K>
	static MRLANG_DEVICE void column_of(cplx v, const char* from, ptrdiff_t next, unsigned many, size_t k, cplx* to)
	{
		const unsigned count = (0 != R) ? R : many;
		const char* at = from + k * SIZE<K>;

		MRLANG_UNROLL
		for (unsigned i = 0; i < count; i++, at += next)
			to[i] = cadd(to[i], weighed(v, at, 0, K));
	}

	/* Column `j` times `v`, added to the `many` images `to`. */
	template <unsigned R>
	MRLANG_DEVICE void column_adds(cplx v, unsigned j, unsigned many, size_t k, cplx* to) const
	{
		const unsigned count = (0 != R) ? R : many;

		if (0 != packed) {

			MRLANG_UNROLL
			for (unsigned i = 0; i < count; i++)
				to[i] = cadd(to[i], (*this)(v, i, j, k));

			return;
		}

		const char* const from = p + (ptrdiff_t)j * column;
		const ptrdiff_t next = row;

		of_kind(kind, [&](auto known) {

			column_of<R, decltype(known)::value>(v, from, next, count, k, to);
		});
	}

	/* All of a packed one of R rows: `lo + hi (hi + 1) / 2` and which half are constants. */
	template <unsigned R>
	MRLANG_DEVICE void packed_times(const cplx* v, cplx* to, size_t k) const
	{
		of_kind(kind, [&](auto known) { triangle_of<R, decltype(known)::value>(v, to, k); });
	}
	template <unsigned R, unsigned K>
	MRLANG_DEVICE void triangle_of(const cplx* v, cplx* to, size_t k) const
	{
		constexpr bool PLAIN = (compose::REALS == K) || (compose::BF16 == K);
		const ptrdiff_t next = row;
		const char* at = p + k * SIZE<K>;

		MRLANG_UNROLL
		for (unsigned i = 0; i < R; i++)
			to[i] = czero();

		MRLANG_UNROLL
		for (unsigned hi = 0; hi < R; hi++) {

			MRLANG_UNROLL
			for (unsigned lo = 0; lo <= hi; lo++, at += next) {

				to[lo] = cadd(to[lo], weighed(v[hi], at, 0, K));

				if (lo != hi)
					to[hi] = cadd(to[hi], weighed(v[lo], at, 0, PLAIN ? K : K ^ 1u));
			}
		}
	}
};

/* The matrix of a place as a sum of a few that all places share, times weights of the place
 * (compose::Blend): an entry is made where it is used.  The cubic between neighbours is that
 * of a field, one real number a place. */
struct Blended : Table {

	compose::Blend from;

	struct Weights {

		unsigned first, n;	/* matrices */
		float h[4];
	};

	Blended() = default;
	Blended(const Table& t, const compose::Blend& b) : Table(t), from(b) {}

	MRLANG_DEVICE Weights weights(size_t k) const
	{
		Weights w = { 0, (unsigned)from.count, {} };

		if (0 != from.next)
			return w;

		/* Beyond the ends the matrix stays that of the end. */
		const float last = (float)(from.count - 1);
		float at = (reinterpret_cast<const float*>(from.data)[k] - from.first) * from.by;

		at = (at >= 0.f) ? at : 0.f;
		at = (at < last) ? at : last;

		const unsigned cell = (at >= 1.f) ? (unsigned)at - 1 : 0, most = (unsigned)from.count - 4;

		w.first = (cell < most) ? cell : most;
		w.n = 4;

		const float t = at - (float)(w.first + 1);

		w.h[0] = -t * (t - 1.f) * (t - 2.f) * (1.f / 6.f);
		w.h[1] = (t + 1.f) * (t - 1.f) * (t - 2.f) * 0.5f;
		w.h[2] = -(t + 1.f) * t * (t - 2.f) * 0.5f;
		w.h[3] = (t + 1.f) * t * (t - 1.f) * (1.f / 6.f);
		return w;
	}

	/* The sum of what lies at `at` in every matrix. */
	MRLANG_DEVICE cplx entry(const char* at, const Weights& w, size_t k) const
	{
		cplx d = czero();

		if (0 == from.next) {

			at += (ptrdiff_t)w.first * from.matrix;

			MRLANG_UNROLL
			for (unsigned n = 0; n < 4; n++, at += from.matrix) {

				const cplx e = *reinterpret_cast<const cplx*>(at);

				d.x += w.h[n] * e.x;
				d.y += w.h[n] * e.y;
			}

			return d;
		}

		const char* h = from.data;

		for (unsigned n = 0; n < w.n; n++, at += from.matrix, h += from.next)
			d = cadd(d, weighed(*reinterpret_cast<const cplx*>(at), h, k, from.number));

		return d;
	}

	/* `v` times that entry or, of an adjoint, its conjugate. */
	MRLANG_DEVICE cplx entry_times(cplx v, const char* at, const Weights& w, size_t k) const
	{
		cplx d = entry(at, w, k);

		d.y = (0 != (kind & 1u)) ? -d.y : d.y;
		return cmul(v, d);
	}
	MRLANG_DEVICE cplx operator()(cplx v, unsigned i, unsigned j, size_t k) const
	{
		return entry_times(v, p + (ptrdiff_t)i * row + (ptrdiff_t)j * column, weights(k), k);
	}
	template <unsigned R>
	MRLANG_DEVICE cplx row_times(const cplx* v, unsigned S, unsigned i, unsigned many, size_t k) const
	{
		const Weights w = weights(k);
		const char* at = p + (ptrdiff_t)i * row;
		cplx s = czero();

		for (unsigned j = 0; j < many; j++, at += column)
			s = cadd(s, entry_times(v[j * S], at, w, k));

		return s;
	}
	template <unsigned R>
	MRLANG_DEVICE void column_adds(cplx v, unsigned j, unsigned many, size_t k, cplx* to) const
	{
		const Weights w = weights(k);
		const char* at = p + (ptrdiff_t)j * column;

		for (unsigned i = 0; i < many; i++, at += row)
			to[i] = cadd(to[i], entry_times(v, at, w, k));
	}
};

/* What happens to the values of a group of images at one place: weights, a matrix or none,
 * weights along its rows and a matrix back, weights. */
template <class M>
struct AcrossOf {

	List before, middle, behind;
	M there, back;
	unsigned count, rows;	/* images, rows of the matrix */
	unsigned matrices;
	Divisor d1, d2;		/* of the image, to find a place from its number */
	cplx scale;

	/* `v` holds the images; `put(i, value)` gets what becomes of them, one after the other.
	 * SQUARE: as many as there were, so that all indices are known when this is compiled
	 * and nothing goes through a thread's own slow memory. */
	template <unsigned R, bool SQUARE, class Put>
	MRLANG_DEVICE void apply(cplx* v, unsigned a, unsigned b, unsigned c, Put put) const
	{
		const unsigned many = (0 != R) ? R : count;
		const auto last = [&](cplx x, unsigned i) { put(i, cmul(behind(x, i, a, b, c), scale)); };

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			v[j] = before(v[j], j, a, b, c);

		if (0 == matrices) {

			MRLANG_UNROLL
			for (unsigned j = 0; j < many; j++)
				last(middle(v[j], j, a, b, c), j);

			return;
		}

		const size_t k = there.at(a, b, c);

		if (Table::NOWHERE == k) {	/* packed, and by itself */

			MRLANG_UNROLL
			for (unsigned j = 0; j < many; j++)
				last(czero(), j);

			return;
		}

		if (1 == matrices) {

			if constexpr (R > 1)
				if (0 != there.packed) {

					cplx s[R];

					there.template packed_times<R>(v, s, k);

					MRLANG_UNROLL
					for (unsigned i = 0; i < R; i++)
						last(s[i], i);

					return;
				}

			if constexpr (SQUARE && (0 != R)) {

				MRLANG_UNROLL
				for (unsigned i = 0; i < R; i++)
					last(there.template row_times<R>(v, 1, i, R, k), i);

			} else {

				for (unsigned i = 0; i < rows; i++)
					last(there.template row_times<R>(v, 1, i, many, k), i);
			}

			return;
		}

		const size_t l = back.at(a, b, c);
		cplx sum[(0 != R) ? R : MRLANG_LINES_MOST];

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			sum[j] = czero();

		for (unsigned i = 0; i < rows; i++) {

			const cplx s = middle(there.template row_times<R>(v, 1, i, many, k), i, a, b, c);

			back.template column_adds<R>(s, i, many, l, sum);
		}

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			last(sum[j], j);
	}

	MRLANG_DEVICE unsigned place(size_t g, unsigned& b, unsigned& c) const { return (unsigned)d1(d2(g, c), b); }

	void beside(const AcrossOf&) {}
	MRLANG_DEVICE void go(const AcrossOf& b, size_t i)
	{
		before.go(b.before, i);
		middle.go(b.middle, i);
		behind.go(b.behind, i);
		stepped(there.p, there.p, b.there.p, i);
		stepped(there.kept, there.kept, b.there.kept, i);
		stepped(back.p, back.p, b.back.p, i);
	}

#ifdef MRLANG_LINES_LIBRARY
	void run(const cplx* from, size_t F, cplx* room, size_t S, cplx* to, size_t D, unsigned a, unsigned b, unsigned c, size_t n) const;
	void mix(size_t g, cplx* v) const;
	void mix_run(size_t g, cplx* row, size_t S, size_t n) const;
#endif
};
using Across = AcrossOf<Table>;

#ifndef MRLANG_LINES_LIBRARY

/* The frequency f of line b of plane a. */
struct Frequency {

	unsigned a, b, f;

	MRLANG_DEVICE Frequency operator+(unsigned k) const { return { a, b, f + k }; }
};

/* The same where a line goes along the outermost axis. */
struct Plane {

	Frequency k;

	MRLANG_DEVICE Frequency operator+(unsigned a) const { return { a, k.b, k.f }; }
};

/* `Across` for one image and no matrix, the most frequent innermost pass.  A kernel has the
 * registers of its hungriest way through, so the matrices would cost these passes half of
 * the threads that run at once.
 *
 * `compose::plan` puts no more than MRLANG_LISTED weights between a transform and its adjoint. */
struct Weighing {

	List w;
	Divisor d1;
	cplx scale;
	unsigned item;

	MRLANG_DEVICE size_t of_row(size_t row) const { return of_line(d1, row); }
	MRLANG_DEVICE Frequency start(size_t line) const { return { (unsigned)(line >> 32), (unsigned)line, 0 }; }
	MRLANG_DEVICE cplx mid(Frequency k, cplx v) const
	{
		return cmul(w(v, item, k.a, k.b, k.f), scale);
	}

	/* Plane and line of a row, in one number. */
	static MRLANG_DEVICE size_t of_line(const Divisor& d1, size_t row)
	{
		unsigned b;
		const size_t a = d1(row, b);

		return (a << 32) | b;
	}

	void beside(const Weighing& b) { w.beside(b.w); }
	MRLANG_DEVICE void go(const Weighing&, size_t i) { item = (unsigned)i; }
};

/* The weights alone, for a kernel that puts every constant into what it stores last: it goes past
 * the transforms and the sum over the coils, and is multiplied once a place, not once a coil. */
struct Unscaled {

	List w;
	unsigned item;

	MRLANG_DEVICE cplx mid(Frequency k, cplx v) const { return w(v, item, k.a, k.b, k.f); }
};

/* `Weighing` or `Unscaled` with one weight at most, stored as K says. */
template <unsigned K, class W>
struct KnownWeighing {

	const W& f;

	MRLANG_DEVICE cplx mid(Frequency k, cplx v) const
	{
		v = KnownLine<2, K>::once(f.w, v, f.item, k.a, k.b, k.f);

		if constexpr (std::is_same_v<Weighing, W>)
			v = cmul(v, f.scale);

		return v;
	}
};

/* The lines of a tile there and back with one weight between, in the last butterflies: eight or
 * sixteen weights are asked for at once and the values stay in the registers.  In a loop of its own
 * the card waits for each weight, and the turn of 256^3 took 3.76 ms for 2.97 (A40).  False
 * where there are more weights or a matrix: the code for every way to store them, once for each of
 * sixteen frequencies, was 500 KiB for one kernel and 1.94 ms for 8 coils of 128^3, and
 * 0.35 with the loop. */
template <class Op, class L, class Start>
MRLANG_DEVICE bool known_round(cplx*, Row, unsigned, L, Roots, unsigned, unsigned, unsigned, unsigned, unsigned, const Start&, const Op&)
{
	return false;
}

template <class W, class L, class Start>
MRLANG_DEVICE bool known_weights(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned centred, unsigned live,
		unsigned tid, unsigned nthreads, const Start& start, const W& op)
{
	return by_weight(op.w, [&](auto known) { return KnownWeighing<decltype(known)::value, W>{ op }; },
		[&](const auto& op) { there_and_back(tile, Q, T, l, turns, filled, centred, live, tid, nthreads, start, op); });
}

template <class L, class Start>
MRLANG_DEVICE bool known_round(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned centred, unsigned live,
		unsigned tid, unsigned nthreads, const Start& start, const Weighing& op)
{
	return known_weights(tile, Q, T, l, turns, filled, centred, live, tid, nthreads, start, op);
}

template <class L, class Start>
MRLANG_DEVICE bool known_round(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned centred, unsigned live,
		unsigned tid, unsigned nthreads, const Start& start, const Unscaled& op)
{
	return known_weights(tile, Q, T, l, turns, filled, centred, live, tid, nthreads, start, op);
}

/* A place of a line along axis AX (`Frequency` for the last one). */
template <int AX>
struct Across1 {

	unsigned a, b, f;

	MRLANG_DEVICE Across1 operator+(unsigned k) const
	{
		return { (0 == AX) ? a + k : a, (1 == AX) ? b + k : b, f };
	}
	MRLANG_DEVICE operator Frequency() const { return { a, b, f }; }
};

/* A transform along one of the first two axes and the one back (compose::Pass::ROUND): the
 * ends are those of a transform alone, and the weights between go with the last butterflies. */
template <int AX, class Line = AnyLine<AX>, class Mid = Weighing>
struct AnyRound {

	Line line;
	Mid mid;

	void beside(const AnyRound& b) { line.beside(b.line); mid.beside(b.mid); }
	MRLANG_DEVICE void go(const AnyRound& b, size_t i) { line.go(b.line, i); mid.go(b.mid, i); }
};
template <int AX> using AnyRoundBetween = AnyRound<AX, AnyBetween<AX>>;
template <int AX> using AnyShear = AnyRound<AX, AnyLine<AX>, Moving>;
template <int AX> using AnyShearOfRows = AnyRound<AX, AnyRows<AX>, Moving>;

/* The weights of a line along an outer axis, stored as K says: one place and a step.  With the
 * three places of each frequency the block had 512 bytes to read back from the stack. */
struct Stepping {

	size_t g;
	unsigned s;

	MRLANG_DEVICE size_t operator+(unsigned k) const { return g + (size_t)k * s; }
};

template <unsigned K>
struct KnownStepping {

	const char* w;

	MRLANG_DEVICE cplx mid(size_t g, cplx v) const
	{
		if constexpr (compose::AS_IT_IS == K)
			return v;
		else
			return weighed(v, w, g, K);
	}
};

/* A tile of transformed lines and back, line c at `row` of the other outer axis and x0 + c. */
template <int AX, class L>
MRLANG_DEVICE void middle_round(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned live, unsigned tid, unsigned nthreads,
		unsigned row, unsigned x0, const Moving& mid)
{
	there_and_back(tile, Q, T, l, turns, filled, 0, live, tid, nthreads,
		[&](unsigned c) { return Moving::At{ mid.line(row, row, x0 + c), 0 }; }, mid);
}

template <int AX, class L>
MRLANG_DEVICE void middle_round(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned live, unsigned tid, unsigned nthreads,
		unsigned row, unsigned x0, const Weighing& mid)
{
	const auto start = [&](unsigned c) { return Across1<AX>{ (0 == AX) ? 0 : row, (0 == AX) ? row : 0, x0 + c }; };

	/* The places are those of the frequencies in their natural order, which a centred
	 * transform has with a sign that the one back takes away. */
	const List& w = mid.w;

	if (by_weight(w, [&](auto known) { return KnownStepping<decltype(known)::value>{ w.f0.w + (ptrdiff_t)mid.item * w.f0.step }; },
			[&](const auto& known) {

				const auto along = [&](unsigned c) {

					return Stepping{ (size_t)row * ((0 == AX) ? w.f0.s1 : w.f0.s0) + (size_t)(x0 + c) * w.f0.s2, (0 == AX) ? w.f0.s0 : w.f0.s1 };
				};

				there_and_back(tile, Q, T, l, turns, filled, 0, live, tid, nthreads, along, known);
			}))
		return;

	forward(tile, Q, T, l, turns, filled, tid, nthreads);

	for (Walk w(T, tid, nthreads); w.row < l.P; w.next()) {

		cplx* const at = tile + (size_t)spot_of(l, w.row, 0) * Q + w.col;

		if (w.col < live)
			*at = mid.mid(start(w.col) + w.row, *at);
	}

	MRLANG_SYNC();
	inverse(tile, Q, T, l, turns, filled, tid, nthreads);
}

/* `turned_block` of lines.cuh with the ways that weights are stored asked outside the loops. */
template <int AX, class Line, class Mid, class End, class L>
MRLANG_WITHIN void any_round_block(const Geom& m, L l, const cplx* table, const AnyRound<AX, Line, Mid>& op, const End& end, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const unsigned P = l.P, x0 = (unsigned)(bx * T), row = (unsigned)by;
	const unsigned live = (m.nx - x0 < T) ? (unsigned)m.nx - x0 : T, most = live - 1;
	const unsigned some = (m.n_in < m.n_out) ? m.n_out : m.n_in, filled = (some < P) ? some : P;	/* either way */
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	settled<true>(op.line, [&](const auto& line) {

		ahead<ahead_of<decltype(line)>>(filled, T, tid, nthreads,
			[&](unsigned j, unsigned c) { return signed_at(loaded_by(line, j, row, x0 + ((c < most) ? c : most), end), j, m.centred); },
			[&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q + c] = v; });
	});

	MRLANG_SYNC();
	middle_round<AX>(tile, Q, T, l, turns, filled, live, tid, nthreads, row, x0, op.mid);

	double sum = 0.;

	settled<false>(op.line, [&](const auto& line) {

		for (Walk w(T, tid, nthreads); w.row < m.n_out; w.next())
			if (w.col < live)
				sum += line.store_then(signed_at(tile[(size_t)w.row * Q + w.col], w.row, m.centred), w.row, row, x0 + w.col, end);
	});

	end.total(sum, reinterpret_cast<double*>(smem), bx + by * ((m.nx + T - 1) / T), tid, nthreads);
}

/* Rows of a block at their places: a plane and a row of it are found for every value, which is a
 * third of what a load does. */
template <class Line>
struct PlacedRows {

	const Line& line;
	const RowsAt& rows;

	MRLANG_DEVICE cplx load(unsigned c, unsigned j) const
	{
		const RowAt at = rows(c);

		return line.load(0, at.z, at.y, j);
	}

	MRLANG_DEVICE void store(cplx v, unsigned c, unsigned j) const
	{
		const RowAt at = rows(c);

		line.store(0, v, at.z, at.y, j);
	}
};

/* Rows that lie one after the other: place and row by fixed steps from the block's first one. */
struct StraightRows {

	cplx* p;
	unsigned e2, from, n, adds;
	cplx scale;

	MRLANG_DEVICE cplx load(unsigned c, unsigned j) const
	{
		const bool there = j - from < n;	/* else the first one, and dropped, as in `KnownLine` */
		const cplx v = p[c * e2 + (there ? j - from : 0)];

		return { there ? v.x : 0.f, there ? v.y : 0.f };
	}

	MRLANG_DEVICE void store(cplx v, unsigned c, unsigned j) const
	{
		if (j - from >= n)
			return;

		cplx* const to = p + (c * e2 + (j - from));

		v = cmul(v, scale);
		*to = (0 != adds) ? cadd(*to, v) : v;
	}
};

template <class Line>
struct asks<PlacedRows<Line>> : asks<Line> {};

/* `run` with the first `live` rows of a block of an operation along the last axis.  They lie one
 * after the other if its planes have no gap between them or the block stays within one; and
 * weights ask for the place of their own.  Only for `AnyRows`: beside the loops for every kind of
 * weight these took registers that all of them then read from the stack (32 to 2312 bytes of
 * loads in the kernel with weights at the frequencies, ptxas -v, sm_80). */
template <bool LOADS, class Line, class Run>
MRLANG_DEVICE void settled_rows(const Line& op, const RowsAt& rows, unsigned live, const Run& run)
{
	if constexpr (std::is_same_v<Line, AnyRows<2>>) {

		const Side& s = LOADS ? op.in : op.out;

		if ((0 == s.w.n) && (0 == s.row.many) && ((s.e1 == rows.plane) || (rows.from.y + live <= rows.plane)))
			return run(StraightRows{ s.p + s.at(rows.from.z, rows.from.y, 0) + op.item * s.image, s.e2, s.from, s.n, s.adds, op.scale });
	}

	settled<LOADS>(op, [&](const auto& line) { run(PlacedRows<std::decay_t<decltype(line)>>{ line, rows }); });
}

/* The same along the last axis: T rows of a plane, or of the next. */
template <class Mid, class Line = AnyLine<2>>
struct AnyRowRound {

	Line line;
	Mid mid;

	void beside(const AnyRowRound& b) { line.beside(b.line); mid.beside(b.mid); }
	MRLANG_DEVICE void go(const AnyRowRound& b, size_t i) { line.go(b.line, i); mid.go(b.mid, i); }
};

using AnyShearOfRowsAlong = AnyRowRound<Moving, AnyRows<2>>;

template <class L>
MRLANG_DEVICE void middle_rows(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned live, unsigned tid, unsigned nthreads,
		size_t first, size_t plane, const Moving& mid)
{
	const RowsAt row(first, plane);

	there_and_back(tile, Q, T, l, turns, filled, 0, live, tid, nthreads, [&](unsigned c) {

		const RowAt at = row(c);

		return Moving::At{ mid.line(at.z, at.y, 0), 0 };
	}, mid);
}

template <class L>
MRLANG_DEVICE void middle_rows(cplx* tile, Row Q, unsigned T, L l, Roots turns, unsigned filled, unsigned live, unsigned tid, unsigned nthreads,
		size_t first, size_t plane, const Weighing& mid)
{
	const RowsAt row(first, plane);
	const auto start = [&](unsigned c) {

		const RowAt at = row(c);

		return Frequency{ at.z, at.y, 0 };
	};

	if (known_round(tile, Q, T, l, turns, filled, 0, live, tid, nthreads, start, mid))
		return;

	forward(tile, Q, T, l, turns, filled, tid, nthreads);

	for (Walk w(l.P, tid, nthreads); w.row < live; w.next()) {

		const unsigned f = visited(w.col, l.P);
		cplx* const at = tile + (size_t)spot_of(l, f, 0) * Q + w.row;

		*at = mid.mid(start(w.row) + f, *at);
	}

	MRLANG_SYNC();
	inverse(tile, Q, T, l, turns, filled, tid, nthreads);
}

template <class Mid, class Line, class L>
MRLANG_WITHIN void any_row_round_block(size_t rows, size_t plane, L l, const cplx* table, const AnyRowRound<Mid, Line>& op, unsigned centred, unsigned T, cplx* smem,
		size_t bx, unsigned tid, unsigned nthreads)
{
	const Row Q = row_along(l.P, T);
	const Roots turns{ smem };
	const size_t first = bx * T;
	const unsigned live = (rows - first < T) ? (unsigned)(rows - first) : T;
	const unsigned to = op.line.in.from + op.line.in.n, back = op.line.out.from + op.line.out.n, filled = (to < back) ? back : to;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const RowsAt row(first, plane);

	settled_rows<true>(op.line, row, live, [&](const auto& line) {

		ahead<ahead_of<decltype(line)>>(T, filled, tid, nthreads, [&](unsigned c, unsigned j) {

			/* Past the last one: nobody stores it. */
			return signed_at(line.load((c < live) ? c : live - 1, j), j, centred);

		}, [&](unsigned c, unsigned j, cplx v) { tile[(size_t)j * Q + c] = v; });
	});

	MRLANG_SYNC();
	middle_rows(tile, Q, T, l, turns, filled, live, tid, nthreads, first, plane, op.mid);

	settled_rows<false>(op.line, row, live, [&](const auto& line) {

		for (unsigned c = 0; c < live; c++)
			for (unsigned j = tid; j < filled; j += nthreads)
				line.store(signed_at(tile[(size_t)j * Q + c], j, centred), c, j);
	});
}

/* `Across` for R images in the innermost pass, or any number (0).
 *
 * What is asked at run time, the way each number is stored, is asked outside the loops over the frequencies, and
 * weights have loops of their own.  Asked for every value, the ways not taken lie between the instructions of
 * the one that is: 1.9 MiB for one kernel, many times what a card holds of its instructions at once,
 * and a pass 3 to 5 times as long. */
template <unsigned R>
struct Mixed {

	Across op;

	void beside(const Mixed&) {}
	MRLANG_DEVICE void go(const Mixed& b, size_t i) { op.go(b.op, i); }

	/* Whether there are loops for a known number of images: a matrix, and of a pair one way
	 * to store both. */
	static bool storable(const Across& op)
	{
		const auto stored = [](unsigned kind) { return ((compose::REALS == kind) || (compose::BF16 == kind)) ? kind : kind & ~1u; };

		return (op.matrices > 0) && ((2 != op.matrices) || (stored(op.there.kind) == stored(op.back.kind)));
	}

	/* what(f, values) for a thread's share of the frequencies. */
	template <class What>
	static MRLANG_DEVICE void share(cplx* tile, Row Q, Length l, unsigned centred, unsigned tid, unsigned nthreads, const What& what)
	{
		for (unsigned k = tid; k < l.P; k += nthreads) {

			const unsigned f = visited(k, l.P);

			what(f, tile + (size_t)spot_of(l, f, centred) * Q);
		}
	}

	/* `what(v, to, k, f)` with the values of a frequency in registers. */
	template <class What>
	MRLANG_DEVICE void values(cplx* tile, Row Q, Length l, unsigned centred, unsigned a, unsigned b, unsigned tid, unsigned nthreads, const What& what) const
	{
		share(tile, Q, l, centred, tid, nthreads, [&](unsigned f, cplx* at) {

			const size_t k = op.there.at(a, b, f);
			cplx v[R], to[R];

			MRLANG_UNROLL
			for (unsigned j = 0; j < R; j++) {

				v[j] = at[j];
				to[j] = czero();
			}

			if (Table::NOWHERE != k)
				what(v, to, k, f);

			MRLANG_UNROLL
			for (unsigned j = 0; j < R; j++)
				at[j] = cmul(to[j], op.scale);
		});
	}

	MRLANG_DEVICE void middle(cplx* tile, Row Q, Length l, unsigned centred, size_t row, unsigned tid, unsigned nthreads) const
	{
		unsigned b;
		const unsigned a = (unsigned)op.d1(row, b);

		if constexpr (0 == R) {

			share(tile, Q, l, centred, tid, nthreads, [&](unsigned f, cplx* at) {

				cplx v[MRLANG_LINES_MOST], to[MRLANG_LINES_MOST];

				for (unsigned j = 0; j < op.count; j++)
					v[j] = at[j];

				op.apply<0, true>(v, a, b, f, [&](unsigned i, cplx x) { to[i] = x; });

				for (unsigned j = 0; j < op.count; j++)
					at[j] = to[j];
			});

		} else {

			const auto weigh = [&](const List& w) {

				if (0 != w.n)
					share(tile, Q, l, centred, tid, nthreads, [&](unsigned f, cplx* at) {

						for (unsigned j = 0; j < R; j++)
							at[j] = w(at[j], j, a, b, f);
					});
			};

			weigh(op.before);

			of_kind(op.there.kind, [&](auto known) {

				constexpr unsigned K = decltype(known)::value;

				if (0 != op.there.packed) {

					values(tile, Q, l, centred, a, b, tid, nthreads,
						[&](const cplx* v, cplx* to, size_t k, unsigned) { op.there.template triangle_of<R, K>(v, to, k); });

				} else if (1 == op.matrices) {

					values(tile, Q, l, centred, a, b, tid, nthreads, [&](const cplx* v, cplx* to, size_t k, unsigned) {

						MRLANG_UNROLL
						for (unsigned i = 0; i < R; i++)
							to[i] = Table::row_of<R, K>(v, 1, op.there.p + (ptrdiff_t)i * op.there.row, op.there.column, R, k);
					});

				} else if (K == op.back.kind) {

					pair<K, K>(tile, Q, l, centred, a, b, tid, nthreads);

				} else if constexpr ((compose::REALS != K) && (compose::BF16 != K)) {

					pair<K, K ^ 1u>(tile, Q, l, centred, a, b, tid, nthreads);
				}
			});

			weigh(op.behind);
		}
	}

	/* A matrix, weights along its rows, and one back. */
	template <unsigned K, unsigned BACK>
	MRLANG_DEVICE void pair(cplx* tile, Row Q, Length l, unsigned centred, unsigned a, unsigned b, unsigned tid, unsigned nthreads) const
	{
		values(tile, Q, l, centred, a, b, tid, nthreads, [&](const cplx* v, cplx* to, size_t k, unsigned f) {

			const size_t m = op.back.at(a, b, f);

			for (unsigned i = 0; i < op.rows; i++) {

				const cplx s = op.middle(Table::row_of<R, K>(v, 1, op.there.p + (ptrdiff_t)i * op.there.row, op.there.column, R, k), i, a, b, f);

				Table::column_of<R, BACK>(s, op.back.p + (ptrdiff_t)i * op.back.column, op.back.row, R, m, to);
			}
		});
	}
};

/* `Across` between a transform and its adjoint. */
struct Crossing {

	Across op;

	MRLANG_DEVICE size_t of_row(size_t row) const { return Weighing::of_line(op.d1, row); }
	MRLANG_DEVICE Frequency start(size_t line) const { return { (unsigned)(line >> 32), (unsigned)line, 0 }; }
	MRLANG_DEVICE cplx mid(Frequency k, cplx v) const
	{
		cplx to = czero();

		op.apply<1, true>(&v, k.a, k.b, k.f, [&](unsigned, cplx x) { to = x; });
		return to;
	}

	void beside(const Crossing&) {}
	MRLANG_DEVICE void go(const Crossing& b, size_t i) { op.go(b.op, i); }
};

#endif

/* The same as a pass of its own, from arrays to arrays. */
template <class M>
struct AnyEachOf {

	Side in, out;
	AcrossOf<M> op;
	Divisor n1, n2;

	MRLANG_DEVICE unsigned place(size_t g, unsigned& b, unsigned& c) const { return (unsigned)n1(n2(g, c), b); }

	MRLANG_DEVICE char load(size_t) const { return 0; }
	template <unsigned R>
	MRLANG_DEVICE void at(size_t g) const
	{
		unsigned b, c;
		const unsigned a = place(g, b, c);
		const unsigned many = (0 != R) ? R : op.count;
		const cplx* const from = in.p + in.at(a, b, c);
		cplx* const to = out.p + out.at(a, b, c);
		cplx v[(0 != R) ? R : MRLANG_LINES_MOST];

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			v[j] = from[j * in.image];

		if ((0 == out.image) && (((1 == op.matrices) ? op.rows : op.count) > 1)) {	/* they add up */

			cplx s = czero();

			op.template apply<R, false>(v, a, b, c, [&](unsigned, cplx x) { s = cadd(s, x); });

			*to = out.adds ? cadd(*to, s) : s;
			return;
		}

		op.template apply<R, false>(v, a, b, c, [&](unsigned i, cplx x) {

			cplx* const t = to + i * out.image;

			*t = out.adds ? cadd(*t, x) : x;
		});
	}
	MRLANG_DEVICE void store(size_t g, char) const { at<0>(g); }

	void beside(const AnyEachOf&) {}
	MRLANG_DEVICE void go(const AnyEachOf& b, size_t i) { in.go(b.in, i); out.go(b.out, i); op.go(b.op, i); }
};
using AnyEach = AnyEachOf<Table>;

/* A kernel for each number of images: with it known the images are in registers, 72 at most
 * for eight; with it read inside, all ways through together took 126 and a stack. */
template <unsigned R>
struct EachOf {

	AnyEach f;

	MRLANG_DEVICE char load(size_t) const { return 0; }
	MRLANG_DEVICE void store(size_t g, char) const { f.template at<R>(g); }

	void beside(const EachOf&) {}
	MRLANG_DEVICE void go(const EachOf& b, size_t i) { f.go(b.f, i); }
};

#ifndef MRLANG_LINES_LIBRARY

/* The same pass over several coils or frames in one launch.  With one for each a small image
 * has the card wait: 64 launches for 16 coils of 192^2 stood idle for 1.6 of 8.4 ms (A40).
 * Two of them say all: from one to the next every pointer goes on by as much. */
template <class Op>
struct Many {

	Op a, b;	/* the first two */
	unsigned items, coils;	/* `coils` write to one image, one after the other in a block */
	bool one = false;	/* whether all items load one image */

	Many(Op first, Op second, unsigned items, unsigned coils) : a(first), b(second), items(items), coils(coils) { a.beside(b); }

	MRLANG_DEVICE Op item(size_t i) const
	{
		Op op = a;

		op.go(b, i);
		return op;
	}
};

/* `Many` of which each may be the first of `coils` that write to an image of its own, `far` the
 * first of the second one's (compose::beside).  From one to the next of each the steps are equal.
 * Or, with `sets` of them, each block does one: `items` of these lie side by side along the x of
 * a launch, and the next of the others along its z.  So no block divides for it, and launches
 * without sets run what they would run if there were none. */
template <class Op>
struct Twice : Many<Op> {

	Op far;
	bool twice;
	unsigned sets;

	Twice(const Many<Op>& ops, const Op& far, bool twice, unsigned sets) : Many<Op>(ops), far(far), twice(twice), sets(sets) {}

	MRLANG_DEVICE Op item(unsigned i, unsigned coil) const
	{
		if (!twice)
			return Many<Op>::item(i + (size_t)coil * this->items);

		Op op = this->a;

		op.move(far, i);
		op.go(this->b, coil);
		return op;
	}
};

/* Which part of which item a block does.  Where all items load one image, blocks with the same
 * places of all follow each other in a launch, so that they run at the same time: the image
 * comes from the card's memory for the first and from its cache for the others.  Else an item
 * follows the other: arrays of their own side by side cost 3 to 5 % (A40, 256^3). */
struct Together {

	unsigned item, x;	/* the block's item, and which one of its item's blocks along x it is */

	template <class Op>
	MRLANG_DEVICE Together(unsigned block, unsigned blocks, const Many<Op>& ops)
		: item(ops.one ? block % ops.items : block / (blocks / ops.items)), x(ops.one ? block / ops.items : block % (blocks / ops.items)) {}
};

/* What a kernel does with the values that its last coil makes whole: nothing, or a solver's sums.
 * These are kernels of their own: carried by all, they cost 1 to 6 % where nobody asks for
 * them (A40, 192^3 and 256^3). */
struct Unasked {

	template <class Op>
	MRLANG_DEVICE const Op& in(const Op& op, unsigned, unsigned) const { return op; }
	MRLANG_DEVICE Nothing end(unsigned, unsigned) const { return {}; }
};

struct Answer {

	Last last;
	cplx* q = nullptr;	/* where the answer begins */

	MRLANG_DEVICE Ending end(unsigned coil, unsigned coils) const { return { last, q, (nullptr != last.p) && (coil + 1 == coils) }; }
	template <class Op>
	MRLANG_DEVICE Finishing<Op> in(const Op& op, unsigned coil, unsigned coils) const { return { op, end(coil, coils) }; }
};

/* What goes back to the answer from where it was turned (turned.cuh): added to what is there, or
 * not, and with a solver's sums. */
struct Returned {

	Answer answer;
	unsigned adds;
	static constexpr bool SUMS = true;

	MRLANG_DEVICE double store(cplx* to, cplx v) const
	{
		v = (0 != adds) ? cadd(*to, v) : v;

		const double sum = answer.end(0, 1)(to, v);

		*to = v;
		return sum;
	}
	MRLANG_DEVICE void total(double sum, double* room, size_t block, unsigned tid, unsigned nthreads) const { answer.end(0, 1).total(sum, room, block, tid, nthreads); }
};

/* The same, and what a block keeps from coil to coil (`Keeper`): where it lies, in bytes. */
struct Keeping {

	Answer answer;
	size_t sums, image;	/* 0: none */
	unsigned before;
};

template <class End>
MRLANG_DEVICE auto end_of(const End& end, unsigned coil, unsigned coils, unsigned char*, unsigned, unsigned) { return end.end(coil, coils); }
MRLANG_DEVICE Keeper end_of(const Keeping& k, unsigned coil, unsigned coils, unsigned char* smem, unsigned tid, unsigned nthreads)
{
	return { k.answer.end(coil, coils), reinterpret_cast<cplx*>(smem + k.sums) + tid, (0 != k.image) ? reinterpret_cast<cplx*>(smem + k.image) + tid : nullptr,
		nthreads, k.before, 0 == coil, coil + 1 == coils, 0, 0 };
}

/* A pass with what is done at its stores. */
template <class Op, class End>
MRLANG_DEVICE auto ended(const Op& op, const End& end, unsigned coil, unsigned coils, unsigned char*, unsigned, unsigned) { return end.in(op, coil, coils); }
template <class Op>
MRLANG_DEVICE Finishing<Op, Keeper> ended(const Op& op, const Keeping& k, unsigned coil, unsigned coils, unsigned char* smem, unsigned tid, unsigned nthreads)
{
	return { op, end_of(k, coil, coils, smem, tid, nthreads) };
}

/* The passes that may be asked for it (`Any::sums`). */
template <class Op>
struct answers : std::false_type {};
template <int AX>
struct answers<AnyLine<AX>> : std::integral_constant<bool, 2 != AX> {};
template <int AX>
struct answers<AnyRound<AX, AnyLine<AX>>> : std::true_type {};
template <int AX>
struct answers<AnyShear<AX>> : std::true_type {};

/* `go` with the kind of kernel.  No, where a solver's sums are asked of one without them: left
 * out in silence they would count as made (`Any::sums`). */
template <class Op, class Go>
bool by_answer(const Answer& answer, const Go& go)
{
	if (nullptr == answer.last.p)
		return go(Unasked{});

	if constexpr (answers<Op>::value)
		return go(answer);

	return false;
}

/* A matrix in the middle of a transform needs more registers than the transform, up to four images
 * excepted: with 64 the coefficients went to slow memory and back at every place (ptxas -v,
 * sm_86, a matrix of eight: 1.0 KiB written and 1.4 KiB read; of four 60 bytes).  With 96 half as many threads
 * run at once. */
template <class Op>
struct hungry : std::is_same<Op, Crossing> {};
template <unsigned R>
struct hungry<Mixed<R>> : std::integral_constant<bool, (0 == R) || (R > 4)> {};

#ifdef __maxnreg__
#define MRLANG_ANY_REGISTERS(OP, L) __maxnreg__((std::is_same<L, Heavy>::value ? 128 : hungry<OP>::value ? 96 : std::is_same<OP, Weighing>::value ? 80 : 64))
#else
#define MRLANG_ANY_REGISTERS(OP, L)
#endif

template <class Op, class L, class End>
__global__ MRLANG_ANY_REGISTERS(Op, L) void any_strided_kernel(Geom m, L l, const cplx* table, Twice<Op> ops, int fwd, unsigned T, End end)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	for (unsigned c = 0; c < ops.coils; c++) {

		if (c > 0)
			__syncthreads();

		const Op op = ops.item(mine.item, blockIdx.z + c);

		strided_block(m, l, table, ended(op, end, c, ops.coils, smem, threadIdx.x, blockDim.x), 0 != fwd, T, reinterpret_cast<cplx*>(smem),
				mine.x, blockIdx.y, threadIdx.x, blockDim.x);
	}
}

/* No more blocks than two share a processor where each keeps the sums of its coils: their
 * threads may as well have all of its registers. */
#ifdef __maxnreg__
#define MRLANG_ROUND_REGISTERS(L, END) __maxnreg__(((std::is_same<L, Heavy>::value || std::is_same<END, Keeping>::value) ? 128 : 80))
#else
#define MRLANG_ROUND_REGISTERS(L, END)
#endif

template <class Op, class L, class End>
__global__ MRLANG_ROUND_REGISTERS(L, End) void any_round_kernel(Geom m, L l, const cplx* table, Many<Op> ops, unsigned T, End end)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	for (unsigned c = 0; c < ops.coils; c++) {

		if (c > 0)
			__syncthreads();

		any_round_block(m, l, table, ops.item(mine.item + (size_t)c * ops.items), end_of(end, c, ops.coils, smem, threadIdx.x, blockDim.x), T, reinterpret_cast<cplx*>(smem),
				mine.x, blockIdx.y, threadIdx.x, blockDim.x);
	}
}

template <class Op, class L>
__global__ MRLANG_ROUND_REGISTERS(L, Op) void any_row_round_kernel(size_t rows, size_t plane, L l, const cplx* table, Many<Op> ops, unsigned centred, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	for (unsigned c = 0; c < ops.coils; c++) {

		if (c > 0)
			__syncthreads();

		any_row_round_block(rows, plane, l, table, ops.item(mine.item + (size_t)c * ops.items), centred, T, reinterpret_cast<cplx*>(smem),
				mine.x, threadIdx.x, blockDim.x);
	}
}

template <class Op, class L>
__global__ MRLANG_ANY_REGISTERS(Op, L) void any_row_kernel(size_t rows, size_t plane, L l, const cplx* table, Many<Op> ops, int fwd, unsigned centred, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	for (unsigned c = 0; c < ops.coils; c++) {

		if (c > 0)
			__syncthreads();

		row_block(rows, plane, l, table, ops.item(mine.item + (size_t)c * ops.items), 0 != fwd, centred, T, reinterpret_cast<cplx*>(smem),
				mine.x, threadIdx.x, blockDim.x);
	}
}

/* Lines `first` on of an array, `live` of them, there and back with the weights between, over a
 * tile of T lines.  `start(c)`: where line c lies.  BESIDE: so many lie one entry after the
 * other, each place of all before the next, and `nx` long is what they take. */
template <unsigned BESIDE = 1, class Op, class L, class Start>
MRLANG_WITHIN void any_inner_tile(cplx* B, size_t nx, size_t first, unsigned live, L l, unsigned centred, Roots turns, cplx* tile, Row Q,
		unsigned T, const Op& op, unsigned tid, unsigned nthreads, const Start& start)
{
	const unsigned P = l.P, filled = (nx / BESIDE < P) ? (unsigned)(nx / BESIDE) : P;
	const auto place = [&](unsigned c, unsigned j) { return (1 == BESIDE) ? (first + c) * nx + j : (first + c) / BESIDE * nx + (first + c) % BESIDE + (size_t)j * BESIDE; };

	ahead(T, filled, tid, nthreads,
		[&](unsigned c, unsigned j) { return (c < live) ? B[place(c, j)] : czero(); },
		[&](unsigned c, unsigned j, cplx v) { tile[(size_t)j * Q + c] = v; });

	MRLANG_SYNC();

	if (!known_round(tile, Q, T, l, turns, filled, centred, live, tid, nthreads, start, op)) {

		forward(tile, Q, T, l, turns, filled, tid, nthreads);

		for (Walk w(P, tid, nthreads); w.row < live; w.next()) {

			const unsigned f = visited(w.col, P);
			cplx* const at = tile + (size_t)spot_of(l, f, centred) * Q + w.row;

			*at = op.mid(start(w.row) + f, *at);
		}

		MRLANG_SYNC();
		inverse(tile, Q, T, l, turns, filled, tid, nthreads);
	}

	for (Walk w(filled, tid, nthreads); w.row < live; w.next())
		B[place(w.row, w.col)] = tile[(size_t)w.col * Q + w.row];
}

/* `inner_block` of lines.cuh for lines in their natural order.  What the weights of a line
 * have in common is found once and kept behind the tile, or in the column that pads it. */
template <class Op, class L>
MRLANG_WITHIN void any_inner_block(cplx* B, size_t rows, size_t nx, L l, unsigned centred, const cplx* table, const Op& op,
		unsigned T, cplx* smem, size_t bx, unsigned tid, unsigned nthreads)
{
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Row Q = row_along(l.P, T);
	const size_t first = bx * T;
	const unsigned live = (rows - first < T) ? (unsigned)(rows - first) : T;	/* lines */
	const bool padded = Q.pitch > T;
	size_t* const lines = reinterpret_cast<size_t*>(tile + (padded ? 0 : (size_t)(l.P - 1) * Q) + T);
	const unsigned apart = padded ? Q.pitch : 1;

	for (unsigned c = tid; c < live; c += nthreads)
		lines[c * apart] = op.of_row(first + c);

	any_inner_tile(B, nx, first, live, l, centred, Roots{ smem }, tile, Q, T, op, tid, nthreads,
		[&](unsigned c) { return op.start(lines[c * apart]); });
}

template <class Op, class L>
__global__ MRLANG_ANY_REGISTERS(Op, L) void any_inner_kernel(cplx* B, ptrdiff_t next, size_t rows, size_t nx, L l, Outer outer, const cplx* table, Many<Op> ops, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];

	any_inner_block(B + (ptrdiff_t)blockIdx.y * next, rows, nx, l, outer.centred, table, ops.item(blockIdx.y), T, reinterpret_cast<cplx*>(smem),
			blockIdx.x, threadIdx.x, blockDim.x);
}

/* What flat images go through in one launch of `any_planes_kernel` (compose::Planes): the three
 * passes of a plane, for all coils.  Places are counted from line j of the outer transform and
 * plane s, whichever of the axes is which.  `Many` goes from an item to the next, `coil`
 * times the steps in the lists from a coil to the next. */
struct AnyPlanes {

	struct End {

		cplx* p;
		size_t line, plane, row;	/* entries from one to the next, and between those of a row */
		unsigned from, n;	/* the lines that are kept */
		List all, own;		/* the weights that all coils share, and a coil's own */

		template <unsigned BESIDE>
		MRLANG_DEVICE cplx* at(unsigned j, unsigned s, unsigned x) const { return p + j * line + s * plane + ((1 == BESIDE) ? x : x * row); }
		MRLANG_DEVICE bool has(unsigned j) const { return j - from < n; }
		MRLANG_DEVICE void go(const End& b, size_t i)
		{
			stepped(p, p, b.p, i);
			all.go(b.all, i);
			own.go(b.own, i);
		}
	};

	End in, out;
	List mid;
	cplx scale;		/* of all three passes, put on what is written */
	unsigned adds;		/* to what the output holds */
	unsigned planes;	/* of an item */

	void beside(const AnyPlanes&) {}
	MRLANG_DEVICE void go(const AnyPlanes& b, size_t i)
	{
		in.go(b.in, i);
		out.go(b.out, i);
		mid.go(b.mid, i);
	}
};

/* One weight as it is stored, for the kinds that a block keeps from the way there to the way back. */
template <unsigned K>
constexpr bool KEEPS = (compose::COMPLEX == K / 2 * 2) || (compose::PAIRS == K / 2 * 2);

template <unsigned K>
MRLANG_DEVICE cplx times_stored(cplx v, cplx w)
{
	return (0 != (K & 1)) ? cmulc(v, w) : cmul(v, w);
}

/* A coil's own weights put on, stored as K says (`KnownLine`), or by the list. */
/* What lies along the columns of a block, one plane of one item: `from` is the place of line 0
 * and the block's first column.  All else is worked out once, a value takes two products. */
template <unsigned BESIDE, class T>
struct InBlock {

	T* from;
	unsigned line, plane, column;	/* entries to the next line, plane and column */

	MRLANG_DEVICE size_t at(unsigned line_, unsigned c) const
	{
		return (1 == BESIDE) ? line_ * line + c * column : line_ * line + c % BESIDE * plane + c / BESIDE * column;
	}
};

/* A coil's own weight, or one that is not there or not alone (MIXED). */
template <unsigned K, unsigned BESIDE>
struct OwnWeight {

	InBlock<BESIDE, const char> w;

	static constexpr unsigned kind = K;
	MRLANG_DEVICE cplx operator()(cplx v, unsigned line, unsigned c) const { return weighed(v, w.from, w.at(line, c), K); }
	MRLANG_DEVICE cplx stored(unsigned line, unsigned c) const
	{
		if constexpr (compose::COMPLEX == K / 2 * 2)
			return ((const cplx*)w.from)[w.at(line, c)];
		else
			return pair_of((const __nv_bfloat16*)w.from, w.at(line, c));
	}
};

/* `a`, `b`: the weights of the first two items; `at`: from the first plane's entries to those of
 * the one that a block is at, `from` lines before its first. */
template <unsigned BESIDE, class Run>
MRLANG_DEVICE void with_own(const List& a, const List& b, size_t item, unsigned coil, unsigned from, unsigned s, unsigned x, const Run& run)
{
	const auto make = [&](auto known) {

		constexpr unsigned K = decltype(known)::value;
		const Listed w = a.f0;
		const ptrdiff_t entry = (ptrdiff_t)((size_t)s * BESIDE * w.s1 + (size_t)(x / BESIDE) * w.s2) - (ptrdiff_t)((size_t)from * w.s0);
		const char* const at = w.w + (ptrdiff_t)item * (b.f0.w - w.w) + (ptrdiff_t)coil * w.step + entry * (ptrdiff_t)SIZE<K>;

		return OwnWeight<K, BESIDE>{ { at, w.s0, w.s1, w.s2 } };
	};

	if (!by_weight(a, make, run))
		run(OwnWeight<MIXED, BESIDE>{});
}

/* `plane_kernel` of plane.cuh for weights that a list names: all blocks of a launch run at the
 * same time, some of them share a plane, and what lies between the passes of a coil stays in
 * the card's cache.  A block keeps the sum over the coils of its columns in shared memory and
 * its image in registers, and writes once.  One that knows of no sums (`Unasked`) spilled more.
 *
 * BESIDE: so many planes whose places lie beside each other in the memory go as one, a column
 * of each after the other, and a slice is that. */
template <class L, unsigned BESIDE>
__global__ __launch_bounds__(MRLANG_PLANE_THREADS, 2) void any_planes_kernel(Planes a, L l0, L l1, Many<AnyPlanes> ops, Answer answer)
{
	extern __shared__ __align__(16) unsigned char smem[];
	cplx* const all = MRLANG_OWN(smem);
	const unsigned tid = threadIdx.x, n = blockDim.x;
	const unsigned slot = blockIdx.x / a.K, b = blockIdx.x % a.K, slots = gridDim.x / a.K;
	const unsigned x0 = b * a.T0, T0 = a.T0, T1 = a.T1;
	const unsigned live = (x0 >= a.n1) ? 0 : (a.n1 - x0 < T0) ? a.n1 - x0 : T0;
	const unsigned further = (a.t0 == a.t1) ? 0 : (unsigned)Planes::table(l0.P);
	cplx* const second = all + further;
	cplx* const tile = second + Planes::table(l1.P);
	cplx* const sum = tile + a.room;
	cplx* const maps = sum + a.n0 * T0;
	const Roots r0{ all }, r1{ second };
	const Row Q0 = row_across(T0), Q1 = row_along(l1.P, T1);

	for (unsigned k = tid; k < l0.P; k += n)
		all[Roots::place(k)] = a.t0[k];

	if (0 != further)
		for (unsigned k = tid; k < l1.P; k += n)
			second[Roots::place(k)] = a.t1[k];

	cplx* const W = a.work + slot * (size_t)l0.P * a.n1;
	unsigned* const met = a.met + 32 * slot;
	const Ending end = answer.end(0, 1);
	cplx held[MRLANG_PLANE_HELD];
	double total = 0.;

	/* The plane and the place in it of a column. */
	const auto of = [](unsigned s, unsigned x) { return (1 == BESIDE) ? s : s * BESIDE + x % BESIDE; };
	const auto in_row = [](unsigned x) { return (1 == BESIDE) ? x : x / BESIDE; };
	/* Any list of weights, a value after the other.  Unrolled with the loads, for each way that a
	 * coil's own weight is stored, they were four fifths of the kernel. */
	const auto listed = [&](const List& w, unsigned coil, const AnyPlanes::End& e, unsigned s, Row Q, const auto& from, cplx* to) {

		for (Walk k(T0, tid, n); k.row < a.n0; k.next())
			if ((k.col < live) && e.has(k.row)) {

				const unsigned j = k.row - e.from, x = x0 + k.col;

				to[(size_t)k.row * Q + k.col] = w(from(k, j, x), coil, j, of(s, x), in_row(x));
			}
	};

	/* Signs before and after a centred transform are a turn of its frequencies by half. */
	const unsigned up = a.centred ? l0.P / 2 : 0;
	const auto image_of = [&](const AnyPlanes::End& e, const AnyPlanes::End& next, unsigned item, unsigned s) {

		cplx* const from = e.p + (ptrdiff_t)anew(item) * (next.p - e.p) + (size_t)s * BESIDE * e.plane + (size_t)(x0 / BESIDE) * ((1 == BESIDE) ? 1 : e.row) - (size_t)e.from * e.line;

		return InBlock<BESIDE, cplx>{ from, (unsigned)e.line, (unsigned)e.plane, (1 == BESIDE) ? 1 : (unsigned)e.row };
	};

	for (unsigned f = slot; f < a.items; f += slots) {

		const unsigned s = f % ops.a.planes, item = f / ops.a.planes;

		if (a.held) {

			const auto image = image_of(ops.a.in, ops.b.in, item, s);

			const bool weighs = ops.a.in.all.n > 0;
			Walk w(T0, tid, n);

			if (weighs)
				listed(ops.item(anew(item)).in.all, 0, ops.a.in, s, Row(T0), [&](const Walk& w, unsigned, unsigned) { return image.from[image.at(w.row, w.col)]; }, sum);

			MRLANG_UNROLL
			for (unsigned i = 0; i < MRLANG_PLANE_HELD; i++) {

				const bool there = (w.col < live) && ops.a.in.has(w.row);

				held[i] = !there ? czero() : weighs ? sum[w.row * T0 + w.col] : image.from[image.at(w.row, w.col)];
				w.next();
			}

			if (weighs)
				MRLANG_SYNC();
		}

		for (unsigned k = tid; k < a.n0 * T0; k += n)
			sum[k] = czero();

		for (unsigned c = 0; c < a.coils; c++) {

			MRLANG_SYNC();

			if (live > 0) {

				const AnyPlanes::End& in = ops.a.in;
				const bool weighs = !a.held && (in.all.n > 0);

				if (weighs) {

					const auto image = image_of(in, ops.b.in, item, s);

					listed(ops.item(anew(item)).in.all, 0, in, s, Q0, [&](const Walk& w, unsigned, unsigned) { return image.from[image.at(w.row, w.col)]; }, tile);
				}

				with_own<BESIDE>(in.own, ops.b.in.own, anew(item), c, in.from, s, x0, [&](const auto& own) {

					constexpr unsigned K = std::decay_t<decltype(own)>::kind;
					const auto place = [&](const Walk& w, const auto& image) {

						if ((w.col >= live) || !in.has(w.row))
							return czero();

						const cplx v = image(w);

						if constexpr (MIXED == K)
							return v;

						if constexpr (KEEPS<K>)
							if (w.row < a.kept) {

								const cplx h = own.stored(w.row, w.col);

								maps[w.row * T0 + w.col] = h;
								return times_stored<K>(v, h);
							}

						return own(v, w.row, w.col);
					};
					const auto put = [&](const Walk& w, cplx v) {

						if (w.row < a.n0)
							tile[(size_t)w.row * Q0 + w.col] = v;
					};
					/* Some are asked for ahead. */
					const auto some = [&](Walk& w, const auto& image) {

						cplx v[MRLANG_AHEAD];
						Walk back = w;

						MRLANG_UNROLL
						for (unsigned k = 0; k < MRLANG_AHEAD; k++) {

							v[k] = place(w, [&](const Walk& w) { return image(k, w); });
							w.next();
						}

						MRLANG_UNROLL
						for (unsigned k = 0; k < MRLANG_AHEAD; k++) {

							put(back, v[k]);
							back.next();
						}
					};

					Walk w(T0, tid, n);

					/* Two loops: which register it is has to be known. */
					if (a.held) {

						MRLANG_UNROLL
						for (unsigned i = 0; i < MRLANG_PLANE_HELD; i += MRLANG_AHEAD)
							some(w, [&](unsigned k, const Walk&) { return held[i + k]; });

					} else {

						const auto image = image_of(in, ops.b.in, item, s);

						while (w.row < a.n0)
							some(w, [&](unsigned, const Walk& w) { return weighs ? tile[(size_t)w.row * Q0 + w.col] : image.from[image.at(w.row, w.col)]; });
					}

					if constexpr (MIXED == K)
						listed(ops.item(anew(item)).in.own, c, in, s, Q0, [&](const Walk& w, unsigned, unsigned) { return tile[(size_t)w.row * Q0 + w.col]; }, tile);
				});

				MRLANG_SYNC();
				forward(tile, Q0, T0, l0, r0, a.n0, tid, n);

				/* A plane between its passes keeps the rows in the order that the transform leaves
				 * them.  Their natural order takes two or three divisions a value, there and back;
				 * this way the weights ask for the frequency of a row, once a line. */
				for (Walk w(T0, tid, n); w.row < l0.P; w.next())
					if (w.col < live)
						W[w.row * a.n1 + x0 + w.col] = tile[(size_t)w.row * Q0 + w.col];
			}

			meet(met, a.K);

			for (unsigned t = b * a.turns; (t < (b + 1) * a.turns) && (t * T1 < l0.P * BESIDE); t++) {

				Unscaled mid{ ops.a.mid, c };
				const unsigned first = t * T1, rows = (l0.P * BESIDE - first < T1) ? l0.P * BESIDE - first : T1;

				mid.w.go(ops.b.mid, anew(item));
				any_inner_tile<BESIDE>(W, a.n1, first, rows, l1, a.centred, r1, tile, Q1, T1, mid, tid, n,
					[&](unsigned c) {

						const unsigned f = order(l0, (first + c) / BESIDE) + up;

						return Frequency{ (f < l0.P) ? f : f - l0.P, of(s, first + c), 0 };
					});
				MRLANG_SYNC();
			}

			meet(met, a.K);

			if (live > 0) {

				ahead(l0.P, T0, tid, n,
					[&](unsigned j, unsigned c) { return (c < live) ? W[j * a.n1 + x0 + c] : czero(); },
					[&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q0 + c] = v; });

				MRLANG_SYNC();
				inverse(tile, Q0, T0, l0, r0, a.n0, tid, n);

				const AnyPlanes::End& out = ops.a.out;

				with_own<BESIDE>(out.own, ops.b.out.own, anew(item), c, out.from, s, x0, [&](const auto& own) {

					constexpr unsigned K = std::decay_t<decltype(own)>::kind;

					for (Walk w(T0, tid, n); w.row < a.n0; w.next()) {

						if ((w.col >= live) || !out.has(w.row))
							continue;

						const unsigned i = w.row * T0 + w.col;
						const cplx v = tile[(size_t)w.row * Q0 + w.col];

						if constexpr (KEEPS<K>)
							if (w.row < a.kept) {

								sum[i] = cadd(sum[i], times_stored<K>(v, maps[i]));
								continue;
							}

						if constexpr (MIXED == K)
							sum[i] = cadd(sum[i], ops.item(anew(item)).out.own(v, c, w.row - out.from, of(s, x0 + w.col), in_row(x0 + w.col)));
						else
							sum[i] = cadd(sum[i], own(v, w.row, w.col));
					}
				});
			}
		}

		const AnyPlanes op = ops.item(anew(item));

		MRLANG_SYNC();

		for (Walk w(T0, tid, n); w.row < a.n0; w.next()) {

			if ((w.col >= live) || !op.out.has(w.row))
				continue;

			const unsigned j = w.row - op.out.from, x = x0 + w.col;
			cplx* const to = op.out.template at<BESIDE>(j, of(s, x), in_row(x));
			cplx v = cmul(op.out.all(sum[w.row * T0 + w.col], 0, j, of(s, x), in_row(x)), op.scale);

			v = (0 != op.adds) ? cadd(*to, v) : v;
			total += end(to, v);
			*to = v;
		}

		MRLANG_SYNC();
	}

	end.total(total, reinterpret_cast<double*>(all), blockIdx.x, tid, n);
}

/* Where the lines of an innermost pass lie.  Those along the last axis are taken one by one.  Of
 * those along another one a block takes `beside` whose places follow each other in the memory, so
 * that what it reads and writes at once is used whole. */
struct LinesAt {

	size_t along, plane;	/* entries from one place of a line to the next, and to the next plane */
	unsigned filled;	/* places of a line */
	unsigned columns, beside;	/* lines that lie beside each other in a plane, and in a block */

	MRLANG_BOTH_MEMBER unsigned blocks(void) const { return (columns + beside - 1) / beside; }	/* of a plane */
};

/* `beside` lines of `count` images, `apart` from one another (`mixed_tile` of lines.cuh). */
template <class Op, class L>
MRLANG_WITHIN void any_mixed_block(cplx* B, const LinesAt& where, unsigned count, size_t apart, L l, unsigned centred, const cplx* table, const Op& op,
		cplx* smem, unsigned block, unsigned tid, unsigned nthreads)
{
	const unsigned plane = block / where.blocks(), first = (block % where.blocks()) * where.beside;
	const unsigned live = (where.columns - first < where.beside) ? where.columns - first : where.beside, lines = where.beside * count;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };
	const Row Q = row_along(l.P, lines);
	const unsigned filled = (where.filled < l.P) ? where.filled : l.P;

	B += plane * where.plane + first;

	/* Threads that follow each other take the lines beside each other, so that what a warp reads
	 * and writes at once are whole pieces of the memory; and some images are asked for before the
	 * first of them is there. */
	for (Walk at(where.beside, tid, nthreads); at.row < filled; at.next())
		for (unsigned c = 0; c < count; c += MRLANG_AHEAD) {

			const cplx* const from = B + at.row * where.along + ((at.col < live) ? at.col : 0);
			cplx v[MRLANG_AHEAD];

			MRLANG_UNROLL
			for (unsigned k = 0; k < MRLANG_AHEAD; k++)
				v[k] = from[((c + k < count) ? c + k : c) * apart];

			MRLANG_UNROLL
			for (unsigned k = 0; k < MRLANG_AHEAD; k++)
				if (c + k < count)
					tile[(size_t)at.row * Q + at.col * count + c + k] = v[k];
		}

	MRLANG_SYNC();
	forward(tile, Q, lines, l, turns, filled, tid, nthreads);

	for (unsigned w = 0; w < live; w++)
		op.middle(tile + w * count, Q, l, centred, (size_t)plane * where.columns + first + w, tid, nthreads);

	MRLANG_SYNC();
	inverse(tile, Q, lines, l, turns, filled, tid, nthreads);

	for (Walk at(where.beside, tid, nthreads); at.row < filled; at.next())
		for (unsigned c = 0; (at.col < live) && (c < count); c++)
			B[at.row * where.along + at.col + c * apart] = tile[(size_t)at.row * Q + at.col * count + c];
}

template <class Op, class L>
__global__ MRLANG_ANY_REGISTERS(Op, L) void any_mixed_kernel(cplx* B, ptrdiff_t next, LinesAt where, unsigned count, size_t apart, L l, Outer outer, const cplx* table, Many<Op> ops)
{
	extern __shared__ __align__(16) unsigned char smem[];

	any_mixed_block(B + (ptrdiff_t)blockIdx.y * next, where, count, apart, l, outer.centred, table, ops.item(blockIdx.y),
			reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

#ifdef MRLANG_LINES_CUBE

/* The first and the last of the three trips through a volume (compose::Pass::SIDE), by the
 * block of cube.cuh: whole rows, and with them a part of the transform along the second axis. */
struct AnySide {

	AnyLine<2> line;

	MRLANG_DEVICE cplx load(size_t, unsigned plane, unsigned row, unsigned x) const { return cmul(line.take(plane, row, x), line.scale); }
	MRLANG_DEVICE void store(size_t, cplx v, unsigned plane, unsigned row, unsigned x) const { line.put(v, plane, row, x); }
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned plane, unsigned row, unsigned x, const End& end) const { return line.store_then(v, plane, row, x, end); }

	/* The volume between the trips. */
	template <bool FORWARD>
	MRLANG_DEVICE cplx* between(void) const { return FORWARD ? line.out.p + line.item * line.out.image : line.in.p + line.item * line.in.image; }

	void beside(const AnySide& b) { line.beside(b.line); }
	MRLANG_DEVICE void go(const AnySide& b, size_t i) { line.go(b.line, i); }
};

template <>
struct asks<AnySide> : std::true_type {};

template <unsigned K>
struct KnownSide {

	KnownLine<2, K> line;

	MRLANG_DEVICE cplx load(size_t g, unsigned plane, unsigned row, unsigned x) const { return cmul(line.load(g, plane, row, x), line.f.scale); }
	MRLANG_DEVICE void store(size_t g, cplx v, unsigned plane, unsigned row, unsigned x) const { line.store(g, v, plane, row, x); }
	template <class End>
	MRLANG_DEVICE double store_then(cplx v, unsigned plane, unsigned row, unsigned x, const End& end) const { return line.store_then(v, plane, row, x, end); }
};

template <bool LOADS, class Run>
MRLANG_DEVICE void settled(const AnySide& op, const Run& run)
{
	if (!by_weight(LOADS ? op.line.in.w : op.line.out.w, [&](auto known) { return KnownSide<decltype(known)::value>{ { op.line } }; }, run))
		run(op);
}

template <unsigned W, bool FORWARD, class End>
__global__ MRLANG_REGISTERS(Heavy) void any_side_kernel(Cube m, const cplx* table, const cplx* along, Many<AnySide> ops, End end)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	/* On the way in every item has a volume of its own. */
	for (unsigned c = 0; c < (FORWARD ? 1 : ops.coils); c++) {

		if (c > 0)
			__syncthreads();

		const AnySide op = ops.item(mine.item + (size_t)c * ops.items);

		cube_side<W, FORWARD>(m, table, along, end.in(op, c, ops.coils), op.template between<FORWARD>(), reinterpret_cast<cplx*>(smem),
				mine.x, blockIdx.y, threadIdx.x, blockDim.x);
	}
}

/* The trip between them (compose::Pass::TURN): `cube_turn` of cube.cuh for T places of a row and S rows. */
template <unsigned S, unsigned T>
MRLANG_WITHIN void any_turn(const Cube& m, const cplx* table, const Weighing& op, cplx* grid, cplx* smem,
		unsigned bx, unsigned part, unsigned tid, unsigned nthreads)
{
	constexpr unsigned all = S * T;
	const Light l = m.first;
	const unsigned P = l.P, nx = m.P[2], x0 = bx * T, live = (nx - x0 < T) ? nx - x0 : T;
	const Row Q = row_across(all);
	const size_t plane = (size_t)m.P[1] * nx;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	const auto at = [&](unsigned r, unsigned c, unsigned e) -> cplx& {

		return grid[e * plane + (size_t)(part + m.W * r) * nx + x0 + c];
	};

	for (Walk w(T, tid, nthreads); w.row < P; w.next()) {

		cplx v[S];

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			v[r] = (w.col < live) ? at(r, w.col, w.row) : czero();

		brief<(int)S, -1>::run(v);

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			tile[(size_t)w.row * Q + r * T + w.col] = v[r];
	}

	MRLANG_SYNC();

	/* Past the end of a row: values nobody stores. */
	const auto start = [&](unsigned c) {

		return Plane{ { 0, period(m.P[1], part + m.W * (c / T), m.centred), period(nx, x0 + ((c % T < live) ? c % T : live - 1), m.centred) } };
	};

	if (!known_round(tile, Q, all, l, turns, P, m.centred, all, tid, nthreads, start, op)) {

		forward(tile, Q, all, l, turns, P, tid, nthreads);

		for (Walk w(all, tid, nthreads); w.row < P; w.next()) {

			cplx* const v = tile + (size_t)spot_of(l, w.row, m.centred) * Q + w.col;

			*v = op.mid(start(w.col) + w.row, *v);
		}

		MRLANG_SYNC();
		inverse(tile, Q, all, l, turns, P, tid, nthreads);
	}

	for (Walk w(T, tid, nthreads); w.row < P; w.next()) {

		if (w.col >= live)
			continue;

		cplx v[S];

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			v[r] = tile[(size_t)w.row * Q + r * T + w.col];

		brief<(int)S, 1>::run(v);

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			at(r, w.col, w.row) = v[r];
	}
}

template <unsigned S, unsigned T>
__global__ MRLANG_REGISTERS(Heavy) void any_turn_kernel(Cube m, const cplx* table, Many<Weighing> ops, cplx* grid, ptrdiff_t next)
{
	extern __shared__ __align__(16) unsigned char smem[];

	any_turn<S, T>(m, table, ops.item(blockIdx.z), grid + (ptrdiff_t)blockIdx.z * next, reinterpret_cast<cplx*>(smem),
			blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

#endif

template <class Op>
__global__ void any_each_kernel(size_t places, Many<Op> ops)
{
	const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (g < places)
		for (unsigned c = 0; c < ops.coils; c++)
			ops.item(blockIdx.y + (size_t)c * ops.items).store(g, 0);
}

/* The threads of a block that has much of a processor's shared memory, so that no more than two or
 * three are there at once: as many as go over its places in as few rounds as 256 would, and no
 * more, or half of them wait in the last (384 places: 192). */
inline unsigned shared_threads(size_t places)
{
	const size_t rounds = (places + 255) / 256;

	return (unsigned)std::max((size_t)64, ((places + rounds - 1) / rounds + 31) / 32 * 32);
}

/* `sums`: the coils of a block add up in one image, and nothing else is written; `before`: the
 * first of them adds to what is there.  Then a block keeps the sum in shared memory, as one of
 * `launch_any_round` does, and goes to the card's memory for it once and not once a coil. */
template <class Op, class L>
bool launch_any_strided(const Geom& m, L l, const Twice<Op>& ops, cudaStream_t stream, size_t rows, bool fwd, const Answer& answer, bool sums, unsigned before)
{
	static_assert(sizeof(Geom) + sizeof(L) + sizeof(ops) + sizeof(answer) + 32 <= 4096, "more than the arguments of a launch may be");

	const auto go = [&](auto end) {

		using End = decltype(end);
		constexpr bool KEEPS = std::is_same<End, Keeping>::value;
		static const Room room = room_of(any_strided_kernel<Op, L, End>);
		const size_t many = rows * ops.items * ops.sets;
		const Launch b(MRLANG_WHO, { l.P, m.nx, many, m.S_in, m.n_in, m.n_out, fwd, ops.coils, KEEPS ? 2 : answers<Op>::value && std::is_same<End, Answer>::value }, PASS_STRIDED, l.P, 1, m.nx * many, room, stream);
		unsigned T = b.lines;
		size_t shared = shared_of(l.P, T, b.threads);
		const cplx* table = twiddles(l.P);

		if ((0 == T) || (nullptr == table))
			return false;

		l.bare = tune().bare;

		if constexpr (KEEPS) {

			/* A thread stores each of its places in turn. */
			const auto held = [&](unsigned T) { return sizeof(cplx) * b.threads * (((size_t)m.n_out * T + b.threads - 1) / b.threads); };
			const auto from = [&](unsigned T) { return (shared_of(l.P, T, b.threads) + 15) / 16 * 16; };

			while ((from(T) + held(T) > MRLANG_LINES_SHARED) && (T > 4))
				T /= 2;

			end.sums = from(T);
			shared = end.sums + held(T);

			if (shared > MRLANG_LINES_SHARED)
				return false;
		}

		const dim3 grid((unsigned)((m.nx + T - 1) / T) * ops.items, (unsigned)rows, ops.sets);
		any_strided_kernel<Op, L, End><<<grid, b.threads, shared, stream>>>(m, l, table, ops, fwd ? 1 : 0, T, end);
		return true;
	};

	if constexpr (answers<Op>::value)
		if (sums && go(Keeping{ answer, 0, 0, before }))
			return true;

	return by_answer<Op>(answer, go);
}

template <class Op, class L>
bool launch_any_round(const Geom& m, L l, const Many<Op>& ops, cudaStream_t stream, size_t rows, const Answer& answer, unsigned samples, unsigned before, bool same)
{
	/* `samples` a place has at most; `before`: the first coil adds to what is there; `same`: all
	 * coils load one image.  `keeps`: the shared memory of T lines and so many threads with what a block keeps, 0: none. */
	const auto go = [&](auto end, const auto& keeps) {

		using End = decltype(end);
		constexpr bool KEEPS = std::is_same<End, Keeping>::value;
		static const Room room = room_of(any_round_kernel<Op, L, End>);
		const size_t many = rows * ops.items;
		const Launch b(MRLANG_WHO, { l.P, m.nx, many, m.S_in, m.n_in, m.n_out, ops.coils, KEEPS ? 2 : answers<Op>::value && std::is_same<End, Answer>::value }, PASS_STRIDED, l.P, 1, m.nx * many, room, stream);
		const cplx* table = twiddles(l.P);
		unsigned T = b.lines, threads = b.threads;
		size_t shared = shared_of(l.P, T, threads);

		if ((0 == T) || (nullptr == table))
			return false;

		if constexpr (KEEPS) {

			while ((0 == (shared = keeps(T, (size_t)threads, &end))) && (T > 4))
				T /= 2;

			if (0 == shared)
				return false;

			if (shared > MRLANG_LINES_SHARED / 2) {

				const unsigned few = shared_threads((size_t)l.P * T);
				const size_t all = keeps(T, (size_t)few, &end);

				if (0 != all) {

					threads = few;
					shared = all;

				} else {

					keeps(T, (size_t)threads, &end);
				}
			}
		}

		l.bare = tune().bare;

		const dim3 grid((unsigned)((m.nx + T - 1) / T) * ops.items, (unsigned)rows);
		any_round_kernel<Op, L, End><<<grid, threads, shared, stream>>>(m, l, table, ops, T, end);
		return true;
	};

	if (ops.coils > 1) {

		const size_t most = (m.n_in > m.n_out) ? m.n_in : m.n_out;
		const auto keeps = [&](unsigned T, size_t threads, Keeping* k) {

			/* Of each thread, with the few that it may ask for ahead. */
			const size_t each = ((most * T + threads - 1) / threads + ((samples > 1) ? 0 : MRLANG_AHEAD)) * ((samples + 3) / 4 * 4);
			const size_t size = sizeof(cplx) * threads * each, from = (shared_of(l.P, T) + 15) / 16 * 16;

			k->sums = from;
			k->image = same ? from + size : 0;
			return (from + (same ? 2 : 1) * size <= MRLANG_LINES_SHARED) ? from + (same ? 2 : 1) * size : 0;
		};

		if (go(Keeping{ answer, 0, 0, before }, keeps))
			return true;
	}

	return by_answer<Op>(answer, [&](auto end) { return go(end, nullptr); });
}

template <class Op, class L>
bool launch_any_row(size_t rows, size_t plane, L l, const Many<Op>& ops, cudaStream_t stream, bool fwd, unsigned centred)
{
	static const Room room = room_of(any_row_kernel<Op, L>);
	const size_t many = rows * ops.items;
	const Launch b(MRLANG_WHO, { l.P, many, fwd, ops.coils }, PASS_INNER, l.P, 1, many, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	const unsigned grid = (unsigned)((rows + T - 1) / T) * ops.items;
	any_row_kernel<Op, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(rows, plane, l, table, ops, fwd ? 1 : 0, centred, T);
	return true;
}

template <class Op, class L>
bool launch_any_row_round(size_t rows, size_t plane, L l, const Many<Op>& ops, cudaStream_t stream, unsigned centred)
{
	static const Room room = room_of(any_row_round_kernel<Op, L>);
	const size_t many = rows * ops.items;
	const Launch b(MRLANG_WHO, { l.P, many, ops.coils }, PASS_INNER, l.P, 1, many, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	const unsigned grid = (unsigned)((rows + T - 1) / T) * ops.items;
	any_row_round_kernel<Op, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(rows, plane, l, table, ops, centred, T);
	return true;
}

template <class Op, class L>
bool launch_any_inner(cplx* B, ptrdiff_t next, size_t rows, size_t nx, L l, const Outer& outer, const Many<Op>& ops, cudaStream_t stream)
{
	static const Room room = room_of(any_inner_kernel<Op, L>);
	const size_t many = rows * ops.items;
	const Launch b(MRLANG_WHO, { l.P, many, nx }, PASS_INNER, l.P, 1, many, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	const dim3 grid((unsigned)((rows + T - 1) / T), ops.items);
	any_inner_kernel<Op, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(B, next, rows, nx, l, outer, table, ops, T);
	return true;
}

template <class Op, class L>
bool launch_any_mixed(cplx* B, ptrdiff_t next, size_t planes, const LinesAt& where, unsigned count, size_t apart, L l, const Outer& outer, const Many<Op>& ops, cudaStream_t stream)
{
	static const Room room = room_of(any_mixed_kernel<Op, L>);
	const cplx* table = twiddles(l.P);
	const size_t rows = planes * where.blocks(), many = rows * ops.items;
	const unsigned lines = where.beside * count;
	const Launch b(MRLANG_WHO, { l.P, many, where.filled, lines }, PASS_MIXED, l.P, lines, many * lines, room, stream);

	if (nullptr == table)
		return false;

	l.bare = tune().bare;

	const dim3 grid((unsigned)rows, ops.items);
	any_mixed_kernel<Op, L><<<grid, b.threads, shared_of(l.P, lines, b.threads), stream>>>(B, next, where, count, apart, l, outer, table, ops);
	return true;
}

/* Whether the planes went this way (compose::Planes): not where they do not fit the cache, or
 * would leave a card half idle.  `a` lacks what `plane_laid` says. */
template <class L, unsigned BESIDE>
bool launch_any_planes(const Planes& a, const mrlang::planes::Slices& slices, L one, L two, bool keeps, const Many<AnyPlanes>& ops, cudaStream_t stream, const Answer& answer)
{
	const auto kernel = any_planes_kernel<L, BESIDE>;

	static_assert(sizeof(Planes) + 2 * sizeof(L) + sizeof(ops) + sizeof(answer) <= 4096, "more than the arguments of a launch may be");

	return plane_laid(a, slices, kernel, keeps, stream, [&](const Planes& a, unsigned blocks, size_t room) {

		return launched_together(kernel, blocks, room, stream, a, one, two, ops, answer);
	});
}

/* How they are laid out, none: they do not go this way. */
template <class L, unsigned BESIDE>
mrlang::planes::Laid any_planes_laid(const mrlang::planes::Slices& slices) { return plane_layout(slices, any_planes_kernel<L, BESIDE>); }

template <class Op>
bool pass_any_each(size_t places, const Many<Op>& ops, cudaStream_t stream)
{
	static_assert(sizeof(size_t) + sizeof(Many<Op>) <= 4096, "more than the arguments of a launch may be");

	const unsigned threads = threads_for(256);
	const dim3 grid((unsigned)((places + threads - 1) / threads), ops.items);

	any_each_kernel<Op><<<grid, threads, 0, stream>>>(places, ops);
	return true;
}

#ifdef MRLANG_LINES_CUBE

template <unsigned W, bool FORWARD>
bool launch_any_side(const Cube& m, const Many<AnySide>& ops, cudaStream_t stream, const Answer& answer)
{
	const auto go = [&](auto end) {

		using End = decltype(end);
		static const Room room = room_of(any_side_kernel<W, FORWARD, End>);
		const unsigned threads = cube_threads(m.P[2] * W, room);
		const size_t shared = shared_of(m.P[2], W, threads);
		const cplx *table = twiddles(m.P[2]), *along = twiddles(m.P[1]);

		if ((nullptr == table) || (nullptr == along)
				|| (cudaSuccess != cudaFuncSetAttribute(any_side_kernel<W, FORWARD, End>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
			return false;

		any_side_kernel<W, FORWARD, End><<<dim3(m.P[0] * ops.items, m.S), threads, shared, stream>>>(m, table, along, ops, end);
		return true;
	};

	/* 24 lines spill 112 bytes in the kernel that knows of no sums and none in the other, which
	 * takes a volume of 192^3 there and back in 4.1 ms for 4.5 (A40). */
	if constexpr (!FORWARD && (24 == W))
		return go(answer);
	else if constexpr (!FORWARD)
		if (nullptr != answer.last.p)
			return go(answer);

	return go(Unasked{});
}

template <unsigned S, unsigned T>
bool launch_any_turn(const Cube& m, const Many<Weighing>& ops, cplx* grid, ptrdiff_t next, cudaStream_t stream)
{
	static const Room room = room_of(any_turn_kernel<S, T>);
	const size_t shared = shared_of(m.P[0], S * T);
	const cplx* table = twiddles(m.P[0]);

	if ((nullptr == table)
			|| (cudaSuccess != cudaFuncSetAttribute(any_turn_kernel<S, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
		return false;

	any_turn_kernel<S, T><<<dim3((m.P[2] + T - 1) / T, m.W, ops.items), cube_threads(m.P[0] * S * T, room), shared, stream>>>(m, table, ops, grid, next);
	return true;
}

/* The parts of the unit that hold them: the sides with the second, the turns with the third. */
#define MRLANG_ANY_SIDES(W, HOW) \
	HOW template bool mrlang_lines::launch_any_side<W, true>(const mrlang_lines::Cube&, const mrlang_lines::Many<mrlang_lines::AnySide>&, cudaStream_t, const mrlang_lines::Answer&); \
	HOW template bool mrlang_lines::launch_any_side<W, false>(const mrlang_lines::Cube&, const mrlang_lines::Many<mrlang_lines::AnySide>&, cudaStream_t, const mrlang_lines::Answer&);
#define MRLANG_ANY_TURN(S, HOW) \
	HOW template bool mrlang_lines::launch_any_turn<S, mrlang_lines::FEW>(const mrlang_lines::Cube&, const mrlang_lines::Many<mrlang_lines::Weighing>&, mrlang_lines::cplx*, ptrdiff_t, cudaStream_t); \
	HOW template bool mrlang_lines::launch_any_turn<S, mrlang_lines::MORE>(const mrlang_lines::Cube&, const mrlang_lines::Many<mrlang_lines::Weighing>&, mrlang_lines::cplx*, ptrdiff_t, cudaStream_t);

#endif

#define MRLANG_KIND_any_strided(OP, L) template bool mrlang_lines::launch_any_strided<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, const mrlang_lines::Twice<OP>&, cudaStream_t, size_t, bool, const mrlang_lines::Answer&, bool, unsigned);
#define MRLANG_KIND_any_row(OP, L) template bool mrlang_lines::launch_any_row<OP, mrlang_lines::L>(size_t, size_t, mrlang_lines::L, const mrlang_lines::Many<OP>&, cudaStream_t, bool, unsigned);
#define MRLANG_KIND_any_round(OP, L) template bool mrlang_lines::launch_any_round<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, const mrlang_lines::Many<OP>&, cudaStream_t, size_t, const mrlang_lines::Answer&, unsigned, unsigned, bool);
#define MRLANG_KIND_any_row_round(OP, L) template bool mrlang_lines::launch_any_row_round<OP, mrlang_lines::L>(size_t, size_t, mrlang_lines::L, const mrlang_lines::Many<OP>&, cudaStream_t, unsigned);
#define MRLANG_KIND_any_inner(OP, L) template bool mrlang_lines::launch_any_inner<OP, mrlang_lines::L>(mrlang_lines::cplx*, ptrdiff_t, size_t, size_t, mrlang_lines::L, const mrlang_lines::Outer&, const mrlang_lines::Many<OP>&, cudaStream_t);
#define MRLANG_KIND_any_planes(L, N) template bool mrlang_lines::launch_any_planes<mrlang_lines::L, N>(const mrlang_lines::Planes&, const mrlang::planes::Slices&, mrlang_lines::L, mrlang_lines::L, bool, const mrlang_lines::Many<mrlang_lines::AnyPlanes>&, cudaStream_t, const mrlang_lines::Answer&);
/* A length with other factors than these leaves too few registers for two transforms. */
#define MRLANG_ANY_PLANES(L, HOW) \
	HOW MRLANG_KIND_any_planes(L, 1) HOW MRLANG_KIND_any_planes_laid(L, 1) \
	HOW MRLANG_KIND_any_planes(L, mrlang::planes::BESIDE) HOW MRLANG_KIND_any_planes_laid(L, mrlang::planes::BESIDE)
#define MRLANG_KIND_any_planes_laid(L, N) template mrlang::planes::Laid mrlang_lines::any_planes_laid<mrlang_lines::L, N>(const mrlang::planes::Slices&);
#define MRLANG_KIND_any_mixed(OP, L) template bool mrlang_lines::launch_any_mixed<OP, mrlang_lines::L>(mrlang_lines::cplx*, ptrdiff_t, size_t, const mrlang_lines::LinesAt&, unsigned, size_t, mrlang_lines::L, const mrlang_lines::Outer&, const mrlang_lines::Many<OP>&, cudaStream_t);

#endif

#ifndef MRLANG_LINES_LIBRARY

/* `AnyEach` for more images than a thread holds in its registers.  A block has the images of
 * some neighbouring places in its shared memory, and its threads share the rows of the matrix.
 * The long side of one matrix, the frames of a basis, is never held: it goes by a few images
 * at a time. */
#define MRLANG_WIDE_PLACES 32
#define MRLANG_WIDE_IMAGES 32

template <class M>
struct AnyWide {

	AnyEachOf<M> f;
	size_t total;		/* places */

	/* Images the pass writes, or adds up into one. */
	unsigned made() const { return (1 == f.op.matrices) ? f.op.rows : f.op.count; }
	bool takes() const
	{
		return (f.op.matrices > 0) &&
			(((2 == f.op.matrices) ? f.op.count : (f.op.count < f.op.rows) ? f.op.count : f.op.rows) <= MRLANG_ANY_MOST);
	}
	/* Images that are held, sums of images, and those that go by. */
	unsigned held() const { return ((2 == f.op.matrices) || (f.op.count <= MRLANG_ANY_MOST)) ? f.op.count : 0; }
	unsigned sums() const
	{
		if ((2 == f.op.matrices) || (0 == held()))
			return made();

		return ((0 == f.out.image) && (made() > 1)) ? 1 : 0;
	}
	size_t shared() const { return sizeof(cplx) * MRLANG_WIDE_PLACES * (held() + sums() + MRLANG_WIDE_IMAGES); }
};

template <class Wide> // a template: each part of the unit has it
__global__ void wide_kernel(Wide w, unsigned held, unsigned sums)
{
	extern __shared__ __align__(16) unsigned char smem[];

	const unsigned T = MRLANG_WIDE_PLACES, W = MRLANG_WIDE_IMAGES;
	const auto& op = w.f.op;
	const size_t g0 = (size_t)blockIdx.x * T;
	const unsigned some = (w.total - g0 < T) ? (unsigned)(w.total - g0) : T;
	const unsigned made = (1 == op.matrices) ? op.rows : op.count;
	cplx* const all = reinterpret_cast<cplx*>(smem);
	cplx* const sum = all + (size_t)held * T;
	cplx* const few = sum + (size_t)sums * T;

	/* `n` images of the block's places, each value by one thread. */
	const auto each = [&](unsigned n, auto what) {

		for (unsigned k = threadIdx.x; k < n * T; k += blockDim.x) {

			const size_t g = g0 + k % T;

			if (k % T < some) {

				unsigned b, c;
				const unsigned a = w.f.place(g, b, c);

				what(k / T, k % T, a, b, c);
			}
		}
	};
	const auto load = [&](unsigned j, unsigned a, unsigned b, unsigned c) {

		return op.before(w.f.in.p[w.f.in.at(a, b, c) + j * w.f.in.image], j, a, b, c);
	};
	const auto store = [&](unsigned i, cplx v, unsigned a, unsigned b, unsigned c) {

		cplx* const to = w.f.out.p + w.f.out.at(a, b, c) + i * w.f.out.image;

		*to = w.f.out.adds ? cadd(*to, v) : v;
	};
	const auto last = [&](cplx v, unsigned i, unsigned a, unsigned b, unsigned c) {

		return cmul(op.behind(v, i, a, b, c), op.scale);
	};
	/* Row `i` times the images that are held. */
	const auto row = [&](unsigned i, unsigned t, unsigned a, unsigned b, unsigned c) {

		const size_t k = op.there.at(a, b, c);

		return (Table::NOWHERE == k) ? czero() : op.there.template row_times<0>(all + t, T, i, held, k);
	};

	each(held, [&](unsigned j, unsigned t, unsigned a, unsigned b, unsigned c) { all[j * T + t] = load(j, a, b, c); });
	each(sums, [&](unsigned j, unsigned t, unsigned, unsigned, unsigned) { sum[j * T + t] = czero(); });
	__syncthreads();

	if (0 == sums) {

		each(made, [&](unsigned i, unsigned t, unsigned a, unsigned b, unsigned c) { store(i, last(row(i, t, a, b, c), i, a, b, c), a, b, c); });
		return;
	}

	const unsigned length = (0 == held) ? op.count : op.rows;

	for (unsigned begin = 0; begin < length; begin += W) {

		const unsigned n = (length - begin < W) ? length - begin : W;

		each(n, [&](unsigned i, unsigned t, unsigned a, unsigned b, unsigned c) {

			const unsigned at = begin + i;

			few[i * T + t] = (0 == held) ? load(at, a, b, c)
					: (2 == op.matrices) ? op.middle(row(at, t, a, b, c), at, a, b, c) : last(row(at, t, a, b, c), at, a, b, c);
		});
		__syncthreads();

		each(sums, [&](unsigned j, unsigned t, unsigned a, unsigned b, unsigned c) {

			const auto& m = (0 == held) ? op.there : op.back;
			const size_t k = m.at(a, b, c);
			cplx v = sum[j * T + t];

			if ((0 != held) && (1 == op.matrices)) {

				for (unsigned i = 0; i < n; i++)
					v = cadd(v, few[i * T + t]);

			} else if (0 != m.packed) {

				for (unsigned i = 0; (Table::NOWHERE != k) && (i < n); i++)
					v = cadd(v, m(few[i * T + t], j, begin + i, k));

			} else {

				auto part = m;

				part.p += (ptrdiff_t)begin * m.column;
				v = cadd(v, part.template row_times<0>(few + t, T, j, n, k));
			}

			sum[j * T + t] = v;
		});
		__syncthreads();
	}

	if ((0 != held) && (1 == op.matrices)) {	/* added up already */

		each(1, [&](unsigned, unsigned t, unsigned a, unsigned b, unsigned c) { store(0, sum[t], a, b, c); });
		return;
	}

	if ((0 == w.f.out.image) && (made > 1)) {

		each(1, [&](unsigned, unsigned t, unsigned a, unsigned b, unsigned c) {

			cplx v = czero();

			for (unsigned i = 0; i < made; i++)
				v = cadd(v, last(sum[i * T + t], i, a, b, c));

			store(0, v, a, b, c);
		});
		return;
	}

	each(made, [&](unsigned i, unsigned t, unsigned a, unsigned b, unsigned c) { store(i, last(sum[i * T + t], i, a, b, c), a, b, c); });
}

template <class M>
bool pass_wide(const AnyEachOf<M>& op, size_t count, cudaStream_t stream)
{
	const AnyWide<M> w = { op, count };

	/* Long on both sides: the rows a part at a time, each from all images. */
	if (!w.takes()) {

		if ((1 != op.op.matrices) || (0 != op.op.there.packed))
			return false;

		bool ok = true;

		for (unsigned i = 0; ok && (i < op.op.rows); i += MRLANG_ANY_MOST) {

			auto part = op;

			part.op.rows = (op.op.rows - i < MRLANG_ANY_MOST) ? op.op.rows - i : MRLANG_ANY_MOST;
			part.op.there.p += (ptrdiff_t)i * op.op.there.row;
			part.op.behind = op.op.behind.from(i);
			part.out.p += (size_t)i * op.out.image;
			part.out.adds = op.out.adds || ((0 == op.out.image) && (i > 0));
			ok = pass_wide(part, count, stream);
		}

		return ok;
	}

	wide_kernel<<<(unsigned)((count + MRLANG_WIDE_PLACES - 1) / MRLANG_WIDE_PLACES), threads_for(256), w.shared(), stream>>>(w, w.held(), w.sums());
	return true;
}

#endif

/* The places of three axes from their number, over the axes that a table is about or over
 * the others (extents of one there). */
struct Places {

	Divisor n1, n2;

	MRLANG_DEVICE void at(size_t k, unsigned& a, unsigned& b, unsigned& c) const { a = (unsigned)n1(n2(k, c), b); }
};

/* Samples that add up at a place of a short grid (compose::Table), and back from there, or
 * both with a few weights between.  Every place of the short grid goes on its own, with the
 * samples that fall there, so none is written twice and nothing waits for another.
 *
 * The items of a group go one after the other at each place: images that they all read are
 * read once, and what they add to one image is written once.  A pass for every item read the
 * image again for every coil (8 coils on a processor: twice the time). */
enum Way { FALL, RISE, FALL_AND_RISE };

struct AnyFold {

	Side in, out;		/* with the weights that all items share */
	List there, back;	/* of the samples of an item */
	List middle;		/* of its sum at a place, or of that as it is read or written */
	const int *reached, *start, *entries;
	Places grid, samples, rest;
	Divisor each;		/* places of the axes beside the table's */
	unsigned items, adds;	/* `adds`: of all items but the first */
	unsigned kind;		/* of the only weight of a sample, or MIXED (`known_kind`) */
	Way way;
	cplx scale;
	bool rowed;		/* the table has the last axis */

	MRLANG_BOTH_MEMBER bool summed(unsigned item) const { return (0 != ((0 == item) ? out.adds : adds)); }
};

/* The weights of a list asked for one by one. */
struct ByList {

	MRLANG_DEVICE cplx operator()(const List& w, cplx v, unsigned item, unsigned a, unsigned b, unsigned c) const { return w(v, item, a, b, c); }
	MRLANG_DEVICE cplx shared(const List& w, cplx v, unsigned a, unsigned b, unsigned c) const { return w(v, 0, a, b, c); }
};

/* One weight stored as K says, or its conjugate, and what the items share is one complex
 * number at most. */
template <unsigned K>
struct ByKind {

	static MRLANG_DEVICE cplx turned(cplx w, unsigned kind) { return { w.x, (0 != (kind & 1u)) ? -w.y : w.y }; }

	/* The weight itself. */
	MRLANG_DEVICE cplx of(const List& w, unsigned item, unsigned a, unsigned b, unsigned c) const
	{
		if constexpr (compose::AS_IT_IS == K)
			return { 1.f, 0.f };

		const char* const from = w.f0.w + (ptrdiff_t)item * w.f0.step;
		const size_t k = w.f0.at(a, b, c);

		if constexpr (compose::PAIRS == K)
			return turned(pair_of((const __nv_bfloat16*)from, k), w.f0.kind);
		else
			return turned(((const cplx*)from)[k], w.f0.kind);
	}
	MRLANG_DEVICE cplx operator()(const List& w, cplx v, unsigned item, unsigned a, unsigned b, unsigned c) const
	{
		if constexpr (compose::AS_IT_IS == K)
			return v;
		else
			return cmul(v, of(w, item, a, b, c));
	}
	MRLANG_DEVICE cplx shared(const List& w, cplx v, unsigned a, unsigned b, unsigned c) const
	{
		return (0 == w.n) ? v : cmul(v, turned(((const cplx*)w.f0.w)[w.f0.at(a, b, c)], w.f0.kind));
	}
};

/* A short place with its samples. */
struct Fallen {

	unsigned a, b, c;	/* beside the table's axes */
	unsigned i, j, k;	/* on the short grid */
	int from, n;

	MRLANG_DEVICE Fallen(const AnyFold& f, size_t g)
	{
		unsigned beside;
		const size_t which = f.each(g, beside);

		found(f, which, beside);
	}
	MRLANG_DEVICE Fallen(const AnyFold& f, size_t which, size_t beside) { found(f, which, beside); }
	MRLANG_DEVICE void found(const AnyFold& f, size_t which, size_t beside)
	{
		f.rest.at(beside, a, b, c);
		f.grid.at((size_t)f.reached[which], i, j, k);
		i += a, j += b, k += c;
		from = f.start[which];
		n = f.start[which + 1] - from;
	}
	MRLANG_DEVICE void sample(const AnyFold& f, int m, unsigned& x, unsigned& y, unsigned& z) const
	{
		f.samples.at((size_t)f.entries[from + m], x, y, z);
		x += a, y += b, z += c;
	}
};

MRLANG_DEVICE void put(cplx* to, cplx v, bool adds) { *to = adds ? cadd(*to, v) : v; }

/* Up to M samples, held in registers with their weights while a thread goes over the items: a
 * weight is read once for both ways.  Where there are fewer the first is read once more and
 * counts nothing: no choice lies between two reads. */
template <unsigned M, Way WAY, unsigned K>
MRLANG_DEVICE void fold_held(const AnyFold& f, const Fallen& p, ByKind<K> by)
{
	unsigned x[M], y[M], z[M];
	cplx in[M], out[M], w[M];
	const size_t at = (FALL == WAY) ? f.out.at(p.i, p.j, p.k) : f.in.at(p.i, p.j, p.k);

	MRLANG_UNROLL
	for (unsigned m = 0; m < M; m++) {

		p.sample(f, ((int)m < p.n) ? (int)m : 0, x[m], y[m], z[m]);
		out[m] = czero();
	}

	const auto load = [&](unsigned item) {

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++) {

			const cplx v = by.shared(f.in.w, f.in.p[f.in.at(x[m], y[m], z[m]) + item * f.in.image], x[m], y[m], z[m]);
			const float there = ((int)m < p.n) ? 1.f : 0.f;

			in[m] = cscale(v, there);
		}
	};
	const auto store = [&](unsigned item) {

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			if ((int)m < p.n)
				put(f.out.p + f.out.at(x[m], y[m], z[m]) + item * f.out.image,
						cmul(by.shared(f.out.w, out[m], x[m], y[m], z[m]), f.scale), f.summed(item));
	};

	for (unsigned item = 0; item < f.items; item++) {

		cplx v = czero();

		if ((RISE != WAY) && ((0 == item) || (0 != f.in.image)))
			load(item);

		MRLANG_UNROLL
		for (unsigned m = 0; m < M; m++)
			w[m] = by.of((RISE == WAY) ? f.back : f.there, item, x[m], y[m], z[m]);

		if constexpr (RISE != WAY) {

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++)
				v = cadd(v, cmul(in[m], w[m]));

		} else {

			v = f.in.p[at + item * f.in.image];
		}

		v = f.middle(v, item, p.i, p.j, p.k);

		if constexpr (FALL == WAY) {

			put(f.out.p + at + item * f.out.image, cmul(v, f.scale), f.summed(item));

		} else {

			MRLANG_UNROLL
			for (unsigned m = 0; m < M; m++)
				out[m] = cadd(out[m], (RISE == WAY) ? cmul(v, w[m]) : cmulc(v, w[m]));

			if ((0 != f.out.image) || (item + 1 == f.items)) {

				store((0 != f.out.image) ? item : 0);

				MRLANG_UNROLL
				for (unsigned m = 0; m < M; m++)
					out[m] = czero();
			}
		}
	}
}

/* Any number of samples: a thread holds the sums of N items and goes over the samples. */
template <unsigned N, Way WAY, class By>
MRLANG_DEVICE void fold_long(const AnyFold& f, const Fallen& p, By by)
{
	const size_t at = (FALL == WAY) ? f.out.at(p.i, p.j, p.k) : f.in.at(p.i, p.j, p.k);

	for (unsigned first = 0; first < f.items; first += N) {

		const unsigned some = (f.items - first < N) ? f.items - first : N;
		cplx v[N];

		MRLANG_UNROLL
		for (unsigned t = 0; t < N; t++)
			v[t] = czero();

		for (int m = 0; (RISE != WAY) && (m < p.n); m++) {

			unsigned x, y, z;

			p.sample(f, m, x, y, z);

			const cplx* const from = f.in.p + f.in.at(x, y, z);
			cplx in = by.shared(f.in.w, from[first * f.in.image], x, y, z);

			MRLANG_UNROLL
			for (unsigned t = 0; t < N; t++)
				if (t < some) {

					if ((t > 0) && (0 != f.in.image))
						in = by.shared(f.in.w, from[(first + t) * f.in.image], x, y, z);

					v[t] = cadd(v[t], by(f.there, in, first + t, x, y, z));
				}
		}

		MRLANG_UNROLL
		for (unsigned t = 0; t < N; t++)
			if (t < some) {

				if (RISE == WAY)
					v[t] = f.in.p[at + (first + t) * f.in.image];

				v[t] = f.middle(v[t], first + t, p.i, p.j, p.k);

				if (FALL == WAY)
					put(f.out.p + at + (first + t) * f.out.image, cmul(v[t], f.scale), f.summed(first + t));
			}

		for (int m = 0; (FALL != WAY) && (m < p.n); m++) {

			unsigned x, y, z;
			cplx sum = czero();

			p.sample(f, m, x, y, z);

			cplx* const to = f.out.p + f.out.at(x, y, z);
			const auto store = [&](cplx u, unsigned item) {

				put(to + item * f.out.image, cmul(by.shared(f.out.w, u, x, y, z), f.scale), f.summed(item));
			};

			MRLANG_UNROLL
			for (unsigned t = 0; t < N; t++)
				if (t < some) {

					const cplx u = by(f.back, v[t], first + t, x, y, z);

					if (0 != f.out.image)
						store(u, first + t);
					else
						sum = cadd(sum, u);
				}

			if (0 == f.out.image)
				put(to, cmul(by.shared(f.out.w, sum, x, y, z), f.scale), (0 != f.out.adds) || (first > 0));
		}
	}
}

/* `M`: the most samples of a place, 0: more than are held.  Sums and weights of eight items
 * take the registers of a place with eight samples. */
template <unsigned M, Way WAY>
MRLANG_DEVICE void fold_at(const AnyFold& f, const Fallen& p)
{
	const auto run = [&](auto by) {

		if constexpr (0 == M)
			fold_long<8, WAY>(f, p, by);
		else
			fold_held<M, WAY>(f, p, by);
	};

	switch (f.kind) {
	case compose::COMPLEX: run(ByKind<compose::COMPLEX>{}); return;
	case compose::PAIRS: run(ByKind<compose::PAIRS>{}); return;
	case compose::AS_IT_IS: run(ByKind<compose::AS_IT_IS>{}); return;
	default:
		if constexpr (0 == M)
			fold_long<1, WAY>(f, p, ByList{});
	}
}

#ifndef MRLANG_LINES_LIBRARY

/* Threads beside each other take places beside each other in a row: those of the table where it
 * has the last axis (`many` of them), else those of the axes beside it.  The other way about
 * each thread of a block reads eight bytes of a row of its own: 2 x 2 at 256^3 took 12.0 ms,
 * one axis alone, with as many bytes, 2.3 (A40). */
template <unsigned M, Way WAY>
__global__ void any_fold_kernel(size_t places, Divisor many, AnyFold f)
{
	const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (g >= places)
		return;

	unsigned fast;
	const size_t slow = (many.n > 0) ? many(g, fast) : f.each(g, fast);

	fold_at<M, WAY>(f, (many.n > 0) ? Fallen(f, fast, slow) : Fallen(f, slow, fast));
}

/* A pick that reads, sample by sample (`compose::by_samples`): a thread has one sample, or one
 * place of a whole line that is one, looks up where it is read, and goes over the images.  Those
 * that add up do so in a register and are written once.  K: the only weight of a sample as it is
 * stored, or MIXED; a kernel each, so that one with few registers does not wait for the others. */
template <unsigned K>
MRLANG_DEVICE void read_sample(const AnyFold& f, const int* place, size_t sample, size_t beside)
{
	const auto by = [] {

		if constexpr (MIXED == K)
			return ByList{};
		else
			return ByKind<K>{};
	}();
	unsigned a, b, c, x, y, z, i, j, k;

	f.rest.at(beside, a, b, c);
	f.samples.at(sample, x, y, z);
	x += a, y += b, z += c;

	cplx* const to = f.out.p + f.out.at(x, y, z);
	const int which = place[sample];
	const bool one = (0 == f.out.image);

	if (which < 0) {	/* only padding */

		for (unsigned item = 0; item < (one ? 1 : f.items); item++)
			if (!f.summed(item))
				to[item * f.out.image] = czero();

		return;
	}

	f.grid.at((size_t)which, i, j, k);
	i += a, j += b, k += c;

	const cplx* const from = f.in.p + f.in.at(i, j, k);
	cplx sum = czero();

	/* Some are asked for before the first of them is there. */
	for (unsigned item = 0; item < f.items; item += MRLANG_AHEAD) {

		cplx v[MRLANG_AHEAD];

		MRLANG_UNROLL
		for (unsigned t = 0; t < MRLANG_AHEAD; t++)
			v[t] = from[((item + t < f.items) ? item + t : item) * f.in.image];

		MRLANG_UNROLL
		for (unsigned t = 0; t < MRLANG_AHEAD; t++)
			if (item + t < f.items) {

				const cplx u = by(f.back, f.middle(v[t], item + t, i, j, k), item + t, x, y, z);

				if (one)
					sum = cadd(sum, u);
				else
					put(to + (item + t) * f.out.image, cmul(by.shared(f.out.w, u, x, y, z), f.scale), f.summed(item + t));
			}
	}

	if (one)
		put(to, cmul(by.shared(f.out.w, sum, x, y, z), f.scale), 0 != f.out.adds);
}

template <unsigned K>
__global__ void any_read_kernel(size_t places, Divisor many, AnyFold f, const int* place, const int* order)
{
	const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (g >= places)
		return;

	unsigned fast;
	const size_t slow = (many.n > 0) ? many(g, fast) : f.each(g, fast);

	if (nullptr != order)
		read_sample<K>(f, place, (size_t)order[slow], fast);
	else
		read_sample<K>(f, place, (many.n > 0) ? fast : slow, (many.n > 0) ? slow : fast);
}

/* `count`: samples of the table, padding included.  `order`: all of them once, those of one
 * place one after the other, or none.  Then what several of them read comes from the memory once
 * and from the card's cache for the others, however large the image is. */
inline bool pass_read(const AnyFold& f, const int* place, size_t count, const int* order, cudaStream_t stream)
{
	const size_t places = count * f.each.n;
	const unsigned threads = threads_for(256), blocks = (unsigned)((places + threads - 1) / threads);
	const Divisor many(f.rowed ? (unsigned)count : 0);

	switch (f.kind) {
	case compose::COMPLEX: any_read_kernel<compose::COMPLEX><<<blocks, threads, 0, stream>>>(places, many, f, place, order); break;
	case compose::PAIRS: any_read_kernel<compose::PAIRS><<<blocks, threads, 0, stream>>>(places, many, f, place, order); break;
	case compose::AS_IT_IS: any_read_kernel<compose::AS_IT_IS><<<blocks, threads, 0, stream>>>(places, many, f, place, order); break;
	default: any_read_kernel<MIXED><<<blocks, threads, 0, stream>>>(places, many, f, place, order);
	}

	return true;
}

template <unsigned M>
bool pass_fold(const AnyFold& f, size_t count, cudaStream_t stream)
{
	const size_t places = count * f.each.n;
	const unsigned threads = threads_for(256), blocks = (unsigned)((places + threads - 1) / threads);
	const Divisor many(f.rowed ? (unsigned)count : 0);

	switch (f.way) {
	case FALL: any_fold_kernel<M, FALL><<<blocks, threads, 0, stream>>>(places, many, f); break;
	case RISE: any_fold_kernel<M, RISE><<<blocks, threads, 0, stream>>>(places, many, f); break;
	default: any_fold_kernel<M, FALL_AND_RISE><<<blocks, threads, 0, stream>>>(places, many, f);
	}

	return true;
}

#endif

/* Zeros in what a pass writes. */
struct AnyZero {

	Side out;
	Divisor n0, n1, n2;

	MRLANG_DEVICE char load(size_t) const { return 0; }
	MRLANG_DEVICE void store(size_t g, char) const
	{
		unsigned a, b, c;
		const size_t item = n0(n1(n2(g, c), b), a);

		out.p[out.at(a, b, c) + item * out.image] = czero();
	}
};

} // namespace
