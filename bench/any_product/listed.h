/*
 * Passes whose factors are read from a list at run time.
 *
 * A generated line kernel (mri-emit-lines) writes the factors next to a transform into
 * what the first pass loads, the innermost pass does and the last pass stores, so that
 * every product is code of its own.  Here the same passes (runtime/cuda/lines/lines.cuh,
 * unchanged) get a load, a middle and a store that read which factors there are.  One
 * compiled kernel then takes any number and any kind of them.
 *
 * On a processor a factor is a loop over a run of neighbours that lies in the first cache:
 * the choice of its kind is made once a run.  On a card it is made for every value; it is
 * the same for all threads, so no thread waits for another.  The factors are members and no
 * array: an array read at a run-time index goes to the thread's stack, in the card's memory.
 */
#pragma once

#include "lines.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace mrlang_lines MRLANG_LOCAL {

enum Kind : unsigned { MUL, MUL_CONJ, SCALE, SCALE_BF16, PAIR, PAIR_CONJ, REAL_PART };

/* The kind of a factor's adjoint. */
MRLANG_DEVICE constexpr unsigned turned_over(unsigned kind)
{
	return ((MUL == (kind & ~1u)) || (PAIR == (kind & ~1u))) ? kind ^ 1u : kind;
}

/* A factor that acts on one place at a time.  `s`: how far its weights go for a step along
 * the first, the middle and the innermost axis (0: alike along it); `full`: as the image. */
struct Factor {

	const void* w;
	size_t coil;	/* bytes from a coil to the next */
	unsigned s0, s1, s2;
	unsigned short kind;
	unsigned short full;
};

/* `v` through a factor or its adjoint.  Its fields come as values, read whether there is
 * such a factor or not: read under the condition, the compiler joins the reads of several
 * factors into one through a chosen address, and the whole list goes to the thread's stack. */
template <bool ADJOINT>
MRLANG_DEVICE cplx passed(cplx v, const char* from, size_t k, unsigned kind)
{
	switch (ADJOINT ? turned_over(kind) : kind) {
	case MUL: return cmul(v, ((const cplx*)from)[k]);
	case MUL_CONJ: return cmulc(v, ((const cplx*)from)[k]);
	case SCALE: return cscale(v, ((const float*)from)[k]);
	case SCALE_BF16: return cscale(v, widen(((const __nv_bfloat16*)from)[k]));
	case PAIR: return cmul(v, pair_of((const __nv_bfloat16*)from, k));
	case PAIR_CONJ: return cmulc(v, pair_of((const __nv_bfloat16*)from, k));
	default: v.y = 0.f; return v;
	}
}

#define MRLANG_LISTED 4

struct List {

	Factor f0, f1, f2, f3;
	unsigned n;

	MRLANG_DEVICE cplx at(cplx v, unsigned coil, size_t g, unsigned a, unsigned b, unsigned c) const
	{
		const char* const w0 = (const char*)f0.w + coil * f0.coil;
		const size_t k0 = f0.full ? g : (size_t)a * f0.s0 + (size_t)b * f0.s1 + c * f0.s2;
		const unsigned t0 = f0.kind;
		const char* const w1 = (const char*)f1.w + coil * f1.coil;
		const size_t k1 = f1.full ? g : (size_t)a * f1.s0 + (size_t)b * f1.s1 + c * f1.s2;
		const unsigned t1 = f1.kind;
		const char* const w2 = (const char*)f2.w + coil * f2.coil;
		const size_t k2 = f2.full ? g : (size_t)a * f2.s0 + (size_t)b * f2.s1 + c * f2.s2;
		const unsigned t2 = f2.kind;
		const char* const w3 = (const char*)f3.w + coil * f3.coil;
		const size_t k3 = f3.full ? g : (size_t)a * f3.s0 + (size_t)b * f3.s1 + c * f3.s2;
		const unsigned t3 = f3.kind;
		const unsigned many = n;

		if (many > 0) v = passed<false>(v, w0, k0, t0);
		if (many > 1) v = passed<false>(v, w1, k1, t1);
		if (many > 2) v = passed<false>(v, w2, k2, t2);
		if (many > 3) v = passed<false>(v, w3, k3, t3);
		return v;
	}

	MRLANG_DEVICE cplx adjoint(cplx v, unsigned coil, size_t g, unsigned a, unsigned b, unsigned c) const
	{
		const char* const w0 = (const char*)f0.w + coil * f0.coil;
		const size_t k0 = f0.full ? g : (size_t)a * f0.s0 + (size_t)b * f0.s1 + c * f0.s2;
		const unsigned t0 = f0.kind;
		const char* const w1 = (const char*)f1.w + coil * f1.coil;
		const size_t k1 = f1.full ? g : (size_t)a * f1.s0 + (size_t)b * f1.s1 + c * f1.s2;
		const unsigned t1 = f1.kind;
		const char* const w2 = (const char*)f2.w + coil * f2.coil;
		const size_t k2 = f2.full ? g : (size_t)a * f2.s0 + (size_t)b * f2.s1 + c * f2.s2;
		const unsigned t2 = f2.kind;
		const char* const w3 = (const char*)f3.w + coil * f3.coil;
		const size_t k3 = f3.full ? g : (size_t)a * f3.s0 + (size_t)b * f3.s1 + c * f3.s2;
		const unsigned t3 = f3.kind;
		const unsigned many = n;

		if (many > 3) v = passed<true>(v, w3, k3, t3);
		if (many > 2) v = passed<true>(v, w2, k2, t2);
		if (many > 1) v = passed<true>(v, w1, k1, t1);
		if (many > 0) v = passed<true>(v, w0, k0, t0);
		return v;
	}
};

/* A normal operator: what stores is the adjoint of what loads. */
struct Lists {

	List in, mid;
	unsigned coil;	/* the one at hand: weights are found from it where they are read, */
	unsigned real;	/* as pointers made ahead stay in registers.  A real part is first in `in`. */

	MRLANG_BOTH_MEMBER const List& into(void) const { return in; }
	MRLANG_BOTH_MEMBER const List& between(void) const { return mid; }

	MRLANG_BOTH_MEMBER Lists of(size_t c) const
	{
		Lists l = *this;
		l.coil += (unsigned)c;
		return l;
	}

	MRLANG_DEVICE cplx load(cplx v, size_t g, unsigned a, unsigned b, unsigned c) const { return in.at(v, coil, g, a, b, c); }
	MRLANG_DEVICE cplx middle(cplx v, size_t g, unsigned a, unsigned b, unsigned c) const { return mid.at(v, 0, g, a, b, c); }
	MRLANG_DEVICE cplx store(cplx v, size_t g, unsigned a, unsigned b, unsigned c) const { return in.adjoint(v, coil, g, a, b, c); }

	/* What `in` multiplies by, in one number: kept from the way there to the way back
	 * (plane.cuh, `load_keeping`), however many factors there are. */
	MRLANG_DEVICE cplx there(cplx v, size_t g, unsigned a, unsigned b, unsigned c, cplx* slot) const
	{
		cplx w;
		w.x = 1.f;
		w.y = 0.f;
		w = in.at(w, coil, g, a, b, c);
		*slot = w;

		if (real)
			v.y = 0.f;

		return cmul(v, w);
	}

	MRLANG_DEVICE cplx back(cplx v, const cplx* slot) const
	{
		v = cmulc(v, *slot);

		if (real)
			v.y = 0.f;

		return v;
	}
};

/* What the next call takes: beside its arguments, as `asked()` is. */
inline Lists& listed(void)
{
	static Lists lists;
	return lists;
}

/* The same lists, left in the card's memory: for kernels that take many runs at once, whose
 * lists would not fit the 4096 bytes of a launch's arguments, nor a thread's registers. */
struct Kept {

	const Lists* l;
	unsigned coil;

	MRLANG_BOTH_MEMBER const List& into(void) const { return l->in; }
	MRLANG_BOTH_MEMBER const List& between(void) const { return l->mid; }

	MRLANG_DEVICE cplx load(cplx v, size_t g, unsigned a, unsigned b, unsigned c) const { return l->in.at(v, coil, g, a, b, c); }
	MRLANG_DEVICE cplx middle(cplx v, size_t g, unsigned a, unsigned b, unsigned c) const { return l->mid.at(v, 0, g, a, b, c); }
	MRLANG_DEVICE cplx store(cplx v, size_t g, unsigned a, unsigned b, unsigned c) const { return l->in.adjoint(v, coil, g, a, b, c); }

	MRLANG_DEVICE cplx there(cplx v, size_t g, unsigned a, unsigned b, unsigned c, cplx* slot) const
	{
		cplx w;
		w.x = 1.f;
		w.y = 0.f;
		w = l->in.at(w, coil, g, a, b, c);
		*slot = w;

		if (l->real)
			v.y = 0.f;

		return cmul(v, w);
	}

	MRLANG_DEVICE cplx back(cplx v, const cplx* slot) const
	{
		v = cmulc(v, *slot);

		if (l->real)
			v.y = 0.f;

		return v;
	}
};

inline Kept kept(size_t c)
{
#ifndef __CUDACC__
	return Kept{ &listed(), (unsigned)c };
#else
	/* Each content once, never written again: a kernel may still be reading it. */
	static std::vector<std::pair<Lists, const Lists*>> all;

	for (const auto& [here, there] : all)
		if (0 == memcmp(&here, &listed(), sizeof(Lists)))
			return Kept{ there, (unsigned)c };

	void* there = nullptr;

	if (   (cudaSuccess != cudaMalloc(&there, sizeof(Lists)))
	    || (cudaSuccess != cudaMemcpy(there, &listed(), sizeof(Lists), cudaMemcpyHostToDevice)))
		abort();

	all.push_back({ listed(), (const Lists*)there });
	return Kept{ (const Lists*)there, (unsigned)c };
#endif
}

#ifndef __CUDACC__

enum : unsigned { NONE = REAL_PART + 1, KINDS };

/* Where factor K has its weights, for neighbours from place `k` on, and one of them. */
template <unsigned K>
inline auto weights_at(const Factor& f, size_t k)
{
	if constexpr ((MUL == K) || (MUL_CONJ == K))
		return (const cplx*)f.w + k;
	else if constexpr (SCALE == K)
		return (const float*)f.w + k;
	else if constexpr (SCALE_BF16 == K)
		return (const __nv_bfloat16*)f.w + k;
	else
		return (const __nv_bfloat16*)f.w + 2 * k;
}

template <unsigned K, class W>
inline cplx through(cplx v, const W* __restrict w, size_t i)
{
	if constexpr (MUL == K)
		return cmul(v, w[i]);
	else if constexpr (MUL_CONJ == K)
		return cmulc(v, w[i]);
	else if constexpr ((SCALE == K) || (SCALE_BF16 == K))
		return cscale(v, widen(w[i]));
	else if constexpr (PAIR == K)
		return cmul(v, pair_of(w, i));
	else if constexpr (PAIR_CONJ == K)
		return cmulc(v, pair_of(w, i));
	else if constexpr (REAL_PART == K)
		return cplx{ v.x, 0.f };
	else
		return v;
}

/* Two factors over a run in one loop.  ADD: added, scaled, to what is there. */
typedef void (*Run2)(const Factor& f, const Factor& g, size_t kf, size_t kg, const cplx* from, cplx* to, float scale, size_t n);

template <unsigned A, unsigned B, bool ADD>
void run2(const Factor& f, const Factor& g, size_t kf, size_t kg, const cplx* from, cplx* to, float scale, size_t n)
{
	const auto* __restrict a = weights_at<A>(f, kf);
	const auto* __restrict b = weights_at<B>(g, kg);
	const size_t sa = f.s2, sb = g.s2;

	const auto loop = [&](auto at, auto bt) {

		MRLANG_APART
		for (size_t i = 0; i < n; i++) {

			const cplx v = through<B>(through<A>(from[i], a, at(i)), b, bt(i));

			to[i] = ADD ? cadd(to[i], cscale(v, scale)) : v;
		}
	};
	const auto same = [](size_t i) { return i; };
	const auto still = [](size_t) { return (size_t)0; };

	if ((0 != sa) && (0 != sb))
		loop(same, same);
	else if (0 != sa)
		loop(same, still);
	else if (0 != sb)
		loop(still, same);
	else
		loop(still, still);
}

template <bool ADD, size_t... I>
inline const Run2* all_run2(std::index_sequence<I...>)
{
	static const Run2 all[] = { run2<I / KINDS, I % KINDS, ADD>... };
	return all;
}

/* The list over `n` neighbours from place `g` of a grid of `size`: `from` through it into
 * `to`, or its adjoint added there.  Some at a time, none of them past the end of a row. */
template <bool ADD>
void over_run(const List& l, unsigned coil, const size_t* size, size_t g, size_t n, const cplx* from, cplx* to, float scale)
{
	const Run2* set = all_run2<false>(std::make_index_sequence<KINDS * KINDS>());
	const Run2* add = all_run2<true>(std::make_index_sequence<KINDS * KINDS>());
	static const Factor none = { nullptr, 0, 0, 0, 1, NONE, 1 };
	const Factor* all[] = { &l.f0, &l.f1, &l.f2, &l.f3 };
	Factor f[4];

	for (unsigned i = 0; i < l.n; i++) {

		f[i] = *all[ADD ? l.n - 1 - i : i];
		f[i].kind = (unsigned short)(ADD ? turned_over(f[i].kind) : f[i].kind);
		f[i].w = (const char*)f[i].w + coil * f[i].coil;
	}

	const unsigned pairs = (l.n > 2) ? (l.n + 1) / 2 : 1;
	cplx some[512];

	while (n > 0) {

		const size_t c = g % size[2], ab = g / size[2], a = ab / size[1], b = ab % size[1];
		const size_t here = std::min(std::min(n, (size_t)512), size[2] - c);
		const cplx* v = from;

		for (unsigned p = 0; p < pairs; p++) {

			const bool last = p + 1 == pairs;
			const Factor& x = (2 * p < l.n) ? f[2 * p] : none;
			const Factor& y = (2 * p + 1 < l.n) ? f[2 * p + 1] : none;
			cplx* const into = (last || !ADD) ? to : some;
			const auto at = [&](const Factor& w) { return a * w.s0 + b * w.s1 + c * w.s2; };

			((last && ADD) ? add : set)[x.kind * KINDS + y.kind](x, y, at(x), at(y), v, into, scale, here);
			v = into;
		}

		from += here;
		to += here;
		g += here;
		n -= here;
	}
}
#endif

} // namespace
