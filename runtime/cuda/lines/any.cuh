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

#include "lines.cuh"
#include "../../common/compose.h"

namespace mrlang_lines MRLANG_LOCAL {

namespace compose = mrlang::compose;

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
	default: return v;
	}
}

struct Listed {

	const char* w;
	ptrdiff_t step;		/* bytes to those of the next image of a group */
	unsigned s0, s1, s2;	/* entries for a step along each axis */
	unsigned kind;

	MRLANG_DEVICE size_t at(unsigned a, unsigned b, unsigned c) const { return (size_t)a * s0 + (size_t)b * s1 + (size_t)c * s2; }
};

#define MRLANG_LISTED 4

struct List {

	Listed f0, f1, f2, f3;
	unsigned n;

	/* The fields come as values, read whether there is such a weight or not: read under
	 * the condition, the compiler joins the reads of several into one through a chosen
	 * address, and the list goes to the thread's stack. */
	MRLANG_DEVICE cplx operator()(cplx v, unsigned image, unsigned a, unsigned b, unsigned c) const
	{
		const char* const w0 = f0.w + (ptrdiff_t)image * f0.step;
		const char* const w1 = f1.w + (ptrdiff_t)image * f1.step;
		const char* const w2 = f2.w + (ptrdiff_t)image * f2.step;
		const char* const w3 = f3.w + (ptrdiff_t)image * f3.step;
		const size_t k0 = f0.at(a, b, c), k1 = f1.at(a, b, c), k2 = f2.at(a, b, c), k3 = f3.at(a, b, c);
		const unsigned t0 = f0.kind, t1 = f1.kind, t2 = f2.kind, t3 = f3.kind;
		const unsigned many = n;

		if (many > 0) v = weighed(v, w0, k0, t0);
		if (many > 1) v = weighed(v, w1, k1, t1);
		if (many > 2) v = weighed(v, w2, k2, t2);
		if (many > 3) v = weighed(v, w3, k3, t3);
		return v;
	}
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

	MRLANG_DEVICE size_t at(unsigned a, unsigned b, unsigned c) const { return ((size_t)a * e1 + b) * e2 + c; }
};

/* A transform along axis AX of an image.  Places are counted over lines of the transform's
 * length, whatever part of them is kept. */
template <int AX>
struct AnyLine {

	Side in, out;
	unsigned d1, d2;	/* of the image as the pass counts it */
	cplx scale;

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

	MRLANG_DEVICE cplx take(unsigned a, unsigned b, unsigned c) const
	{
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;

		j -= in.from;

		if (j >= in.n)
			return czero();

		return in.w(in.p[in.at(a, b, c)], 0, a, b, c);
	}

	MRLANG_DEVICE void put(cplx v, unsigned a, unsigned b, unsigned c) const
	{
		unsigned& j = (0 == AX) ? a : (1 == AX) ? b : c;

		j -= out.from;

		if (j >= out.n)
			return;

		v = cmul(out.w(v, 0, a, b, c), scale);
		cplx* const to = out.p + out.at(a, b, c);
		*to = out.adds ? cadd(*to, v) : v;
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
#endif
};

struct Table {

	const char* p;
	ptrdiff_t row, column;	/* bytes */
	unsigned s0, s1, s2;
	unsigned kind, packed;

	/* `v` times the entry of row `i` and column `j`. */
	MRLANG_DEVICE cplx operator()(cplx v, unsigned i, unsigned j, size_t k) const
	{
		if (0 == packed)
			return weighed(v, p + (ptrdiff_t)i * row + (ptrdiff_t)j * column, k, kind);

		const unsigned lo = (i < j) ? i : j, hi = (i < j) ? j : i;

		return weighed(v, p + (ptrdiff_t)(lo + hi * (hi + 1) / 2) * row, k, ((i > j) && (compose::REALS != kind) && (compose::BF16 != kind)) ? kind ^ 1u : kind);
	}
	MRLANG_DEVICE size_t at(unsigned a, unsigned b, unsigned c) const { return (size_t)a * s0 + (size_t)b * s1 + (size_t)c * s2; }
};

/* What happens to the values of a group of images at one place: weights, a matrix or none,
 * weights along its rows and a matrix back, weights. */
struct Across {

	List before, middle, behind;
	Table there, back;
	unsigned count, rows;	/* images, rows of the matrix */
	unsigned matrices;
	unsigned d1, d2;	/* of the image, to find a place from its number */
	cplx scale;

	/* `v` holds the images, `to` gets them; they may be the same unless there is one matrix. */
	template <unsigned R>
	MRLANG_DEVICE void apply(cplx* v, cplx* to, unsigned a, unsigned b, unsigned c) const
	{
		const unsigned many = (0 != R) ? R : count;

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			v[j] = before(v[j], j, a, b, c);

		if (0 == matrices) {

			MRLANG_UNROLL
			for (unsigned j = 0; j < many; j++)
				to[j] = cmul(behind(middle(v[j], j, a, b, c), j, a, b, c), scale);

			return;
		}

		const size_t k = there.at(a, b, c);

		if (1 == matrices) {

			for (unsigned i = 0; i < rows; i++) {

				cplx s = czero();

				MRLANG_UNROLL
				for (unsigned j = 0; j < many; j++)
					s = cadd(s, there(v[j], i, j, k));

				to[i] = cmul(behind(s, i, a, b, c), scale);
			}

			return;
		}

		const size_t l = back.at(a, b, c);
		cplx sum[(0 != R) ? R : MRLANG_LINES_MOST];

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			sum[j] = czero();

		for (unsigned i = 0; i < rows; i++) {

			cplx s = czero();

			MRLANG_UNROLL
			for (unsigned j = 0; j < many; j++)
				s = cadd(s, there(v[j], i, j, k));

			s = middle(s, i, a, b, c);

			MRLANG_UNROLL
			for (unsigned j = 0; j < many; j++)
				sum[j] = cadd(sum[j], back(s, j, i, l));
		}

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			to[j] = cmul(behind(sum[j], j, a, b, c), scale);
	}

#ifndef MRLANG_LINES_LIBRARY
	/* In the innermost pass, between a transform and its adjoint. */
	MRLANG_DEVICE cplx mid(size_t g, cplx v) const
	{
		apply<1>(&v, &v, (unsigned)(g / d2 / d1), (unsigned)(g / d2 % d1), (unsigned)(g % d2));
		return v;
	}
	template <unsigned R>
	MRLANG_DEVICE void mixed(size_t g, cplx* v) const
	{
		const unsigned a = (unsigned)(g / d2 / d1), b = (unsigned)(g / d2 % d1), c = (unsigned)(g % d2);

		if (1 != matrices) {

			apply<R>(v, v, a, b, c);
			return;
		}

		cplx to[(0 != R) ? R : MRLANG_LINES_MOST];

		apply<R>(v, to, a, b, c);

		MRLANG_UNROLL
		for (unsigned j = 0; j < ((0 != R) ? R : count); j++)
			v[j] = to[j];
	}
#else
	void run(cplx* v, size_t S, cplx* to, size_t D, unsigned a, unsigned b, unsigned c, size_t n) const;
	void mix(size_t g, cplx* v) const;
	void mix_run(size_t g, cplx* row, size_t S, size_t n) const;
#endif
};

/* The same as a pass of its own, from arrays to arrays. */
struct AnyEach {

	Side in, out;
	Across op;
	unsigned n1, n2;

	MRLANG_DEVICE char load(size_t) const { return 0; }
	template <unsigned R>
	MRLANG_DEVICE void at(size_t g) const
	{
		const unsigned a = (unsigned)(g / n2 / n1), b = (unsigned)(g / n2 % n1), c = (unsigned)(g % n2);
		const unsigned many = (0 != R) ? R : op.count;
		const cplx* const from = in.p + in.at(a, b, c);
		cplx* const to = out.p + out.at(a, b, c);
		cplx v[(0 != R) ? R : MRLANG_LINES_MOST], w[MRLANG_LINES_MOST];

		MRLANG_UNROLL
		for (unsigned j = 0; j < many; j++)
			v[j] = from[j * in.image];

		op.apply<R>(v, w, a, b, c);

		const unsigned made = (1 == op.matrices) ? op.rows : op.count;

		if ((0 == out.image) && (made > 1)) {	/* they add up */

			for (unsigned j = 1; j < made; j++)
				w[0] = cadd(w[0], w[j]);

			*to = out.adds ? cadd(*to, w[0]) : w[0];
			return;
		}

		for (unsigned j = 0; j < made; j++)
			to[j * out.image] = out.adds ? cadd(to[j * out.image], w[j]) : w[j];
	}
	MRLANG_DEVICE void store(size_t g, char) const
	{
		switch (op.count) {
		case 1: at<1>(g); return;
		case 2: at<2>(g); return;
		case 3: at<3>(g); return;
		case 4: at<4>(g); return;
		case 6: at<6>(g); return;
		case 8: at<8>(g); return;
		default: at<0>(g);
		}
	}
};

/* The places of three axes from their number, over the axes that a table is about or over
 * the others (extents of one there). */
struct Places {

	unsigned n1, n2;

	MRLANG_DEVICE void at(size_t k, unsigned& a, unsigned& b, unsigned& c) const
	{
		a = (unsigned)(k / n2 / n1);
		b = (unsigned)(k / n2 % n1);
		c = (unsigned)(k % n2);
	}
};

/* Samples from the places of a grid that a table names (compose::Table), and back: every
 * place adds up what came from it, so that none is written twice. */
struct AnyPick {

	Side in, out;
	const int *place, *reached, *start, *entries;
	Places grid, samples, rest;
	size_t each;		/* places of the axes beside the table's */
	unsigned forward;
	cplx scale;

	MRLANG_DEVICE cplx read(size_t from, const Places& of, unsigned a, unsigned b, unsigned c) const
	{
		unsigned i, j, k;

		of.at(from, i, j, k);
		return in.w(in.p[in.at(a + i, b + j, c + k)], 0, a + i, b + j, c + k);
	}

	MRLANG_DEVICE char load(size_t) const { return 0; }
	MRLANG_DEVICE void store(size_t g, char) const
	{
		const size_t which = g / each;
		unsigned a, b, c, i, j, k;
		cplx v = czero();

		rest.at(g % each, a, b, c);

		if (0 != forward) {

			if (place[which] >= 0)
				v = read((size_t)place[which], grid, a, b, c);

			samples.at(which, i, j, k);

		} else {

			for (int e = start[which]; e < start[which + 1]; e++)
				v = cadd(v, read((size_t)entries[e], samples, a, b, c));

			grid.at((size_t)reached[which], i, j, k);
		}

		a += i, b += j, c += k;
		v = cmul(out.w(v, 0, a, b, c), scale);

		cplx* const to = out.p + out.at(a, b, c);

		*to = (0 != out.adds) ? cadd(*to, v) : v;
	}
};

/* Zeros in what a pass writes. */
struct AnyZero {

	Side out;
	unsigned n1, n2;

	MRLANG_DEVICE char load(size_t) const { return 0; }
	MRLANG_DEVICE void store(size_t g, char) const
	{
		out.p[out.at((unsigned)(g / n2 / n1), (unsigned)(g / n2 % n1), (unsigned)(g % n2))] = czero();
	}
};

} // namespace
