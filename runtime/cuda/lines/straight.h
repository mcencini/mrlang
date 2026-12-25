/*
 * The transform of transform.h with its ends elsewhere than in the tile: the first
 * pass takes its values from where the lines lie and the last puts them where they
 * go, without a trip through shared memory at either end.
 *
 * Where the lines lie in the card's cache that trip is a third of a pass.  A40, 5 MiB
 * in the cache, us a launch (1.9 of an empty one), through the tile / straight /
 * cuFFTDx, bench/transform_alone: along columns 256 7.4 / 6.0 / 9.5, 512 9.0 / 7.3 /
 * 17.6; along rows 256 7.1 / 5.8 / 5.5, 512 8.9 / 8.0 / 5.4.  Where they come from the
 * card's memory it gains nothing (docs/design/fitting-the-processor.md), and every end
 * is code of its own in every kernel: so the passes of plane.cuh have it, no others.
 *
 * An end has `line(c)`, whatever finds line c, and `get(line, e)` or `put(line, e, v)`
 * for element e.  `along`: neighbours in memory are neighbours in a line, and
 * neighbouring threads take those; otherwise neighbouring lines.
 */
#pragma once

#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

struct InTile {

	static constexpr bool along = false;

	cplx* tile;
	Row Q;

	MRLANG_DEVICE cplx* line(unsigned c) const { return tile + c; }
	MRLANG_DEVICE cplx get(const cplx* at, unsigned e) const { return at[(size_t)e * Q]; }
	MRLANG_DEVICE void put(cplx* at, unsigned e, cplx v) const { at[(size_t)e * Q] = v; }
};

/* Ends out of functions: what compiles into them is known where a pass is written. */
template <bool ALONG, class Line, class Get>
struct Source {

	static constexpr bool along = ALONG;

	Line line;
	Get get;
};

template <bool ALONG, class Line, class Put>
struct Target {

	static constexpr bool along = ALONG;

	Line line;
	Put put;
};

template <bool ALONG, class Line, class Get>
MRLANG_DEVICE Source<ALONG, Line, Get> source(Line line, Get get) { return { line, get }; }

template <bool ALONG, class Line, class Put>
MRLANG_DEVICE Target<ALONG, Line, Put> target(Line line, Put put) { return { line, put }; }

/* Run k of T lines with `runs` each: its line and its number there. */
template <bool ALONG>
MRLANG_DEVICE void run_of(unsigned k, unsigned T, unsigned runs, unsigned* c, unsigned* m)
{
	if constexpr (ALONG) {

		*c = k / runs;
		*m = k - *c * runs;

	} else {

		split(k, T, c, m);
	}
}

/* `steps<S>` between two ends. */
template <unsigned S>
struct steps_between {

	static constexpr unsigned run = 1u << S;

	template <class W, class From, class To>
	MRLANG_DEVICE static void forward(const From& from, const To& to, unsigned T, unsigned P, unsigned lq, W tw, unsigned filled, unsigned tid, unsigned nthreads)
	{
		const unsigned q = 1u << lq;

		for (unsigned k = tid; k < (P >> S) * T; k += nthreads) {

			unsigned c, m;
			run_of<From::along || To::along>(k, T, P >> S, &c, &m);

			const unsigned pos = m & (q - 1);
			const unsigned base = ((m >> lq) << (S + lq)) + pos;
			cplx r[run];

			const auto in = from.line(c);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = (base + (i << lq) < filled) ? from.get(in, base + (i << lq)) : czero();

			butterfly<S>::forward(r);

			if (0 != pos) {

				cplx w[run];
				butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = cmul(r[i], w[i]);
			}

			const auto out = to.line(c);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				to.put(out, base + (i << lq), r[i]);
		}
	}

	template <class W, class From, class To>
	MRLANG_DEVICE static void inverse(const From& from, const To& to, unsigned T, unsigned P, unsigned lq, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
	{
		const unsigned q = 1u << lq;

		for (unsigned k = tid; k < (P >> S) * T; k += nthreads) {

			unsigned c, m;
			run_of<From::along || To::along>(k, T, P >> S, &c, &m);

			const unsigned pos = m & (q - 1);
			const unsigned base = ((m >> lq) << (S + lq)) + pos;

			if (base >= wanted)
				continue;

			cplx r[run];

			const auto in = from.line(c);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = from.get(in, base + (i << lq));

			if (0 != pos) {

				cplx w[run];
				butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = cmulc(r[i], w[i]);
			}

			butterfly<S>::inverse(r);

			const auto out = to.line(c);

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				if (base + (i << lq) < wanted)
					to.put(out, base + (i << lq), r[i]);
		}
	}
};

/* The stage of the odd factor, the outermost, from an end into the tile. */
template <int M, class W, class From>
MRLANG_DEVICE void odd_from(const From& from, const InTile& to, unsigned T, unsigned P, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const unsigned N = P / M;

	for (unsigned k = tid; k < N * T; k += nthreads) {

		unsigned c, j;
		run_of<From::along>(k, T, N, &c, &j);

		const auto in = from.line(c);
		cplx* const out = to.line(c);

		odd<M, -1>::run(M, tw, N, [&] (unsigned t) {

			return (j + t * N < filled) ? from.get(in, j + t * N) : czero();

		}, [&] (unsigned r, cplx v) {

			to.put(out, j + r * N, (0 == r) ? v : cmul(v, tw[r * j]));
		});
	}
}

template <int M, class W, class To>
MRLANG_DEVICE void odd_to(const InTile& from, const To& to, unsigned T, unsigned P, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const unsigned N = P / M;

	for (unsigned k = tid; k < N * T; k += nthreads) {

		unsigned c, j;
		run_of<To::along>(k, T, N, &c, &j);

		const cplx* const in = from.line(c);
		const auto out = to.line(c);

		odd<M, 1>::run(M, tw, N, [&] (unsigned r) {

			const cplx v = from.get(in, j + r * N);

			return (0 == r) ? v : cmulc(v, tw[r * j]);

		}, [&] (unsigned t, cplx v) {

			if (j + t * N < wanted)
				to.put(out, j + t * N, v);
		});
	}
}

template <class W, class From>
MRLANG_DEVICE void twelve_from(const From& from, const InTile& to, unsigned T, unsigned P, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const unsigned N = P / 12;

	for (unsigned k = tid; k < N * T; k += nthreads) {

		unsigned c, j;
		run_of<From::along>(k, T, N, &c, &j);

		const auto in = from.line(c);
		cplx* const out = to.line(c);
		cplx r[12];

		MRLANG_UNROLL
		for (unsigned i = 0; i < 12; i++)
			r[i] = (j + i * N < filled) ? from.get(in, j + i * N) : czero();

		twelve::down(r, tw, j, [&] (unsigned i, cplx v) { to.put(out, j + i * N, v); });
	}
}

template <class W, class To>
MRLANG_DEVICE void twelve_to(const InTile& from, const To& to, unsigned T, unsigned P, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const unsigned N = P / 12;

	for (unsigned k = tid; k < N * T; k += nthreads) {

		unsigned c, j;
		run_of<To::along>(k, T, N, &c, &j);

		if (j >= wanted)
			continue;

		const cplx* const in = from.line(c);
		const auto out = to.line(c);
		cplx r[12];

		twelve::up(r, tw, j, [&] (unsigned i) { return from.get(in, j + i * N); });

		MRLANG_UNROLL
		for (unsigned i = 0; i < 12; i++)
			if (j + i * N < wanted)
				to.put(out, j + i * N, r[i]);
	}
}

/* Whether a length goes straight: a first and a last pass that are not the same, of
 * kinds there is code for.  64, 96, 128, 192, 256, 320, 384, 512, ... */
template <class L>
MRLANG_DEVICE bool goes_straight(L l, unsigned filled)
{
	if constexpr (!std::is_same<L, Light>::value)
		return false;

	if (l.bare || (0 != halved(l, filled)) || ((1 != l.odd) && (3 != l.odd) && (5 != l.odd)))
		return false;

	const Passes passes = passes_of(l.log2 - l.joined);

	return (passes.least >= 3) && (passes.count + ((1 == l.odd) ? 0 : 1) >= 2);
}

/* A pass in between, from the tile to the tile: once to a unit. */
template <class W>
MRLANG_ONCE void between_forward(cplx* tile, Row Q, unsigned T, unsigned P, unsigned S, unsigned lq, const cplx* table, unsigned tid, unsigned nthreads)
{
	const Laid<W> tw{ table };

	if (3 == S)
		steps<3>::forward(tile, Q, T, P, lq, tw, P, tid, nthreads);
	else
		steps<4>::forward(tile, Q, T, P, lq, tw, P, tid, nthreads);
}

template <class W>
MRLANG_ONCE void between_inverse(cplx* tile, Row Q, unsigned T, unsigned P, unsigned S, unsigned lq, const cplx* table, unsigned tid, unsigned nthreads)
{
	const Laid<W> tw{ table };

	if (3 == S)
		steps<3>::inverse(tile, Q, T, P, lq, tw, P, tid, nthreads);
	else
		steps<4>::inverse(tile, Q, T, P, lq, tw, P, tid, nthreads);
}

template <class From, class To, class W>
MRLANG_DEVICE void one_forward(unsigned S, const From& from, const To& to, unsigned T, unsigned P, unsigned lq, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	if (3 == S)
		steps_between<3>::forward(from, to, T, P, lq, tw, filled, tid, nthreads);
	else
		steps_between<4>::forward(from, to, T, P, lq, tw, filled, tid, nthreads);
}

template <class From, class To, class W>
MRLANG_DEVICE void one_inverse(unsigned S, const From& from, const To& to, unsigned T, unsigned P, unsigned lq, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	if (3 == S)
		steps_between<3>::inverse(from, to, T, P, lq, tw, wanted, tid, nthreads);
	else
		steps_between<4>::inverse(from, to, T, P, lq, tw, wanted, tid, nthreads);
}

/* `forward` from one end to another.  With `InTile` for `to`, the pass at the
 * frequencies is left to `turned_round` (`but` of `forward`) if BUT.  A synchronisation
 * follows every pass that ends in the tile. */
template <bool BUT, class From, class To, class W>
MRLANG_DEVICE void forward_straight(const From& from, const To& to, const InTile& in, unsigned T, Length l, W tw, unsigned filled, unsigned tid, unsigned nthreads)
{
	const Passes passes = passes_of(l.log2 - l.joined);
	const unsigned count = passes.count - (BUT ? 1 : 0);
	unsigned left = l.log2 - l.joined, i = 0;

	if (0 != l.joined) {

		twelve_from(from, in, T, l.P, tw, filled, tid, nthreads);

	} else if (3 == l.odd) {

		odd_from<3>(from, in, T, l.P, tw, filled, tid, nthreads);

	} else if (5 == l.odd) {

		odd_from<5>(from, in, T, l.P, tw, filled, tid, nthreads);

	} else {

		left -= passes.steps(i);
		one_forward(passes.steps(i++), from, in, T, l.P, left, tw, filled, tid, nthreads);
	}

	MRLANG_SYNC();

	for (; i < count; i++) {

		const unsigned S = passes.steps(i);

		left -= S;

		if (!BUT && (i + 1 == count)) {

			one_forward(S, in, to, T, l.P, left, tw, l.P, tid, nthreads);

		} else {

			between_forward<W>(in.tile, in.Q, T, l.P, S, left, start_of(tw), tid, nthreads);
			MRLANG_SYNC();
		}
	}
}

/* `inverse` from one end to another; BUT: its first pass is done and lies in the tile. */
template <bool BUT, class From, class To, class W>
MRLANG_DEVICE void inverse_straight(const From& from, const To& to, const InTile& in, unsigned T, Length l, W tw, unsigned wanted, unsigned tid, unsigned nthreads)
{
	const Passes passes = passes_of(l.log2 - l.joined);
	const unsigned ends = (1 == l.odd) ? 1 : 0;	/* the pass of the power of two that ends all */
	unsigned done = 0, i = passes.count;

	if (BUT) {

		done += passes.steps(--i);

	} else {

		const unsigned S = passes.steps(--i);

		one_inverse(S, from, in, T, l.P, 0, tw, l.P, tid, nthreads);
		MRLANG_SYNC();
		done += S;
	}

	while (i > ends) {

		const unsigned S = passes.steps(--i);

		between_inverse<W>(in.tile, in.Q, T, l.P, S, done, start_of(tw), tid, nthreads);
		MRLANG_SYNC();
		done += S;
	}

	if (0 != ends)
		one_inverse(passes.steps(0), in, to, T, l.P, done, tw, wanted, tid, nthreads);
	else if (0 != l.joined)
		twelve_to(in, to, T, l.P, tw, wanted, tid, nthreads);
	else if (3 == l.odd)
		odd_to<3>(in, to, T, l.P, tw, wanted, tid, nthreads);
	else
		odd_to<5>(in, to, T, l.P, tw, wanted, tid, nthreads);
}

/* `there_and_back` between two ends. */
template <class From, class To, class W, class Start, class Op>
MRLANG_DEVICE void there_and_back_straight(const From& from, const To& to, const InTile& in, unsigned T, Length l, W tw, unsigned filled, unsigned centred,
		unsigned live, unsigned tid, unsigned nthreads, const Start& start, const Op& op)
{
	const Passes passes = passes_of(l.log2 - l.joined);

	forward_straight<true>(from, in, in, T, l, tw, filled, tid, nthreads);

	if (3 == passes.steps(passes.count - 1))
		turned_round<3>(in.tile, in.Q, T, l, centred, live, tid, nthreads, start, op);
	else
		turned_round<4>(in.tile, in.Q, T, l, centred, live, tid, nthreads, start, op);

	MRLANG_SYNC();
	inverse_straight<true>(in, to, in, T, l, tw, filled, tid, nthreads);
}

} // namespace mrlang_lines
