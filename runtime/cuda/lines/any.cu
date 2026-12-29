/* Any product as passes (any.cuh): the entries, and what a processor does with a run. */
#include "any.cuh"
#include "pair.cuh"
#include "expand.cuh"

#include <map>
#include <memory>
#include <new>

using namespace mrlang_lines;

#ifdef MRLANG_LINES_LIBRARY
MRLANG_KINDS(strided, mrlang_lines::AnyLine<0>)
MRLANG_KINDS(strided, mrlang_lines::AnyLine<1>)
MRLANG_KINDS(row, mrlang_lines::AnyLine<2>)
MRLANG_KINDS(inner, mrlang_lines::Across)
MRLANG_KINDS(mixed, mrlang_lines::Across)
#else
MRLANG_KINDS(any_strided, mrlang_lines::AnyLine<0>)
MRLANG_KINDS(any_strided, mrlang_lines::AnyLine<1>)
MRLANG_KINDS(any_row, mrlang_lines::AnyLine<2>)
MRLANG_KINDS(any_round, mrlang_lines::AnyRound<0>)
MRLANG_KINDS(any_round, mrlang_lines::AnyRound<1>)
MRLANG_KINDS(any_strided, mrlang_lines::AnyFalling<0>)
MRLANG_KINDS(any_strided, mrlang_lines::AnyFalling<1>)
MRLANG_KINDS(any_strided, mrlang_lines::AnyRising<0>)
MRLANG_KINDS(any_strided, mrlang_lines::AnyRising<1>)
MRLANG_KINDS(any_round, mrlang_lines::AnyRoundBetween<0>)
MRLANG_KINDS(any_round, mrlang_lines::AnyRoundBetween<1>)
MRLANG_KINDS(any_round, mrlang_lines::AnyShear<0>)
MRLANG_KINDS(any_round, mrlang_lines::AnyShear<1>)
MRLANG_KINDS(any_row_round, mrlang_lines::AnyRowRound<mrlang_lines::Weighing>)
MRLANG_KINDS(any_row_round, mrlang_lines::AnyRowRound<mrlang_lines::Moving>)
MRLANG_KINDS(any_round, mrlang_lines::AnyShearOfRows<0>)
MRLANG_KINDS(any_round, mrlang_lines::AnyShearOfRows<1>)
MRLANG_KINDS(any_row_round, mrlang_lines::AnyShearOfRowsAlong)
MRLANG_KINDS(any_pair, mrlang_lines::AnyChanged<0>)
MRLANG_KINDS(any_pair, mrlang_lines::AnyChanged<1>)
MRLANG_KINDS(any_pair, mrlang_lines::AnyChanged<2>)
MRLANG_KINDS(any_pair, mrlang_lines::AnyGathered<0>)
MRLANG_KINDS(any_pair, mrlang_lines::AnyGathered<1>)
MRLANG_KINDS(any_pair, mrlang_lines::AnyGathered<2>)
MRLANG_KINDS(any_inner, mrlang_lines::Crossing)
MRLANG_KINDS(any_inner, mrlang_lines::Weighing)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<0>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<2>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<3>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<4>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<5>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<6>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<7>)
MRLANG_KINDS(any_mixed, mrlang_lines::Mixed<8>)
#ifdef MRLANG_PART
#if 0 == MRLANG_PART
MRLANG_ANY_PLANES(Light, extern) MRLANG_ANY_PLANES(Wide, extern)
#elif 1 == MRLANG_PART
MRLANG_ANY_PLANES(Light, )
#elif 2 == MRLANG_PART
MRLANG_ANY_PLANES(Wide, )
#endif
#endif
#if defined(MRLANG_LINES_CUBE) && defined(MRLANG_PART)
#if 0 == MRLANG_PART
MRLANG_ANY_SIDES(16, extern) MRLANG_ANY_SIDES(24, extern) MRLANG_ANY_SIDES(32, extern) MRLANG_ANY_TURN(8, extern) MRLANG_ANY_TURN(10, extern)
#elif 2 == MRLANG_PART
MRLANG_ANY_SIDES(16, ) MRLANG_ANY_SIDES(24, ) MRLANG_ANY_SIDES(32, )
#elif 3 == MRLANG_PART
MRLANG_ANY_TURN(8, ) MRLANG_ANY_TURN(10, )
#endif
#endif
#endif

/* parts: 4 */
#if MRLANG_FIRST

namespace mrlang_lines MRLANG_LOCAL {

#ifdef MRLANG_LINES_LIBRARY

/* y = x w h, or added to y, for n neighbours; `s` entries from a weight to the next.  y may be x. */
template <unsigned KIND, bool ADDS>
void times(const cplx* x, const char* w, size_t s, cplx* y, size_t n, float h)
{
	const auto loop = [&](auto at) {

		MRLANG_APART
		for (size_t i = 0; i < n; i++) {

			const cplx v = cscale(weighed(x[i], w, at(i), KIND), h);

			y[i] = ADDS ? cadd(y[i], v) : v;
		}
	};

	if (1 == s)
		loop([](size_t i) { return i; });
	else if (0 == s)
		loop([](size_t) { return (size_t)0; });
	else
		loop([s](size_t i) { return i * s; });
}

template <bool ADDS>
void times(const cplx* x, const char* w, size_t s, unsigned kind, cplx* y, size_t n, float h = 1.f)
{
	switch (kind) {
	case 0: times<0, ADDS>(x, w, s, y, n, h); return;
	case 1: times<1, ADDS>(x, w, s, y, n, h); return;
	case 2: times<2, ADDS>(x, w, s, y, n, h); return;
	case 3: times<3, ADDS>(x, w, s, y, n, h); return;
	case 4: times<4, ADDS>(x, w, s, y, n, h); return;
	case 5: times<5, ADDS>(x, w, s, y, n, h); return;
	case 6: times<6, ADDS>(x, w, s, y, n, h); return;
	case compose::SQUARES: times<compose::SQUARES, ADDS>(x, w, s, y, n, h); return;
	case compose::BF16_SQUARES: times<compose::BF16_SQUARES, ADDS>(x, w, s, y, n, h); return;
	default: times<7, ADDS>(x, w, s, y, n, h);
	}
}

/* y = x exp(-2 pi i f t) for n neighbours from a place on, or added to y.  Along the row t
 * goes on by equal steps, or f does up to where it begins below zero: what turns one value
 * turns the next by as much more, from numbers in double precision every so many. */
template <bool ADDS>
static void move(const Moving& m, unsigned a, unsigned b, unsigned c, const cplx* x, cplx* y, size_t n, float h)
{
	enum { W = 16 };

	const double k0 = (double)m.k0, k1 = (double)m.k1, k2 = (double)m.k2;
	const double line = k0 * ((0 == m.axis) ? 1. : (double)a) + k1 * ((1 == m.axis) ? 1. : (double)b);	/* but for the last axis */

	for (size_t begin = 0, end; begin < n; begin = end) {

		double at, by;

		end = n;

		if (2 == m.axis) {

			const size_t f = c + begin, half = (m.P + 1) / 2;

			if (f < half)
				end = std::min(n, half - c);

			by = line + k2;
			at = by * (double)m.frequency((unsigned)f);

		} else {

			const double f = (double)m.frequency((0 == m.axis) ? a : b);

			by = f * k2;
			at = f * line + by * (double)(c + begin);
		}

		at *= -2. * M_PI;
		by *= -2. * M_PI;

		double re = cos(at), im = sin(at);
		double cw = cos(by), sw = sin(by);	/* of 1, 2, 4 ... steps */
		double d_re[W] = { 1. }, d_im[W] = { 0. };
		alignas(64) float t_re[W], t_im[W];

		for (int have = 1; have < W; have *= 2) {

			for (int k = 0; k < have; k++) {

				d_re[have + k] = d_re[k] * cw - d_im[k] * sw;
				d_im[have + k] = d_re[k] * sw + d_im[k] * cw;
			}

			const double next = cw * cw - sw * sw;

			sw = 2. * cw * sw;
			cw = next;
		}

		for (int k = 0; k < W; k++) {

			t_re[k] = (float)d_re[k];
			t_im[k] = (float)d_im[k];
		}

		for (size_t k = begin; k < end; k += W) {

			const float u = h * (float)re, v = h * (float)im;
			const unsigned some = (unsigned)std::min(end - k, (size_t)W);
			const float* from = (const float*)(x + k);
			float* to = (float*)(y + k);
			const auto run = [&](unsigned many) __attribute__((always_inline)) {

				MRLANG_LANES
				for (unsigned w = 0; w < many; w++) {

					const float p = u * t_re[w] - v * t_im[w], q = u * t_im[w] + v * t_re[w];
					const float xr = from[2 * w], xi = from[2 * w + 1];

					to[2 * w] = (ADDS ? to[2 * w] : 0.f) + (xr * p - xi * q);
					to[2 * w + 1] = (ADDS ? to[2 * w + 1] : 0.f) + (xr * q + xi * p);
				}
			};

			if (W == some)
				run(W);
			else
				run(some);

			const double next = re * cw - im * sw;

			im = re * sw + im * cw;
			re = next;
		}
	}
}

/* `v` with the weights of image `image` from a place on, into `to`, or added to it. */
template <bool ADDS>
static void put_on(const Listed& f, unsigned image, unsigned a, unsigned b, unsigned c, const cplx* v, cplx* to, size_t n, float h = 1.f)
{
	if (compose::PHASES == f.kind)
		move<ADDS>(Moving(f), a, b, c, v, to, n, h);
	else
		times<ADDS>(v, f.w + (ptrdiff_t)image * f.step + (size_t)compose::bytes_of(f.kind) * f.at(a, b, c), f.s2, f.kind, to, n, h);
}

/* The weights of a list over a run of a row, on the way from `v` to `to`, which may be `v`. */
static void weigh(const List& l, unsigned image, unsigned a, unsigned b, unsigned c, const cplx* v, cplx* to, size_t n)
{
	const Listed* const all[] = { &l.f0, &l.f1, &l.f2, &l.f3 };

	for (unsigned k = 0; k < l.n; k++) {

		const Listed& f = *all[k];

		if (compose::AS_IT_IS == f.kind)
			continue;

		put_on<false>(f, image, a, b, c, v, to, n);
		v = to;
	}

	if (v != to)
		memcpy((void*)to, v, sizeof(cplx) * n);
}
static void weigh(const List& l, unsigned image, unsigned a, unsigned b, unsigned c, cplx* v, size_t n)
{
	weigh(l, image, a, b, c, v, v, n);
}

static void write(cplx* to, const cplx* v, cplx scale, bool adds, size_t n)
{
	const bool real = 0.f == scale.y;

	const auto loop = [&](auto made) {

		cplx* __restrict y = to;
		const cplx* __restrict x = v;

		MRLANG_APART
		for (size_t i = 0; i < n; i++)
			y[i] = made(y[i], x[i]);
	};

	if (adds && real)
		loop([=](cplx y, cplx x) { return cadd(y, cscale(x, scale.x)); });
	else if (adds)
		loop([=](cplx y, cplx x) { return cadd(y, cmul(x, scale)); });
	else if (real)
		loop([=](cplx, cplx x) { return cscale(x, scale.x); });
	else
		loop([=](cplx, cplx x) { return cmul(x, scale); });
}

/* The part of a run that is kept, along the row or of the whole run. */
struct Kept {

	unsigned a, b, c;
	size_t before, n;	/* values of the run that are not, then those that are */
};

template <int AX>
static Kept kept(const Side& s, unsigned d1, unsigned d2, size_t g, size_t n)
{
	Kept k = { (unsigned)(g / d2 / d1), (unsigned)(g / d2 % d1), (unsigned)(g % d2), 0, n };

	if (2 != AX) {

		unsigned& line = (0 == AX) ? k.a : k.b;

		line -= s.from;

		if (line >= s.n)
			k.n = 0;

		return k;
	}

	const size_t lo = std::max((size_t)k.c, (size_t)s.from), hi = std::min(k.c + n, (size_t)s.from + s.n);

	k.before = std::min(lo - k.c, n);
	k.n = (hi > lo) ? hi - lo : 0;
	k.c = (unsigned)(lo - s.from);
	return k;
}

static void rowed_sum(const Rowed& row, const cplx* from, cplx* to, size_t n);

template <int AX>
void AnyLine<AX>::load_many(size_t g, size_t n, cplx* v) const
{
	const Kept k = kept<AX>(in, d1, d2, g, n);

	if (k.n != n)
		memset((void*)v, 0, sizeof(cplx) * n);

	if (0 == k.n)
		return;

	const cplx* from = in.p + in.at(k.a, k.b, k.c);

	if (0 != in.row.many) {

		rowed_sum(in.row, from, v + k.before, k.n);
		from = v + k.before;
	}

	weigh(in.w, 0, k.a, k.b, k.c, from, v + k.before, k.n);
}

template <int AX>
void AnyLine<AX>::store_many(size_t g, size_t n, const cplx* v) const
{
	const Kept k = kept<AX>(out, d1, d2, g, n);
	cplx t[MRLANG_LINES_RUN];

	if (0 != out.row.many) {

		for (size_t at = 0; at < k.n; at += MRLANG_LINES_RUN) {

			const size_t some = std::min(k.n - at, (size_t)MRLANG_LINES_RUN);

			write(t, v + k.before + at, scale, false, some);
			weigh(out.w, 0, k.a, k.b, (unsigned)(k.c + at), t, some);

			for (unsigned j = 0; j < out.row.many; j++)
				(0 != out.adds ? times<true> : times<false>)(t, out.row.w + (ptrdiff_t)j * out.row.next, 0, out.row.kind,
						out.p + out.at(k.a, k.b, (unsigned)(k.c + at)) + (ptrdiff_t)j * out.row.each, some, 1.f);
		}

		return;
	}

	/* One weight, the scale and what is there in one trip. */
	if ((1 == out.w.n) && (compose::AS_IT_IS != out.w.f0.kind) && (0.f == scale.y) && (k.n > 0)) {

		const Listed& f = out.w.f0;
		const auto put = (0 != out.adds) ? put_on<true> : put_on<false>;

		put(f, 0, k.a, k.b, k.c, v + k.before, out.p + out.at(k.a, k.b, k.c), k.n, scale.x);
		return;
	}

	for (size_t at = 0; at < k.n; at += MRLANG_LINES_RUN) {

		const size_t some = std::min(k.n - at, (size_t)MRLANG_LINES_RUN);
		const cplx* from = v + k.before + at;

		if (0 != out.w.n) {

			memcpy(t, from, sizeof(cplx) * some);
			weigh(out.w, 0, k.a, k.b, (unsigned)(k.c + at), t, some);
			from = t;
		}

		write(out.p + out.at(k.a, k.b, (unsigned)(k.c + at)), from, scale, 0 != out.adds, some);
	}
}

/* Up to four entries of a row of a matrix times as many images, `S` apart: the sum of a place is
 * made in registers.  `turn` -1: the conjugate of an entry; `s` entries to those of the next
 * place, which are STEP below 2. */
template <unsigned KIND, bool ADDS, unsigned C, unsigned STEP>
void sum_of(const char* const* m, const float* turn, size_t s, const cplx* v, size_t S, cplx* to, size_t n)
{
	const char *const m0 = m[0], *const m1 = m[1], *const m2 = m[2], *const m3 = m[3];
	const float t0 = turn[0], t1 = turn[1], t2 = turn[2], t3 = turn[3];
	const cplx *const v0 = v, *const v1 = v + S, *const v2 = v + 2 * S, *const v3 = v + 3 * S;
	const cplx one = { 1.f, 0.f };
	const auto term = [one, s](const cplx* x, const char* w, float t, size_t i) {

		cplx e = weighed(one, w, (1 == STEP) ? i : (0 == STEP) ? 0 : i * s, KIND);

		if constexpr (compose::COMPLEX == KIND / 2 * 2)
			e.y *= t;
		else if constexpr (compose::PAIRS == KIND / 2 * 2)
			e.y *= t;
		else
			return cscale(x[i], e.x);

		return cmul(x[i], e);
	};

	MRLANG_APART
	for (size_t i = 0; i < n; i++) {

		cplx sum = term(v0, m0, t0, i);

		if constexpr (C > 1)
			sum = cadd(sum, term(v1, m1, t1, i));
		if constexpr (C > 2)
			sum = cadd(sum, term(v2, m2, t2, i));
		if constexpr (C > 3)
			sum = cadd(sum, term(v3, m3, t3, i));

		to[i] = ADDS ? cadd(to[i], sum) : sum;
	}
}

/* A row of a matrix times a run of the images, `S` apart, into `to`. */
static void row_times(const Table& m, unsigned i, unsigned count, size_t k, const cplx* v, size_t S, cplx* to, size_t n)
{
	if ((Table::NOWHERE == k) || (0 == count)) {

		memset((void*)to, 0, sizeof(cplx) * n);
		return;
	}

	const char* const from = m.p + (ptrdiff_t)k * (ptrdiff_t)compose::bytes_of(m.kind);
	const size_t s = m.along();

	for (unsigned j = 0; j < count; j += 4) {

		const unsigned C = std::min(count - j, 4u);
		const char* at[4] = {};
		float turn[4] = { 1.f, 1.f, 1.f, 1.f };

		for (unsigned c = 0; c < C; c++) {

			const unsigned lo = std::min(i, j + c), hi = std::max(i, j + c);

			at[c] = from + ((0 != m.packed) ? (ptrdiff_t)(lo + hi * (hi + 1) / 2) * m.row : (ptrdiff_t)i * m.row + (ptrdiff_t)(j + c) * m.column);
			turn[c] = ((0 != m.packed) && (i > j + c)) ? -1.f : 1.f;
		}

		of_kind(m.kind, [&](auto K) {

			constexpr unsigned KIND = decltype(K)::value;
			const auto all = [&](auto adds, auto along) {

				constexpr bool ADDS = decltype(adds)::value;
				constexpr unsigned STEP = decltype(along)::value;
				const auto sum = (4 == C) ? sum_of<KIND, ADDS, 4, STEP> : (3 == C) ? sum_of<KIND, ADDS, 3, STEP> : (2 == C) ? sum_of<KIND, ADDS, 2, STEP> : sum_of<KIND, ADDS, 1, STEP>;

				sum(at, turn, s, v + j * S, S, to, n);
			};
			const auto adding = [&](auto along) {

				if (0 == j)
					all(std::false_type{}, along);
				else
					all(std::true_type{}, along);
			};

			if (1 == s)
				adding(std::integral_constant<unsigned, 1>{});
			else if (0 == s)
				adding(std::integral_constant<unsigned, 0>{});
			else
				adding(std::integral_constant<unsigned, 2>{});
		});
	}
}

/* The images of a row, that times each, as one. */
static void rowed_sum(const Rowed& row, const cplx* from, cplx* to, size_t n)
{
	Table m = {};

	m.p = row.w;
	m.column = row.next;
	m.kind = row.kind;
	row_times(m, 0, row.many, 0, from, (size_t)row.each, to, n);
}

/* How many of `n` neighbours, whose first has the matrix `k`, have theirs one after the other,
 * or none. */
static size_t together(const Table& m, size_t k, unsigned a, unsigned b, unsigned c, size_t n)
{
	size_t some = (nullptr == m.kept) ? n : 1;

	while ((some < n) && (m.at(a, b, (unsigned)(c + some)) == ((Table::NOWHERE == k) ? k : k + some)))
		some++;

	return some;
}

/* Up to MRLANG_LINES_RUN neighbours: the images `S` apart in `v`, which is written over, and
 * `D` apart in `to`. */
template <>
void AcrossOf<Table>::run(cplx* v, size_t S, cplx* to, size_t D, unsigned a, unsigned b, unsigned c, size_t n) const
{
	for (unsigned j = 0; j < count; j++)
		weigh(before, j, a, b, c, v + j * S, n);

	if (0 == matrices) {

		for (unsigned j = 0; j < count; j++) {

			weigh(middle, j, a, b, c, v + j * S, n);
			weigh(behind, j, a, b, c, v + j * S, n);

			if (to + j * D != v + j * S)
				memmove((void*)(to + j * D), v + j * S, sizeof(cplx) * n);
		}

		return;
	}

	const unsigned many = (1 == matrices) ? rows : count;
	cplx some[MRLANG_ANY_MOST * MRLANG_LINES_RUN];
	std::vector<cplx> more((many > MRLANG_ANY_MOST) ? (size_t)many * MRLANG_LINES_RUN : 0);
	cplx* const made = more.empty() ? some : more.data();
	cplx s[MRLANG_LINES_RUN];

	if (1 == matrices) {

		for (size_t from = 0, some; from < n; from += some) {

			const size_t k = there.at(a, b, (unsigned)(c + from));

			some = together(there, k, a, b, (unsigned)(c + from), n - from);

			for (unsigned i = 0; i < rows; i++)
				row_times(there, i, count, k, v + from, S, made + i * MRLANG_LINES_RUN + from, some);
		}

	} else {

		const size_t k = there.at(a, b, c);
		const size_t l = back.at(a, b, c);
		const size_t size = (size_t)compose::bytes_of(back.kind);

		memset((void*)made, 0, sizeof(cplx) * count * MRLANG_LINES_RUN);

		for (unsigned i = 0; i < rows; i++) {

			row_times(there, i, count, k, v, S, s, n);
			weigh(middle, i, a, b, c, s, n);

			for (unsigned j = 0; j < count; j++)
				times<true>(s, back.p + (ptrdiff_t)j * back.row + (ptrdiff_t)i * back.column + l * size, back.s2, back.kind, made + j * MRLANG_LINES_RUN, n);
		}
	}

	for (unsigned j = 0; j < many; j++) {

		weigh(behind, j, a, b, c, made + j * MRLANG_LINES_RUN, n);
		memcpy((void*)(to + j * D), made + j * MRLANG_LINES_RUN, sizeof(cplx) * n);
	}
}

/* The matrix of place `k` as a sum of some, each times a number, given to `use`: that of a
 * field is made, in `room`, and those with weights go one after the other as they are.
 * `size`: entries that lie one after the other. */
template <class Use>
static void parts_of(const Blended& m, size_t k, size_t size, float* room, Use use)
{
	const compose::Blend& b = m.from;
	const Blended::Weights w = m.weights(k);
	const char* const from = m.p + (ptrdiff_t)w.first * b.matrix;
	const auto given = [&](size_t i) { return reinterpret_cast<const float*>(from + (ptrdiff_t)i * b.matrix); };
	const cplx one = { 1.f, 0.f };

	if (0 != b.next) {

		for (unsigned l = 0; l < w.n; l++)
			use(given(l), weighed(one, b.data + (ptrdiff_t)l * b.next, k, b.number));

		return;
	}

	const float *const a0 = given(0), *const a1 = given(1), *const a2 = given(2), *const a3 = given(3);
	const float h0 = w.h[0], h1 = w.h[1], h2 = w.h[2], h3 = w.h[3];

#pragma omp simd
	for (size_t i = 0; i < 2 * size; i++)
		room[i] = h0 * a0[i] + h1 * a1[i] + h2 * a2[i] + h3 * a3[i];

	use(room, one);
}

/* `n` neighbours of `in` images, `S` apart, times their matrices: `out` images, `T` apart.
 * The entries of a column of what is given lie side by side (_composed.py), those of a
 * row of its adjoint so too.  Sums of products of real numbers: none changes places with its
 * neighbour before the end. */
static void blended_times(const Blended& m, unsigned out, unsigned in, size_t k, const cplx* v, size_t S, cplx* to, size_t T, size_t n)
{
	const size_t row = (size_t)m.row / sizeof(cplx), column = (size_t)m.column / sizeof(cplx);
	const size_t size = (out - 1) * row + (in - 1) * column + 1;
	const float turn = (0 != (m.kind & 1u)) ? -1.f : 1.f;	/* the conjugate */
	std::vector<float> room(2 * size), sums(4 * (size_t)std::max(in, out));
	std::vector<cplx> made(out);

	for (size_t c = 0; c < n; c++, k += m.s2) {

		float *const p = sums.data(), *const q = p + 2 * (size_t)std::max(in, out);

		if (1 == row) {	/* a column after the other, times both parts of its value */

			memset(p, 0, sums.size() * sizeof(float));

			parts_of(m, k, size, room.data(), [&](const float* D, cplx h) {

				h.y *= turn;

				for (unsigned j = 0; j < in; j++) {

					const float* const d = D + 2 * j * column;
					const cplx x = cmul(v[j * S + c], h);

#pragma omp simd
					for (unsigned i = 0; i < 2 * out; i++) {

						p[i] += d[i] * x.x;
						q[i] += d[i] * x.y;
					}
				}
			});

			for (unsigned i = 0; i < out; i++)
				to[i * T + c] = cplx{ p[2 * i] - turn * q[2 * i + 1], turn * p[2 * i + 1] + q[2 * i] };

			continue;
		}

		for (unsigned j = 0; j < in; j++) {

			const cplx x = v[j * S + c];

			p[2 * j] = x.x;
			p[2 * j + 1] = -turn * x.y;
			q[2 * j] = x.y;
			q[2 * j + 1] = turn * x.x;
		}

		std::fill(made.begin(), made.end(), czero());

		parts_of(m, k, size, room.data(), [&](const float* D, cplx h) {

			h.y *= turn;

			for (unsigned i = 0; i < out; i++) {

				const float* const d = D + 2 * i * row;
				float re = 0.f, im = 0.f;

#pragma omp simd reduction(+ : re, im)
				for (unsigned j = 0; j < 2 * in; j++) {

					re += d[j] * p[j];
					im += d[j] * q[j];
				}

				made[i] = cadd(made[i], cmul(cplx{ re, im }, h));
			}
		});

		for (unsigned i = 0; i < out; i++)
			to[i * T + c] = made[i];
	}
}

template <>
void AcrossOf<Blended>::run(cplx* v, size_t S, cplx* to, size_t D, unsigned a, unsigned b, unsigned c, size_t n) const
{
	const size_t R = MRLANG_LINES_RUN;
	const bool pair = 2 == matrices;
	const unsigned many = pair ? count : rows;
	std::vector<cplx> some(pair ? rows * R : 0);

	for (unsigned j = 0; j < count; j++)
		weigh(before, j, a, b, c, v + j * S, n);

	blended_times(there, rows, count, there.at(a, b, c), v, S, pair ? some.data() : to, pair ? R : D, n);

	if (pair) {

		for (unsigned i = 0; i < rows; i++)
			weigh(middle, i, a, b, c, some.data() + i * R, n);

		blended_times(back, count, rows, back.at(a, b, c), some.data(), R, to, D, n);
	}

	for (unsigned j = 0; j < many; j++)
		weigh(behind, j, a, b, c, to + j * D, n);
}

template <class M>
void AcrossOf<M>::mix_run(size_t g, cplx* row, size_t S, size_t n) const
{
	unsigned b, c;
	const unsigned a = place(g, b, c);

	run(row, S, row, S, a, b, c, n);

	if ((1.f == scale.x) && (0.f == scale.y))
		return;

	for (unsigned j = 0; j < count; j++)
		for (size_t i = 0; i < n; i++)
			row[j * S + i] = cmul(row[j * S + i], scale);
}

template <class M>
void AcrossOf<M>::mix(size_t g, cplx* v) const { mix_run(g, v, 1, 1); }

template <class M>
static bool each(const AnyEachOf<M>& op, const size_t* n)
{
	over_threads(n[0] * n[1], [&](size_t begin, size_t end) {

		const unsigned made = (1 == op.op.matrices) ? op.op.rows : op.op.count;
		const size_t R = MRLANG_LINES_RUN;
		std::vector<cplx> v(R * op.op.count), w(R * made);

		for (size_t r = begin; r < end; r++)
			for (size_t c = 0; c < n[2]; c += R) {

				const unsigned a = (unsigned)(r / n[1]), b = (unsigned)(r % n[1]);
				const size_t some = std::min(R, n[2] - c);
				const cplx* const from = op.in.p + op.in.at(a, b, (unsigned)c);
				cplx* const to = op.out.p + op.out.at(a, b, (unsigned)c);

				for (unsigned j = 0; j < op.op.count; j++)
					memcpy(v.data() + j * R, from + j * op.in.image, sizeof(cplx) * some);

				op.op.run(v.data(), R, w.data(), R, a, b, (unsigned)c, some);

				for (unsigned j = 0; j < made; j++)
					write(to + j * op.out.image, w.data() + j * R, op.op.scale, (0 != op.out.adds) || ((0 == op.out.image) && (j > 0)), some);
			}
	});

	return true;
}

static void zero(const AnyZero& op, const size_t* n)
{
	over_threads(n[0] * n[1], [&](size_t begin, size_t end) {

		for (size_t r = begin; r < end; r++)
			memset((void*)(op.out.p + op.out.at((unsigned)(r / n[1]), (unsigned)(r % n[1]), 0)), 0, sizeof(cplx) * n[2]);
	});
}

/* Neighbours that a thread folds together: short enough for the samples of a place to stay in
 * the first cache, and long rows are read ahead better than pieces of 64 of them. */
#define MRLANG_FOLD_RUN 256

/* The rows that fall on each other lie pages apart, where a processor does not read ahead by
 * itself: those of so many samples on are asked for in time (measured in fold.cuh).  Written
 * into its caller: GCC drops the call of a function that only asks. */
#define MRLANG_FOLD_AHEAD 8

__attribute__((always_inline)) inline void ask(const void* from, size_t bytes)
{
	const uintptr_t end = (uintptr_t)from + bytes;

	for (uintptr_t at = (uintptr_t)from / 64 * 64; at < end; at += 64)
		__builtin_prefetch((const void*)at, 0, 3);
}

__attribute__((always_inline)) inline void ask(const List& l, unsigned item, unsigned a, unsigned b, unsigned c, size_t n)
{
	const Listed* const all[] = { &l.f0, &l.f1, &l.f2, &l.f3 };

	for (unsigned k = 0; k < l.n; k++) {

		const Listed& f = *all[k];
		const size_t size = (size_t)compose::bytes_of(f.kind);

		if ((1 == f.s2) && (compose::PHASES != f.kind))
			ask(f.w + (ptrdiff_t)item * f.step + size * f.at(a, b, c), n * size);
	}
}

/* `x` with the weights of a list, added to `y`: one weight goes with the sum. */
static void add_weighed(const List& l, unsigned item, unsigned a, unsigned b, unsigned c, const cplx* x, cplx* y, size_t n)
{
	if (1 == l.n) {

		put_on<true>(l.f0, item, a, b, c, x, y, n);
		return;
	}

	cplx t[MRLANG_FOLD_RUN];

	memcpy(t, x, sizeof(cplx) * n);
	weigh(l, item, a, b, c, t, n);

	for (size_t i = 0; i < n; i++)
		y[i] = cadd(y[i], t[i]);
}

/* `count` places of the short grid, what lies behind the table's axes in runs; none has
 * more than `most` samples. */
static bool fold(const AnyFold& f, size_t count, size_t most)
{
	const size_t R = MRLANG_FOLD_RUN;
	const size_t row = f.rest.n2.n, rows = f.each.n / row;
	const bool falls = RISE != f.way, rises = FALL != f.way;

	/* Rows in front of the table's axes go one after the other, as they lie. */
	const bool front = rows > f.rest.n1.n;
	const size_t outer = front ? rows : 1, inner = front ? 1 : rows;

	over_threads(outer * count, [&](size_t begin, size_t end) {

		if (row < 8) {

			for (size_t k = begin; k < end; k++)
				for (size_t at = 0; at < inner * row; at++) {

					const size_t g = front ? k % count * f.each.n + k / count * row + at : k * f.each.n + at;

					switch (f.way) {
					case FALL: fold_at<0, FALL>(f, Fallen(f, g)); break;
					case RISE: fold_at<0, RISE>(f, Fallen(f, g)); break;
					default: fold_at<0, FALL_AND_RISE>(f, Fallen(f, g));
					}
				}

			return;
		}

		std::vector<cplx> in(falls ? most * R : 0), out(rises ? most * R : 0);
		std::vector<std::array<unsigned, 3>> at(most);
		cplx v[MRLANG_FOLD_RUN];

		for (size_t k = begin; k < end; k++)
			for (size_t l = 0; l < inner; l++)
				for (size_t from = 0; from < row; from += R) {

					const size_t some = std::min(R, row - from);
					const Fallen p(f, (front ? k % count : k) * f.each.n + (front ? k / count : l) * row + from);
					const size_t place = (FALL == f.way) ? f.out.at(p.i, p.j, p.k) : f.in.at(p.i, p.j, p.k);

					for (int m = 0; m < p.n; m++)
						p.sample(f, m, at[m][0], at[m][1], at[m][2]);

					const auto ahead = [&](const List& l, unsigned item, int m) __attribute__((always_inline)) {

						const int next = m + MRLANG_FOLD_AHEAD, then = next % p.n;

						item += (unsigned)(next / p.n);

						if (item < f.items)
							ask(l, item, at[then][0], at[then][1], at[then][2], some);
					};

					for (unsigned item = 0; item < f.items; item++) {

						if (falls) {

							for (int m = 0; ((0 == item) || (0 != f.in.image)) && (m < p.n); m++) {

								const auto [a, b, c] = at[m];

								memcpy((void*)(in.data() + m * R), f.in.p + f.in.at(a, b, c) + item * f.in.image, sizeof(cplx) * some);
								weigh(f.in.w, 0, a, b, c, in.data() + m * R, some);
							}

							memset((void*)v, 0, sizeof(cplx) * some);

							for (int m = 0; m < p.n; m++) {

								ahead(f.there, item, m);
								add_weighed(f.there, item, at[m][0], at[m][1], at[m][2], in.data() + m * R, v, some);
							}

						} else {

							memcpy(v, f.in.p + place + item * f.in.image, sizeof(cplx) * some);
						}

						weigh(f.middle, item, p.i, p.j, p.k, v, some);

						if (!rises) {

							write(f.out.p + place + item * f.out.image, v, f.scale, f.summed(item), some);
							continue;
						}

						if ((0 == item) || (0 != f.out.image))
							memset((void*)out.data(), 0, sizeof(cplx) * p.n * R);

						for (int m = 0; m < p.n; m++) {

							if (!falls)
								ahead(f.back, item, m);

							add_weighed(f.back, item, at[m][0], at[m][1], at[m][2], v, out.data() + m * R, some);
						}

						if ((0 == f.out.image) && (item + 1 < f.items))
							continue;

						const bool adds = f.summed((0 == f.out.image) ? 0 : item);

						for (int m = 0; m < p.n; m++) {

							const auto [a, b, c] = at[m];

							weigh(f.out.w, 0, a, b, c, out.data() + m * R, some);
							write(f.out.p + f.out.at(a, b, c) + item * f.out.image, out.data() + m * R, f.scale, adds, some);
						}
					}
				}
	});

	return true;
}

#else

static void zero(const AnyZero& op, const size_t* n) { pass_each(n[0] * n[1] * n[2], op, stream()); }
static bool fold(const AnyFold& f, size_t count, size_t most)
{
	if (MIXED == f.kind)
		return (0 == most) || pass_fold<0>(f, count, stream());

	switch (most) {
	case 0: return true;
	case 1: return pass_fold<1>(f, count, stream());
	case 2: return pass_fold<2>(f, count, stream());
	case 3: return pass_fold<3>(f, count, stream());
	case 4: return pass_fold<4>(f, count, stream());
	case 5: case 6: return pass_fold<6>(f, count, stream());
	case 7: case 8: return pass_fold<8>(f, count, stream());
	default: return pass_fold<0>(f, count, stream());
	}
}
static bool is_wide(size_t count, size_t matrices, size_t rows)
{
	return (count > MRLANG_LINES_MOST) || ((1 == matrices) && (rows > MRLANG_LINES_MOST));
}

/* The transform's own fields of a pass, with or without tables at its ends. */
template <int AX>
static AnyLine<AX>& line_of(AnyLine<AX>& f) { return f; }
template <int AX, bool FALLS, bool RISES>
static AnyLine<AX>& line_of(AnyGathering<AX, FALLS, RISES>& f) { return f.line; }

/* Of two weights at a table, a complex number is the second (`Gathers`). */
static void in_order(List& w)
{
	if ((2 == w.n) && (compose::COMPLEX == (w.f0.kind & ~1u)) && (compose::PAIRS == (w.f1.kind & ~1u)))
		std::swap(w.f0, w.f1);
}

/* Items as `Many` has them. */
struct Beside {

	unsigned items, coils;
	bool one = false;	/* image that all items load */
};

template <class Op>
static Many<Op> many(const Op& a, const Op& b, Beside n)
{
	Many<Op> all(a, b, n.items, n.coils);

	all.one = n.one;
	return all;
}

static bool each(const AnyEach& op, const AnyEach& next, Beside beside, const size_t* n)
{
	const size_t places = n[0] * n[1] * n[2];

	if (is_wide(op.op.count, op.op.matrices, op.op.rows))
		return pass_wide(op, places, stream());

	switch (op.op.count) {
	case 1: return pass_any_each(places, many(EachOf<1>{ op }, EachOf<1>{ next }, beside), stream());
	case 2: return pass_any_each(places, many(EachOf<2>{ op }, EachOf<2>{ next }, beside), stream());
	case 3: return pass_any_each(places, many(EachOf<3>{ op }, EachOf<3>{ next }, beside), stream());
	case 4: return pass_any_each(places, many(EachOf<4>{ op }, EachOf<4>{ next }, beside), stream());
	case 5: return pass_any_each(places, many(EachOf<5>{ op }, EachOf<5>{ next }, beside), stream());
	case 6: return pass_any_each(places, many(EachOf<6>{ op }, EachOf<6>{ next }, beside), stream());
	case 8: return pass_any_each(places, many(EachOf<8>{ op }, EachOf<8>{ next }, beside), stream());
	default: return pass_any_each(places, many(op, next, beside), stream());
	}
}

#endif

/* Weights that are told with every run: their number, from 1 on, in these bits of the address,
 * where no array lies. */
#define MRLANG_ANY_GIVEN 58

static bool told(const std::vector<const char*>& given, const char** data)
{
	const uint64_t at = (uint64_t)*data, which = at >> MRLANG_ANY_GIVEN;

	if (which > given.size())
		return false;

	if (which > 0)
		*data = given[which - 1] + (at & (((uint64_t)1 << MRLANG_ANY_GIVEN) - 1));

	return true;
}

/* `numbers`: three for each row of what `compose::Phase` names; `box`: the places and the images of
 * a group that weights are asked for. */
static bool listed(const std::vector<compose::Weight>& w, const compose::Triple& box, int64_t images, const std::vector<double>& numbers, const std::vector<const char*>& given, List* l)
{
	*l = List{};

	if (w.size() > MRLANG_LISTED)
		return false;

	Listed* const all[] = { &l->f0, &l->f1, &l->f2, &l->f3 };

	for (const compose::Weight& one : w) {

		if (one.made()) {
#ifdef MRLANG_LINES_LIBRARY
			*all[l->n++] = expanded(one, box, (size_t)images);
			continue;
#else
			return false;
#endif
		}

		if (compose::PHASES != one.number) {

			const char* data = one.data;

			if (!told(given, &data))
				return false;

			*all[l->n++] = Listed{ data, (ptrdiff_t)one.step, (unsigned)one.s[0], (unsigned)one.s[1], (unsigned)one.s[2], one.number };
			continue;
		}

		const size_t row = 3 * (size_t)one.phase.row;

		if (row + 3 > numbers.size())
			return false;

		const Moving m(one.phase, numbers.data() + row);
		Listed* const before = (l->n > 0) ? all[l->n - 1] : nullptr;

		if ((nullptr != before) && (compose::PHASES == before->kind) && (m.axis == Moving(*before).axis))
			*before = Moving(*before) + m;
		else
			*all[l->n++] = m;
	}

	return true;
}

/* The weights that all items share go to the image they read or write, as long as each is put on
 * after the ones that stay with an item and may as well be before: the real part of a product is
 * not the product of a real part.  `loads`: the image is before them, else behind.  Where items
 * have images of their own, not `one`, the weight next to the image stays. */
static void shared(const List& all, bool one, bool loads, List* image, List* own)
{
	const Listed* const from[] = { &all.f0, &all.f1, &all.f2, &all.f3 };
	std::vector<Listed> goes, stays;
	bool real = false;

	for (unsigned k = 0; k < all.n; k++) {

		const Listed& w = *from[loads ? k : all.n - 1 - k];

		if (compose::AS_IT_IS == w.kind)
			continue;

		const bool part = compose::REAL_PART == w.kind;

		if ((one || !stays.empty()) && (0 == w.step) && !real && (!part || stays.empty())) {

			goes.push_back(w);
			continue;
		}

		stays.push_back(w);
		real = real || part;
	}

	const std::pair<std::vector<Listed>*, List*> both[] = { { &goes, image }, { &stays, own } };

	for (const auto& [list, to] : both) {

		if (!loads)
			std::reverse(list->begin(), list->end());

		*to = List{};
		to->n = (unsigned)list->size();

		Listed* const places[] = { &to->f0, &to->f1, &to->f2, &to->f3 };

		for (size_t k = 0; k < list->size(); k++)
			*places[k] = (*list)[k];
	}
}

/* Whether a list of one weight at most has the conjugate of the other's. */
static bool conjugates(const List& a, const List& b)
{
	const Listed &u = a.f0, &v = b.f0;

	if ((a.n != b.n) || (a.n > 1))
		return false;

	return (0 == a.n) || ((u.w == v.w) && (u.step == v.step) && (u.s0 == v.s0) && (u.s1 == v.s1) && (u.s2 == v.s2)
				&& (compose::conjugate(u.kind) == v.kind));
}

/* How `own`, one weight at most, is stored, where that and what the items share is as
 * `ByKind` has it. */
static unsigned known_kind(const List& own, const List& in, const List& out)
{
	const auto plain = [](const List& l) { return (0 == l.n) || ((1 == l.n) && (compose::COMPLEX == (l.f0.kind & ~1u))); };

	if ((own.n > 1) || !plain(in) || !plain(out))
		return MIXED;

	if (0 == own.n)
		return compose::AS_IT_IS;

	const unsigned kind = own.f0.kind & ~1u;

	return ((compose::COMPLEX == kind) || (compose::PAIRS == kind)) ? kind : (unsigned)MIXED;
}

#ifndef MRLANG_LINES_LIBRARY
/* All weights of a pass without a matrix.  False where there are more than fit, which `limits` in
 * compose.h leaves to a pass of their own. */
static bool weighing(const Across& op, Weighing* to)
{
	*to = Weighing{ {}, op.d1, op.scale, 0 };
	Listed* const places[] = { &to->w.f0, &to->w.f1, &to->w.f2, &to->w.f3 };

	for (const List* from : { &op.before, &op.middle, &op.behind }) {

		const Listed* const all[] = { &from->f0, &from->f1, &from->f2, &from->f3 };

		for (unsigned k = 0; k < from->n; k++) {

			if (compose::AS_IT_IS == all[k]->kind)
				continue;

			if (MRLANG_LISTED == to->w.n)
				return false;

			*places[to->w.n++] = *all[k];
		}
	}

	return true;
}
#endif

static void table(const compose::Matrix& m, Table* t)
{
	*t = Table{ m.data, (ptrdiff_t)m.row, (ptrdiff_t)m.column, (unsigned)m.s[0], (unsigned)m.s[1], (unsigned)m.s[2], m.number, m.packed ? 1u : 0u,
		m.kept, (unsigned)m.line, (unsigned)m.begin };
}
static void table(const compose::Matrix& m, Blended* t)
{
	table(m, static_cast<Table*>(t));
	t->from = m.blend;
}

#ifdef MRLANG_LINES_LIBRARY
/* What a thread holds of a strip, in bytes: a part of the cache that is a core's own. */
#define MRLANG_STRIP (1 << 20)

/* Of a plane, which the library reads more often than a strip is read. */
#define MRLANG_FLAT (4 << 20)

static int64_t threads_of(void) { return mrlang_max_threads(); }
#else
static int64_t threads_of(void) { return 1; }
#endif

#ifdef MRLANG_LINES_LIBRARY
/* A transform along an axis of an array that a cache holds, where the values lie: no line is
 * gathered, and all of them are one call.  `rows` times P rows. */
template <int AX>
static bool where_it_lies(const AnyLine<AX>& op, const Geom& m, unsigned P, size_t rows, bool forward)
{
	const Side &in = op.in, &out = op.out;
	const unsigned na = (0 == AX) ? P : (unsigned)rows, nb = (0 == AX) ? (unsigned)rows : P;
	const int64_t shape[3] = { (int64_t)na, (int64_t)nb, (int64_t)m.nx }, strides[3] = { (int64_t)((size_t)out.e1 * out.e2), (int64_t)out.e2, 1 };
	const auto sign = [&](cplx* row, unsigned j, float by) {

		by = (m.centred && (0 != (j & 1))) ? -by : by;

		if (1.f != by)
			for (size_t c = 0; c < m.nx; c++)
				row[c] = cscale(row[c], by);
	};

	for (unsigned a = 0; a < na; a++)
		for (unsigned b = 0; b < nb; b++) {

			cplx* const row = out.p + out.at(a, b, 0);

			weigh(in.w, 0, a, b, 0, in.p + in.at(a, b, 0), row, m.nx);
			sign(row, (0 == AX) ? a : b, 1.f);
		}

	mrlang_cpu_fft_strided_f32(out.p, 3, shape, strides, (0 == AX) ? 1 : 2, forward ? 1 : 0, 1., 1);

	for (unsigned a = 0; a < na; a++)
		for (unsigned b = 0; b < nb; b++) {

			cplx* const row = out.p + out.at(a, b, 0);

			weigh(out.w, 0, a, b, 0, row, m.nx);
			sign(row, (0 == AX) ? a : b, op.scale.x);
		}

	return true;
}

/* The same where the values lie before, and what is left of them there is of no use, onto what
 * others add to as well. */
template <int AX>
static bool from_where_it_lies(const AnyLine<AX>& op, const Geom& m, unsigned P, size_t rows, bool forward)
{
	const Side& out = op.out;
	AnyLine<AX> here = op;

	here.out = op.in;
	here.out.w = List{};

	if (!where_it_lies(here, m, P, rows, forward))
		return false;

	const unsigned na = (0 == AX) ? P : (unsigned)rows, nb = (0 == AX) ? (unsigned)rows : P;

	for (unsigned a = 0; a < na; a++)
		for (unsigned b = 0; b < nb; b++) {

			cplx* const row = here.out.p + here.out.at(a, b, 0);

			weigh(out.w, 0, a, b, 0, row, m.nx);
			write(out.p + out.at(a, b, 0), row, { 1.f, 0.f }, out.adds, m.nx);
		}

	return true;
}
#endif

#ifdef MRLANG_LINES_LIBRARY
/* Entries of the rows that go together. */
#define MRLANG_ANY_ROWS 8192

/* Lines along an outer axis, some columns of a row at a time, as they lie, in a thread's cache:
 * loaded, `between` with the tile and its place, stored.  A panel of lines one behind the other
 * (`pass`) is turned over twice for that. */
template <int AX, class Between>
static bool by_tiles(const AnyLine<AX>& op, const Geom& m, unsigned P, size_t rows, const Between& between)
{
	const size_t T = std::min(m.nx, std::max((size_t)16, (size_t)65536 / P / 8 * 8)), across = (m.nx + T - 1) / T;
	const size_t in = std::min(m.n_in, (decltype(m.n_in))P), out = std::min(m.n_out, (decltype(m.n_out))P);

	over_threads(rows * across, [&](size_t begin, size_t end) {

		const Lent tile(T * P);

		for (size_t u = begin; u < end; u++) {

			const size_t by = u / across, x0 = (u % across) * T, wide = std::min(m.nx - x0, T);
			const auto sign = [&](cplx* row, size_t j) {

				if (m.centred && (0 != (j & 1)))
					for (size_t c = 0; c < wide; c++)
						row[c] = cscale(row[c], -1.f);
			};

			for (size_t j = 0; j < in; j++) {

				op.load_many(x0 + by * m.O_in + j * m.S_in, wide, tile.p + j * T);
				sign(tile.p + j * T, j);
			}

			memset((void*)(tile.p + in * T), 0, sizeof(cplx) * (P - in) * T);

			between(tile.p, T, wide, by, x0);

			for (size_t j = 0; j < out; j++) {

				sign(tile.p + j * T, j);
				op.store_many(x0 + by * m.O_out + j * m.S_out, wide, tile.p + j * T);
			}
		}
	});

	return true;
}

static void tile_transformed(cplx* tile, size_t T, size_t wide, unsigned P, bool forward, double scale = 1.)
{
	const int64_t shape[2] = { (int64_t)P, (int64_t)wide }, strides[2] = { (int64_t)T, 1 };

	mrlang_cpu_fft_strided_f32(tile, 2, shape, strides, 1, forward ? 1 : 0, scale, 1);
}

template <int AX>
static bool one_way(const AnyLine<AX>& op, const Geom& m, unsigned P, size_t rows, bool forward)
{
	return by_tiles(op, m, P, rows, [&](cplx* tile, size_t T, size_t wide, size_t, size_t) { tile_transformed(tile, T, wide, P, forward); });
}

/* The transform, weights, and the one back. */
template <int AX>
static bool round_trip(const AnyLine<AX>& op, const List& middle, const Geom& m, unsigned P, size_t rows)
{
	AnyLine<AX> last = op;
	const bool real = 0.f == op.scale.y;

	if (real)
		last.scale = { 1.f, 0.f };	/* with the transform back */

	return by_tiles(last, m, P, rows, [&](cplx* tile, size_t T, size_t wide, size_t by, size_t x0) {

		tile_transformed(tile, T, wide, P, true);

		for (unsigned j = 0; j < P; j++)
			weigh(middle, 0, (0 == AX) ? j : (unsigned)by, (0 == AX) ? (unsigned)by : j, (unsigned)x0, tile + j * T, wide);

		tile_transformed(tile, T, wide, P, false, real ? op.scale.x : 1.);
	});
}
#endif

#ifdef MRLANG_LINES_LIBRARY
/* A pair of images there and back, a tile of each at a time (pair.cuh). */
template <int AX, bool GATHERS>
static bool pair_trip(const AnyLine<AX>& first, const Pairing& op, const Geom& m, unsigned P, size_t rows, size_t plane)
{
	/* Along the last axis `rows` lie one behind the other, else columns of a row do. */
	const size_t some = std::max((size_t)1, (size_t)(MRLANG_ANY_ROWS / 2) / P);
	const size_t T = (2 == AX) ? some : std::min(m.nx, std::max((size_t)16, (size_t)32768 / P / 8 * 8));
	const size_t across = (2 == AX) ? 1 : (m.nx + T - 1) / T, units = (2 == AX) ? (rows + T - 1) / T : rows * across;
	const size_t in = std::min((size_t)m.n_in, (size_t)P), out = std::min((size_t)m.n_out, (size_t)P);
	const int64_t shape_of[2] = { (int64_t)P, (int64_t)T };
	const bool real = 0.f == first.scale.y;
	AnyLine<AX> line[2] = { first, first };

	line[1].in.p += first.in.image;
	line[1].out.p += first.out.image;

	for (AnyLine<AX>& l : line) {

		/* The weights of the second image. */
		if (&l != line)
			for (Listed* f : { &l.in.w.f0, &l.in.w.f1, &l.in.w.f2, &l.in.w.f3, &l.out.w.f0, &l.out.w.f1, &l.out.w.f2, &l.out.w.f3 })
				if (compose::PHASES != f->kind)
					f->w += f->step;

		if (real)
			l.scale = { 1.f, 0.f };
	}

	/* Planes that threads take one by one come here at the same time. */
	static std::mutex adding;

	over_threads(units, [&](size_t begin, size_t end) {

		const Lent tiles(2 * T * P);
		Sums sums = { 0., 0., 0. };

		for (size_t u = begin; u < end; u++) {

			const size_t by = u / across, x0 = (2 == AX) ? 0 : (u % across) * T, r0 = u * T;
			const size_t wide = std::min(((2 == AX) ? rows - r0 : m.nx - x0), T);
			const auto sign = [&](cplx* row, size_t j) {

				if ((2 != AX) && m.centred && (0 != (j & 1)))
					for (size_t c = 0; c < wide; c++)
						row[c] = cscale(row[c], -1.f);

				for (size_t c = 1; (2 == AX) && m.centred && (c < P); c += 2)
					row[c] = cscale(row[c], -1.f);
			};
			const auto turned = [&](cplx* tile, bool forward) {

				const double scale = (!forward && real) ? first.scale.x : 1.;

				if (2 != AX)
					return tile_transformed(tile, T, wide, P, forward, scale);

				const int64_t shape[2] = { (int64_t)wide, shape_of[0] }, strides[2] = { (int64_t)P, 1 };

				mrlang_cpu_fft_strided_f32(tile, 2, shape, strides, 2, forward ? 1 : 0, scale, 1);
			};

			for (unsigned v = 0; v < 2; v++) {

				cplx* const tile = tiles.p + v * T * P;

				if ((1 == v) && (0 != op.zero)) {

					memset((void*)tile, 0, sizeof(cplx) * T * P);
					continue;
				}

				if (2 == AX) {

					for (size_t r = 0; r < wide; r++) {

						line[v].load_many((r0 + r) * P, P, tile + r * P);
						sign(tile + r * P, r);
					}

				} else {

					for (size_t j = 0; j < in; j++) {

						line[v].load_many(x0 + by * m.O_in + j * m.S_in, wide, tile + j * T);
						sign(tile + j * T, j);
					}

					memset((void*)(tile + in * T), 0, sizeof(cplx) * (P - in) * T);
				}

				turned(tile, true);
			}

			for (size_t j = 0; j < ((2 == AX) ? wide : (size_t)P); j++) {

				const unsigned a = (unsigned)((2 == AX) ? (r0 + j) / plane : (0 == AX) ? j : by), b = (unsigned)((2 == AX) ? (r0 + j) % plane : (0 == AX) ? by : j);
				const size_t n = (2 == AX) ? P : wide;
				cplx *const x = tiles.p + j * ((2 == AX) ? P : T), *const y = x + T * P;

				paired<GATHERS>(op, a, b, (unsigned)x0, x, y, n, &sums);
				move<false>(op.moves, a, b, (unsigned)x0, x, x, n, 1.f);
				move<false>(op.moves, a, b, (unsigned)x0, y, y, n, 1.f);
			}

			for (unsigned v = (0 != op.alone) ? 1 : 0; v < 2; v++) {

				cplx* const tile = tiles.p + v * T * P;

				turned(tile, false);

				if (2 == AX) {

					for (size_t r = 0; r < wide; r++) {

						sign(tile + r * P, r);
						line[v].store_many((r0 + r) * P, P, tile + r * P);
					}

				} else {

					for (size_t j = 0; j < out; j++) {

						sign(tile + j * T, j);
						line[v].store_many(x0 + by * m.O_out + j * m.S_out, wide, tile + j * T);
					}
				}
			}
		}

		if (GATHERS) {

			const std::lock_guard<std::mutex> lock(adding);
			const double scale = 2. * M_PI / ((double)P * (double)P);

			op.found[0] += scale * sums.lo;
			op.found[1] += scale * sums.hi;
			op.found[2] += scale * sums.all;
		}
	});

	return true;
}

/* The same along the last axis, some rows at a time in a thread's cache, or where they are
 * written if nothing is left to be done with them there. */
static bool row_trip(const AnyLine<2>& op, const List& middle, size_t rows, size_t plane, unsigned P, bool centred)
{
	const Side& out = op.out;
	const bool there = (0 == out.adds) && (0 == out.w.n) && (0 == out.row.many) && (0 == out.from) && (out.n == P) && (out.e2 == P);
	/* Planes that are apart, a strip of each: no more than one of them at a time. */
	const size_t whole = (there && (out.e1 != plane)) ? plane : rows;
	const size_t T = std::min(whole, std::max((size_t)1, (size_t)MRLANG_ANY_ROWS / P)), each = (whole + T - 1) / T;
	const cplx scale = op.scale;
	AnyLine<2> last = op;

	last.scale = (0.f == scale.y) ? cplx{ 1.f, 0.f } : scale;

	over_threads(each * (rows / whole), [&](size_t begin, size_t end) {

		const Lent tile(there ? 0 : T * P);
		const int64_t strides[2] = { (int64_t)P, 1 };

		for (size_t u = begin; u < end; u++) {

			const size_t first = u / each * whole + u % each * T, some = std::min((u / each + 1) * whole - first, T);
			const int64_t shape[2] = { (int64_t)some, (int64_t)P };
			const auto place = [&](size_t r) { return there ? out.p + out.at((unsigned)((first + r) / plane), (unsigned)((first + r) % plane), 0) : tile.p + r * P; };
			const auto sign = [&](cplx* row) {

				for (unsigned j = 1; centred && (j < P); j += 2)
					row[j] = cscale(row[j], -1.f);
			};

			for (size_t r = 0; r < some; r++) {

				op.load_many((first + r) * P, P, place(r));
				sign(place(r));
			}

			mrlang_cpu_fft_strided_f32(place(0), 2, shape, strides, 2, 1, 1., 1);

			for (size_t r = 0; r < some; r++)
				weigh(middle, 0, (unsigned)((first + r) / plane), (unsigned)((first + r) % plane), 0, place(r), P);

			mrlang_cpu_fft_strided_f32(place(0), 2, shape, strides, 2, 0, (0.f == scale.y) ? scale.x : 1., 1);

			for (size_t r = 0; r < some; r++) {

				sign(place(r));

				if (!there)
					last.store_many((first + r) * P, P, place(r));
				else if (0.f != scale.y)
					write(place(r), place(r), scale, false, P);
			}
		}
	});

	return true;
}
#endif

struct Any {

	std::vector<compose::Factor> factors;
	compose::Plan plan;
	std::vector<compose::Group> groups;	/* parts that go together */
	compose::Strip strip;	/* the first of the strips that a thread takes through all passes */
	std::vector<std::vector<int64_t>> own;	/* a processor's parts by the images they write to */
	std::vector<compose::Planes> planes;	/* for a card, which may take them a plane at a time */
	std::vector<double> numbers;	/* of the weights that follow from their place, of the next run */
	std::vector<const char*> given;	/* and the arrays of those that are told with it */
	bool spends = false;	/* whether that run may write over its input */

	/* Where each image lies that is read, written and kept between the passes, if they do not
	 * follow one another; null: an image of zeros, or one that nobody asked for. */
	std::vector<cplx*> from, onto, hold;
	double* found = nullptr;	/* what a pair of images adds its sums to, three a row */

	bool holds() const
	{
		return !hold.empty() && (1 == plan.parts.size()) && (1 == plan.parts[0].arrays.size())
				&& (hold.size() == (size_t)plan.parts[0].arrays[0].images);
	}

	bool list(const std::vector<compose::Weight>& w, const compose::Triple& box, int64_t images, List* l) const { return listed(w, box, images, numbers, given, l); }
	/* What lies in the middle of a pass: whole lines of the transform. */
	bool middle(const compose::Pass& p, List* l) const
	{
		compose::Triple box = p.in;

		if ((compose::Pass::INNER == p.kind) || (compose::Pass::ROUND == p.kind))
			box[(size_t)p.axis] = p.length;

		return list(p.middle, box, (p.matrices.size() > 1) ? p.rows : p.count, l);
	}

	/* The array that lies in the output, which is written anew then, or in the input. */
	int lodged(bool keep) const { return strip.any() ? -1 : ((plan.lodged >= 0) && !keep) ? plan.lodged : -1; }
	int lent(bool keep) const { return (strip.any() || !spends || (lodged(keep) >= 0)) ? -1 : plan.lent; }
	int64_t held(bool keep = false) const
	{
		if (holds())
			return 0;

		if ((lodged(keep) >= 0) || (lent(keep) >= 0))
			return plan.beside;

		int64_t items = 1;

		for (const compose::Group& group : groups)
			items = std::max(items, group.items);

		return items * strip.held(plan.work);
	}

	/* Where a pass of a part reads and writes; `dst` with `adds` in place of the output
	 * where a thread has its own. */
	bool sides(const compose::Pass& p, const compose::Part& part, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip, Side* side) const
	{
		const compose::Place* const places[2] = { &p.load, &p.store };

		for (unsigned k = 0; k < 2; k++) {

			const compose::Place& at = *places[k];
			const bool own = at.array >= 0;
			compose::Triple box = own ? part.arrays[at.array].box : (0 == k) ? plan.input : plan.output;

			for (int d = 0; d < 3; d++)
				if (own && strip.has(d) && !strip.whole)
					box[d] = strip.n[d];

			const size_t size = (size_t)(box[0] * box[1] * box[2]);
			cplx* const base = (own && (at.array == lodged(adds))) ? dst + plan.writes : (own && (at.array == lent(adds))) ? (cplx*)src + plan.reads : own ? work + strip.held(part.arrays[at.array].offset) : (0 == k) ? (cplx*)src + plan.reads : dst + plan.writes;
			const std::vector<cplx*>& apart = own ? hold : (0 == k) ? from : onto;
			const auto image = [&](int64_t i) {

				if (apart.empty())
					return base + (size_t)i * size;

				cplx* const p = apart[(size_t)i];

				return (nullptr == p) ? nullptr : p + (own ? 0 : (0 == k) ? plan.reads : plan.writes);
			};

			const compose::Triple& begin = (0 == k) ? p.first : p.then;
			cplx *const one = image(at.image), *const next = (0 != at.step) ? image(at.image + at.step) : one;
			const size_t in = (size_t)((begin[0] * box[1] + begin[1]) * box[2] + begin[2]);

			/* Of a pair one may be missing. */
			side[k].p = (nullptr != one) ? one + in : (nullptr != next) ? next + in : nullptr;
			side[k].image = ((nullptr != one) && (nullptr != next)) ? (size_t)(next - one) : 0;
			side[k].lacks = (nullptr == one) ? 1u : (nullptr == next) ? 2u : 0u;
			side[k].e1 = (unsigned)box[1];
			side[k].e2 = (unsigned)box[2];
			side[k].from = (unsigned)((0 == k) ? p.from : p.to);
			side[k].n = (unsigned)((0 == k) ? p.in : p.out)[p.axis];
			side[k].adds = at.adds || (adds && !own);

			if (!list(at.weights, (0 == k) ? p.in : p.out, ((1 == k) && (1 == p.matrices.size())) ? p.rows : p.count, &side[k].w) || !rowed(at, image, &side[k].row))
				return false;
		}

		return true;
	}

	/* The row that a side is loaded or stored with, whose images lie at equal distances. */
	template <class Image>
	bool rowed(const compose::Place& at, const Image& image, Rowed* to) const
	{
		const compose::Row& row = at.row;

		if (0 == row.many)
			return true;

		const int64_t first = (nullptr != image(at.image)) ? at.image : at.image + at.step;
		const auto each = [&](int64_t j) { return (uintptr_t)image(first + j * row.step); };

		*to = Rowed{ row.data, (ptrdiff_t)row.next, (row.many > 1) ? (ptrdiff_t)(each(1) - each(0)) / (ptrdiff_t)sizeof(cplx) : 0, row.number, (unsigned)row.many };

		for (const int64_t k : { at.image, at.image + at.step })
			for (int64_t j = 0; j < row.many; j++)
				if ((nullptr == image(k)) ? (nullptr != image(k + j * row.step)) : (image(k + j * row.step) != image(k) + j * to->each))
					return false;

		return told(given, &to->w);
	}

	/* What moves a pair of images, and by what that changes or where its sums go. */
	bool paired_by(const compose::Phase& by, Pairing* op) const
	{
		const size_t row = 3 * (size_t)by.row, other = 3 * (size_t)by.other;

		if ((row + 3 > numbers.size()) || (by.gathers ? (nullptr == found) : (other + 3 > numbers.size())))
			return false;

		op->moves = Moving(by, numbers.data() + row);
		op->rate = by.gathers ? op->moves : Moving(by, numbers.data() + other);
		op->found = by.gathers ? found + other : nullptr;
		op->lo = (int)(by.from[by.lo()] - by.of[by.lo()] / 2);
		op->hi = (int)(by.from[by.hi()] - by.of[by.hi()] / 2);
		return true;
	}

	/* Zeros in what a pass writes, which may be a part of every plane. */
	static bool cleared(const Side& to, const compose::Triple& box)
	{
		const bool near = box[1] == (int64_t)to.e1;	/* no rows are left out */
		const int64_t planes = near ? 1 : box[0], rows = near ? box[0] * box[1] : box[1];
		bool ok = true;

		for (int64_t z = 0; ok && (z < planes); z++) {

			cplx* const plane = to.p + (size_t)z * to.e1 * to.e2;
#ifdef MRLANG_LINES_LIBRARY
			for (int64_t y = 0; y < rows; y++)
				memset((void*)(plane + (size_t)y * to.e2), 0, sizeof(cplx) * (size_t)box[2]);
#else
			ok = cudaSuccess == cudaMemset2DAsync(plane, sizeof(cplx) * to.e2, 0, sizeof(cplx) * (size_t)box[2], (size_t)rows, stream());
#endif
		}

		return ok;
	}

	/* What lies in the middle of an innermost pass, or is all of one of its own. */
	template <class M>
	bool across(const compose::Pass& p, const Side* side, AcrossOf<M>* op) const
	{
		op->before = side[0].w;
		op->behind = side[1].w;

		if (!middle(p, &op->middle))
			return false;

		op->count = (unsigned)p.count;
		op->rows = (unsigned)p.rows;
		op->matrices = (unsigned)p.matrices.size();
		op->scale = cplx{ p.scale[0], p.scale[1] };
		op->d1 = Divisor((unsigned)p.in[1]);
		op->d2 = Divisor((unsigned)p.length);

		if (op->matrices > 0)
			table(p.matrices[0], &op->there);

		if (op->matrices > 1)
			table(p.matrices[1], &op->back);

		return ((op->matrices < 1) || told(given, &op->there.p)) && ((op->matrices < 2) || told(given, &op->back.p));
	}

#ifndef MRLANG_LINES_LIBRARY
	/* Zeros where the samples of a table that lie at none of its places go, before its other ones
	 * are written; `next` of the items after the first. */
	static void unreached(const compose::Place& at, const compose::Triple& out, const Side& first, const Side& next, unsigned items)
	{
		const compose::Table& t = at.table;
		compose::Triple n = out;
		int64_t samples = 1;

		for (int d = t.begin; d < t.end; d++)
			samples *= n[d] = at.samples[d];

		if (t.all >= samples)
			return;

		const size_t places[3] = { (size_t)n[0], (size_t)n[1], (size_t)n[2] };
		AnyZero op = { first, Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) };

		for (unsigned item = 0; item < ((next.p == first.p) ? 1 : items); item++) {

			if (0 == ((0 == item) ? first.adds : next.adds))
				zero(op, places);

			op.out.p += next.p - first.p;
		}
	}

	static Gathered gathered(const compose::Place& at)
	{
		const compose::Table& t = at.table;
		unsigned step[3] = { 0, 0, 0 }, along[3] = { 1, 1, 1 }, behind = 1;

		for (int d = t.end - 1; d >= t.begin; d--) {

			step[d] = behind;
			behind *= (unsigned)at.grid[d];
			along[d] = (unsigned)at.samples[d];
		}

		return { t.start, t.entries, step[0], step[1], step[2], along[1], along[2], (unsigned)t.most };
	}
#endif

	/* A pass that picks samples or folds, `side` of the first item and `other` of the second. */
	bool folded(const compose::Pass& p, const compose::Pass& next, const Side* side, const Side* other, unsigned items, const compose::Strip& strip) const
	{
		const compose::Table& t = p.table;
		compose::Triple grid = p.grid, samples = p.samples, rest = p.in;

		for (int d = 0; d < 3; d++) {

			if ((t.begin <= d) && (d < t.end))
				rest[d] = 1;
			else
				grid[d] = samples[d] = 1;
		}

		const auto places = [](const compose::Triple& n) { return Places{ Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) }; };
		AnyFold f = { side[0], side[1], {}, {}, {}, t.reached, t.start, t.entries, places(grid), places(samples), places(rest),
			Divisor((unsigned)(rest[0] * rest[1] * rest[2])), items, other[1].adds, MIXED,
			(compose::Pass::FOLD == p.kind) ? FALL_AND_RISE : p.forward ? RISE : FALL, cplx{ p.scale[0], p.scale[1] }, 3 == t.end };

		f.in.beside(other[0]);
		f.out.beside(other[1]);

		const List in = f.in.w, out = f.out.w;

		if (RISE != f.way)
			shared(in, (0 == f.in.image) && (items > 1), true, &f.in.w, &f.there);

		if (FALL != f.way)
			shared(out, (0 == f.out.image) && (items > 1), false, &f.out.w, &f.back);

		if (FALL_AND_RISE == f.way) {

			List beside;

			if (!middle(p, &f.middle) || !middle(next, &beside))
				return false;

			f.middle.beside(beside);
			f.kind = conjugates(f.there, f.back) ? known_kind(f.there, f.in.w, f.out.w) : MIXED;

		} else {

			f.middle = (FALL == f.way) ? out : in;
			f.kind = (FALL == f.way) ? known_kind(f.there, f.in.w, f.in.w) : known_kind(f.back, f.out.w, f.out.w);
		}

		/* Places that nothing reaches hold zeros. */
		const compose::Triple& made = (FALL == f.way) ? grid : samples;
		const bool part = strip.has(t.begin);
		const int64_t reached = (FALL != f.way) ? t.all : part ? 0 : t.many;

		if ((reached < made[0] * made[1] * made[2]) && !(part && (RISE == f.way))) {

			const size_t n[3] = { (size_t)p.out[0], (size_t)p.out[1], (size_t)p.out[2] };
			AnyZero op = { f.out, Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) };

			if (part)	/* counted from the whole grid's first place */
				op.out.p += f.out.at((0 == t.begin) ? (unsigned)strip.lo[0] : 0, (1 == t.begin) ? (unsigned)strip.lo[1] : 0,
						(2 == t.begin) ? (unsigned)strip.lo[2] : 0);

			for (unsigned item = 0; item < ((0 == f.out.image) ? 1 : items); item++) {

				if (!f.summed(item))
					zero(op, n);

				op.out.p += f.out.image;
			}
		}

		return fold(f, (size_t)t.many, (size_t)t.most);
	}

	/* Pass `which` of a group of parts, each with `plan.work` places of its own.  On a
	 * processor only passes that fold take more than one together. */
#ifdef MRLANG_LINES_LIBRARY
	/* A pass by itself with weights that are made for it: each thread takes some places of an axis
	 * the pass does not mix, as many as its cache holds the weights of.  1: done, 0: they are few
	 * or all axes are mixed, below: it went wrong. */
	int in_boxes(size_t which, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work) const
	{
		const compose::Pass& p = plan.parts[(size_t)group.first].passes[which];
		bool made = false;

		for (const std::vector<compose::Weight>* w : { &p.load.weights, &p.middle, &p.store.weights })
			for (const compose::Weight& one : *w)
				made = made || one.made();

		const int64_t held = p.in[0] * p.in[1] * p.in[2], fits = MRLANG_STRIP / 2 / (int64_t)sizeof(cplx);

		if (!made || (held <= fits))
			return 0;

		for (int axis = 0; axis < 3; axis++) {

			const int64_t of = p.in[(size_t)axis], least = (2 == axis) ? MRLANG_LINES_RUN : 1;
			const int64_t n = std::max(least, of * fits / held / least * least);

			if ((of <= n) || !compose::detail::unmixed(p, axis, [&](int64_t m) { return m == of; }))
				continue;

			std::atomic<bool> ok{ true };

			over_threads((size_t)((of + n - 1) / n), [&](size_t begin, size_t end) {

				for (size_t at = begin; ok && (at < end); at++) {

					compose::Strip mine;

					mine.whole = true;
					mine.of[(size_t)axis] = of;
					mine.lo[(size_t)axis] = (int64_t)at * n;
					mine.n[(size_t)axis] = std::min(n, of - (int64_t)at * n);
					Expanding::mine().begin();

					if (!run(which, group, src, dst, adds, work, mine))
						ok = false;
				}
			});

			return ok ? 1 : -1;
		}

		return 0;
	}
#endif

	bool run(size_t which, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip = {}, const Last& last = {}) const
	{
		const compose::Part& part = plan.parts[(size_t)group.first];
		const compose::Pass mine = strip.any() ? compose::cut(part.passes[which], strip) : compose::Pass{};
		const compose::Pass& p = strip.any() ? mine : part.passes[which];
		const int64_t held = strip.held(plan.work);
		const bool blended = !p.matrices.empty() && (nullptr != p.matrices[0].blend.data);
		cudaStream_t s = stream();
		Side side[2];

#ifdef MRLANG_LINES_LIBRARY
		if (const int went = strip.any() ? 0 : in_boxes(which, group, src, dst, adds, work))
			return 1 == went;
#endif
		if (!sides(p, part, src, dst, adds, work, strip, side))
			return false;

		const compose::Part& after = plan.parts[(size_t)(group.first + (group.items > 1 ? 1 : 0))];
		const compose::Pass others = (strip.any() && (group.items > 1)) ? compose::cut(after.passes[which], strip) : compose::Pass{};
		const compose::Pass& next = (group.items <= 1) ? p : strip.any() ? others : after.passes[which];
#ifdef MRLANG_LINES_LIBRARY
		const bool alone = !compose::detail::Maker::picks(p.kind);
#else
		const bool alone = (compose::Pass::MATRIX == p.kind) && (blended || is_wide((size_t)p.count, p.matrices.size(), (size_t)p.rows));
#endif

		if ((group.items > 1) && alone) {

			bool ok = true;

			for (int64_t i = 0; i < group.items; i++)
				ok = ok && run(which, { group.first + i, 1 }, src, dst, adds, work + i * held, strip);

			return ok;
		}

		Side other[2];

		if (!sides(next, after, src, dst, adds, work + (group.items > 1 ? held : 0), strip, other))
			return false;

		if (compose::detail::Maker::picks(p.kind))
			return folded(p, next, side, other, (unsigned)group.items, strip);

#ifndef MRLANG_LINES_LIBRARY
		const bool one = (compose::Place::OUTPUT == p.store.array) && (p.store.image == next.store.image);
		const Beside beside = { one ? 1u : (unsigned)group.items, one ? (unsigned)group.items : 1u,
			!one && (side[0].p == other[0].p) };
		const Answer answer = { last, dst };
#endif

		const cplx scale = { p.scale[0], p.scale[1] };

#ifndef MRLANG_LINES_LIBRARY
		const bool falls = p.load.table.many > 0, rises = p.store.table.many > 0;

		for (Side* const ends : { side, other }) {

			if (falls)
				in_order(ends[0].w);

			if (rises)
				in_order(ends[1].w);
		}

		if (rises)
			unreached(p.store, p.out, side[1], other[1], (unsigned)group.items);
#endif

		if (compose::Pass::LINE == p.kind) {

			const unsigned P = (unsigned)p.length;
			size_t d[3] = { (size_t)p.in[0], (size_t)p.in[1], (size_t)p.in[2] };
			Length l;

			d[p.axis] = P;

			if (!length_of(P, &l, 0))
				return false;

			const unsigned d1 = (unsigned)d[1], d2 = (unsigned)d[2];

			if (2 == p.axis) {

				const AnyLine<2> op{ side[0], side[1], d1, d2, scale, 0 };
#ifdef MRLANG_LINES_LIBRARY
				return pass_row(d[0] * d[1], d[1], l, op, s, p.forward, p.centred);
#else
				const auto ops = many(op, AnyLine<2>{ other[0], other[1], d1, d2, scale, 0 }, beside);

				return by_length(l, [&](auto l) { return launch_any_row(d[0] * d[1], d[1], l, ops, s, p.forward, p.centred ? 1u : 0u); });
#endif
			}

			/* What a transform leaves is in its order, and a part of that is
			 * not the first places of it. */
			const unsigned in = p.forward ? (unsigned)(p.from + p.in[p.axis]) : P;
			const unsigned out = p.forward ? P : (unsigned)(p.to + p.out[p.axis]);
			const size_t S = (0 == p.axis) ? d[1] * d[2] : d[2];
			const size_t O = (0 == p.axis) ? d[2] : (size_t)P * d[2];
			const Geom m = { d[2], S, O, S, O, in, out, p.forward ? 0u : 1u, p.forward ? 1u : 0u, p.centred ? 1u : 0u };

			const auto strided = [&](auto op, size_t rows) {
#ifdef MRLANG_LINES_LIBRARY
				if (strip.any() && (0 <= p.store.array) && (0 == side[0].row.many) && !side[1].adds && (p.in == p.out) && (P == (unsigned)p.in[p.axis])
						&& (side[0].e2 == side[1].e2) && (side[0].e1 == side[1].e1) && (0.f == scale.y))
					return where_it_lies(op, m, P, rows, p.forward);

				if (strip.any() && (which + 1 == part.passes.size()) /* nobody reads what it loads any more */ && (0 <= p.load.array) && (0 == side[1].row.many) && (p.in == p.out) && (P == (unsigned)p.in[p.axis]) && (0.f == scale.y))
					return from_where_it_lies(op, m, P, rows, p.forward);

				return one_way(op, m, P, rows, p.forward);
#else
				const auto launch = [&](auto one) {

					auto then = one;

					line_of(then) = decltype(op){ other[0], other[1], d1, d2, scale, 0 };

					const auto ops = many(one, then, beside);

					return by_length(l, [&](auto l) { return launch_any_strided(m, l, ops, s, rows, p.forward, answer); });
				};
				constexpr int AX = decltype(op)::axis;
				const Gathered fall = gathered(p.load), rise = gathered(p.store);

				return falls ? launch(AnyFalling<AX>{ op, fall, rise })
						: rises ? launch(AnyRising<AX>{ op, fall, rise }) : launch(op);
#endif
			};

			return (0 == p.axis) ? strided(AnyLine<0>{ side[0], side[1], d1, d2, scale, 0 }, d[1])
					     : strided(AnyLine<1>{ side[0], side[1], d1, d2, scale, 0 }, d[0]);
		}

		if ((nullptr == side[0].p) || (nullptr == side[1].p)) {	/* zeros, or for nobody */

			if (nullptr == side[1].p)
				return true;

			return (p.store.array >= 0) && (1 == ((1 == p.matrices.size()) ? p.rows : p.count)) && cleared(side[1], p.out);
		}

		const bool pair = (compose::Pass::ROUND == p.kind) && (1 == p.matrices.size());

		if (!pair && ((0 != side[0].lacks) || (0 != side[1].lacks)))
			return false;

		if (compose::Pass::ROUND == p.kind) {

			const unsigned P = (unsigned)p.length;
			size_t d[3] = { (size_t)p.in[0], (size_t)p.in[1], (size_t)p.in[2] };
			Length l;
			List middle, beyond;

			d[p.axis] = P;

			if (!length_of(P, &l, 0) || !this->middle(p, &middle) || !this->middle(next, &beyond))
				return false;

			const unsigned d1 = (unsigned)d[1], d2 = (unsigned)d[2];
			const size_t S = (0 == p.axis) ? d[1] * d[2] : d[2], O = (0 == p.axis) ? d[2] : (size_t)P * d[2];
			const Geom m = { d[2], S, O, S, O, (unsigned)(p.from + p.in[p.axis]), (unsigned)(p.to + p.out[p.axis]), 0u, 0u, p.centred ? 1u : 0u };

			if (pair) {

				Pairing one;

				if ((1 == side[0].lacks) || (2 == side[1].lacks) || !paired_by(p.matrices[0].phase, &one))
					return false;

				one.zero = (0 != side[0].lacks) ? 1 : 0;
				one.alone = (0 != side[1].lacks) ? 1 : 0;

				const auto go = [&](auto line, auto gathers, size_t rows) {

					constexpr int AX = decltype(line)::axis;
					constexpr bool GATHERS = decltype(gathers)::value;
#ifdef MRLANG_LINES_LIBRARY
					return pair_trip<AX, GATHERS>(line, one, m, P, rows, d[1]);
#else
					using Op = AnyPair<AX, GATHERS>;

					Op then{ line, one };

					then.line.in = other[0];
					then.line.out = other[1];

					const auto ops = many(Op{ line, one }, then, beside);

					return by_length(l, [&](auto l) { return launch_any_pair((2 == AX) ? rows : d[2], (2 == AX) ? 1 : rows, d[1], l, ops, s, 2 != AX); });
#endif
				};
				const auto along = [&](auto line, size_t rows) {

					return p.matrices[0].phase.gathers ? go(line, std::true_type{}, rows) : go(line, std::false_type{}, rows);
				};

				return (0 == p.axis) ? along(AnyLine<0>{ side[0], side[1], d1, d2, scale, 0 }, d[1])
					: (1 == p.axis) ? along(AnyLine<1>{ side[0], side[1], d1, d2, scale, 0 }, d[0])
							: along(AnyLine<2>{ side[0], side[1], d1, d2, scale, 0 }, d[0] * d[1]);
			}

#ifndef MRLANG_LINES_LIBRARY
			const bool of_rows = (0 != side[0].row.many) || (0 != side[1].row.many);

			if (of_rows && !((1 == middle.n) && (compose::PHASES == middle.f0.kind)))
				return false;	/* `Limits::rows` */
#endif
			const auto round = [&](auto line, size_t rows) {
#ifdef MRLANG_LINES_LIBRARY
				return round_trip(line, middle, m, P, rows);
#else
				if ((1 == middle.n) && (compose::PHASES == middle.f0.kind)) {

					constexpr int AX = decltype(line)::axis;
					const Moving moves(middle.f0);
					const auto sheared = [&](auto one, auto then) {

						using Shear = AnyRound<AX, decltype(one), Moving>;

						const auto ops = many(Shear{ one, moves }, Shear{ then, moves }, beside);

						return by_length(l, [&](auto l) { return launch_any_round(m, l, ops, s, rows, answer, 1u, side[1].adds, side[0].p == other[0].p); });
					};
					const AnyLine<AX> then{ other[0], other[1], d1, d2, scale, 0 };

					return of_rows ? sheared(AnyRows<AX>{ line }, AnyRows<AX>{ then }) : sheared(line, then);
				}

				constexpr int AX = decltype(line)::axis;
				Weighing weights{ middle, Divisor(), { 1.f, 0.f }, 0 }, others = weights;	/* the scale is the store's */

				others.w = beyond;

				const auto launch = [&](auto one) {

					auto then = one;

					line_of(then.line) = decltype(line){ other[0], other[1], d1, d2, scale, 0 };
					then.mid = others;

					const auto ops = many(one, then, beside);

					return by_length(l, [&](auto l) { return launch_any_round(m, l, ops, s, rows, answer, falls ? (unsigned)std::max(p.load.table.most, p.store.table.most) : 1u, side[1].adds, side[0].p == other[0].p); });
				};

				return falls ? launch(AnyRoundBetween<AX>{ { line, gathered(p.load), gathered(p.store) }, weights })
					     : launch(AnyRound<AX>{ line, weights });
#endif
			};

			if (2 == p.axis) {

				const AnyLine<2> line{ side[0], side[1], d1, d2, scale, 0 };
#ifdef MRLANG_LINES_LIBRARY
				return row_trip(line, middle, d[0] * d[1], d[1], P, p.centred);
#else
				const AnyLine<2> then{ other[0], other[1], d1, d2, scale, 0 };
				const auto rows = [&](auto line, auto then, auto mid, auto beyond) {

					using Op = AnyRowRound<decltype(mid), decltype(line)>;

					const auto ops = many(Op{ line, mid }, Op{ then, beyond }, beside);

					return by_length(l, [&](auto l) { return launch_any_row_round(d[0] * d[1], d[1], l, ops, s, p.centred ? 1u : 0u); });
				};

				if ((1 == middle.n) && (compose::PHASES == middle.f0.kind)) {

					const Moving moves(middle.f0);

					return of_rows ? rows(AnyRows<2>{ line }, AnyRows<2>{ then }, moves, moves) : rows(line, then, moves, moves);
				}

				return rows(line, then, Weighing{ middle, Divisor(), { 1.f, 0.f }, 0 }, Weighing{ beyond, Divisor(), { 1.f, 0.f }, 0 });
#endif
			}

			return (0 == p.axis) ? round(AnyLine<0>{ side[0], side[1], d1, d2, scale, 0 }, d[1])
					     : round(AnyLine<1>{ side[0], side[1], d1, d2, scale, 0 }, d[0]);
		}

#ifdef MRLANG_LINES_CUBE
		if ((compose::Pass::SIDE == p.kind) || (compose::Pass::TURN == p.kind)) {

			Length first, rows;

			if (!length_of((unsigned)p.in[0], &first) || !length_of((unsigned)p.in[2], &rows, 0))
				return false;

			const Cube m = { { (unsigned)p.in[0], (unsigned)p.in[1], (unsigned)p.in[2] }, (unsigned)p.cut[0], (unsigned)p.cut[1],
				p.centred ? 1u : 0u, Light{ rows }, Light{ first } };

			if (compose::Pass::SIDE == p.kind) {

				const auto ops = many(AnySide{ { side[0], side[1], m.P[1], m.P[2], scale, 0 } }, AnySide{ { other[0], other[1], m.P[1], m.P[2], scale, 0 } }, beside);

				return cube_rows(m.W, [&](auto w) {

					return p.forward ? launch_any_side<decltype(w)::value, true>(m, ops, s, answer) : launch_any_side<decltype(w)::value, false>(m, ops, s, answer);
				});
			}

			Across op{}, then{};
			Weighing weights, others;

			if (!across(p, side, &op) || !across(next, other, &then) || !weighing(op, &weights) || !weighing(then, &others))
				return false;

			const auto ops = many(weights, others, beside);

			return cube_beside(m.S, [&](auto known) {

				constexpr unsigned S = decltype(known)::value;
				const ptrdiff_t step = other[0].p - side[0].p;

				return (MORE == cube_columns(m.P[0], S)) ? launch_any_turn<S, MORE>(m, ops, side[0].p, step, s)
									 : launch_any_turn<S, FEW>(m, ops, side[0].p, step, s);
			});
		}
#endif
		const size_t n[3] = { (size_t)p.in[0], (size_t)p.in[1], (size_t)p.in[2] };
		const Divisor n1((unsigned)n[1]), n2((unsigned)n[2]);

		if (blended) {

			AnyEachOf<Blended> op{ side[0], side[1], {}, n1, n2 };

			if (!across(p, side, &op.op))
				return false;
#ifdef MRLANG_LINES_LIBRARY
			return each(op, n);
#else
			return pass_wide(op, n[0] * n[1] * n[2], s);
#endif
		}

		Across op{};

		if (!across(p, side, &op))
			return false;
#ifndef MRLANG_LINES_LIBRARY
		Across then{};

		if (!across(next, other, &then))
			return false;
#endif
		if (compose::Pass::INNER == p.kind) {

			Length l;
			Outer outer = {};

			if (!length_of((unsigned)p.length, &l, 0))
				return false;

			/* The lines lie in their natural order: one pass was taken whose
			 * length has no factors, for which `order` and `period` change nothing. */
			outer.count = 1;
			outer.l[0] = Length{ 0, 0, 1, 1, 1, 0, 0 };
			outer.centred = p.centred ? 1 : 0;

			const size_t rows = (size_t)(p.in[0] * p.in[1]);

#ifdef MRLANG_LINES_LIBRARY
			return (1 == p.count) ? pass_inner(side[0].p, rows, (size_t)p.in[2], l, outer, op, s)
					      : pass_mixed(side[0].p, rows, (size_t)p.in[2], op.count, side[0].image, l, outer, op, s);
#else
			const ptrdiff_t step = other[0].p - side[0].p;
			const auto inner = [&](const auto& ops) {

				return by_length(l, [&](auto l) { return launch_any_inner(side[0].p, step, rows, (size_t)p.in[2], l, outer, ops, s); });
			};

			if ((1 == p.count) && (0 == op.matrices)) {

				Weighing weights, others;

				return weighing(op, &weights) && weighing(then, &others) && inner(many(weights, others, beside));
			}

			if (1 == p.count)
				return inner(many(Crossing{ op }, Crossing{ then }, beside));

			const auto mixed = [&](auto known) {

				using Op = Mixed<decltype(known)::value>;

				const auto ops = many(Op{ op }, Op{ then }, beside);

				return by_length(l, [&](auto l) { return launch_any_mixed(side[0].p, step, rows, (size_t)p.in[2], op.count, side[0].image, l, outer, ops, s); });
			};

			switch (Mixed<0>::storable(op) ? op.count : 0) {
			case 2: return mixed(std::integral_constant<unsigned, 2>{});
			case 3: return mixed(std::integral_constant<unsigned, 3>{});
			case 4: return mixed(std::integral_constant<unsigned, 4>{});
			case 5: return mixed(std::integral_constant<unsigned, 5>{});
			case 6: return mixed(std::integral_constant<unsigned, 6>{});
			case 7: return mixed(std::integral_constant<unsigned, 7>{});
			case 8: return mixed(std::integral_constant<unsigned, 8>{});
			default: return mixed(std::integral_constant<unsigned, 0>{});
			}
#endif
		}

#ifdef MRLANG_LINES_LIBRARY
		return each(AnyEach{ side[0], side[1], op, n1, n2 }, n);
#else
		return each(AnyEach{ side[0], side[1], op, n1, n2 }, AnyEach{ other[0], other[1], then, n1, n2 }, beside, n);
#endif
	}

	/* Passes `from` to `to` of a group. */
	bool run(size_t from, size_t to, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip, const Last& last) const
	{
#ifdef MRLANG_LINES_LIBRARY
		Expanding::mine().begin();
#endif
		for (size_t which = from; which < to; which++) {
#ifdef MRLANG_LINES_LIBRARY
			if (const size_t went = (1 == group.items) ? in_flat_trips(which, to, group.first, src, dst, adds, work, strip) : 0) {

				which += went - 1;
				continue;
			}
#endif
			if (!run(which, group, src, dst, adds, work, strip, (which + 1 == plan.parts[(size_t)group.first].passes.size()) ? last : Last{}))
				return false;
		}

		return true;
	}

	bool run(const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip = {}, const Last& last = {}) const
	{
		return run(0, plan.parts[(size_t)group.first].passes.size(), group, src, dst, adds, work, strip, last);
	}

#ifndef MRLANG_LINES_LIBRARY
	/* One end of the planes, whose passes run along `axis`: that of the first part, with the steps
	 * to the next coil in the lists. */
	bool end_of(const compose::Place& at, const compose::Place& coil, const compose::Triple& box, const compose::Triple& n,
			cplx* base, int axis, int64_t from, bool loads, AnyPlanes::End* to) const
	{
		const size_t e[3] = { (size_t)(box[1] * box[2]), (size_t)box[2], 1 };
		List all, next;

		if (!list(at.weights, n, 1, &all) || !list(coil.weights, n, 1, &next))
			return false;

		all.beside(next);
		*to = AnyPlanes::End{ base + (size_t)at.image * e[0] * (size_t)box[0], e[axis], e[1 - axis], (unsigned)from, (unsigned)n[axis], {}, {} };
		shared(all, true, loads, &to->all, &to->own);

		if (0 == axis)
			return true;

		for (List* const l : { &to->all, &to->own })
			by_lines(l);

		return true;
	}

	/* The first of the outer axes and the second change places: lines before planes. */
	static void by_lines(List* l)
	{
		for (Listed* const w : { &l->f0, &l->f1, &l->f2, &l->f3 })
			std::swap(w->s0, w->s1);
	}

	/* All that an item of the planes is, from its first coil on. */
	bool plane_of(const compose::Part& part, const compose::Part& coil, const cplx* src, cplx* dst, bool keep, AnyPlanes* to) const
	{
		const compose::Pass &there = part.passes[0], &row = part.passes[1], &back = part.passes[2];
		const cplx a = { there.scale[0], there.scale[1] }, b = { back.scale[0], back.scale[1] };
		List next;

		if (   !end_of(there.load, coil.passes[0].load, plan.input, there.in, (cplx*)src + plan.reads, there.axis, there.from, true, &to->in)
		    || !end_of(back.store, coil.passes[2].store, plan.output, back.out, dst + plan.writes, there.axis, back.to, false, &to->out))
			return false;

		/* All that stands between, as in `weighing`. */
		std::vector<compose::Weight> middle, others;

		for (const auto& [p, l] : { std::make_pair(&part, &middle), std::make_pair(&coil, &others) })
			for (const auto* w : { &p->passes[0].store.weights, &p->passes[1].load.weights, &p->passes[1].middle, &p->passes[1].store.weights, &p->passes[2].load.weights })
				l->insert(l->end(), w->begin(), w->end());

		if (!list(middle, there.out, 1, &to->mid) || !list(others, there.out, 1, &next))
			return false;

		to->mid.beside(next);

		if (1 == there.axis)
			by_lines(&to->mid);

		to->scale = { a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x };
		to->scaled = { row.scale[0], row.scale[1] };
		to->adds = keep ? 1 : 0;
		to->planes = (unsigned)there.in[1 - there.axis];
		return true;
	}

	/* The planes as plane.cuh has them, with the lengths of their two axes; none: another way. */
	mrlang::planes::Slices flat(Length* l0, Length* l1) const
	{
		if (planes.empty() || !planes_wanted() || !launches_together() || (0 != tune().upto))
			return {};

		const compose::Pass &there = plan.parts[0].passes[0], &row = plan.parts[0].passes[1], &back = plan.parts[0].passes[2];
		const size_t slices = (size_t)(planes[0].items * there.in[1 - there.axis]);

		if (((int64_t)slices * planes[0].coils < 2) || (there.centred != row.centred) || !length_of((unsigned)there.length, l0) || !length_of((unsigned)row.length, l1) || !is_wide(*l0) || !is_wide(*l1))
			return {};

		return { (size_t)std::max(there.from + there.in[there.axis], back.to + back.out[there.axis]), (size_t)there.in[2], l0->P, l1->P, 1, slices };
	}

	/* `go` with the kind of kernel that has both lengths. */
	template <class Go>
	static auto by_lengths(const Length& l0, const Length& l1, const Go& go)
	{
		return (is_light(l0) && is_light(l1)) ? go(Light{}) : go(Wide{});
	}

	/* The working memory that planes take, 0: they do not go this way. */
	int64_t flat_room(void) const
	{
		Length l0, l1;
		const auto laid = flat(&l0, &l1);

		return (0 == laid.items) ? 0 : (int64_t)by_lengths(l0, l1, [&](auto l) { return room_any_planes<decltype(l)>(laid); });
	}

	/* The three passes of planes in one launch, where they fit a card's cache.  Nothing of the
	 * plan's own working memory is taken then.  1: done, 0: not this way, -1: a launch after the
	 * first failed. */
	int in_planes(const cplx* src, cplx* dst, bool keep, const Last& last) const
	{
		Length l0, l1;
		const auto laid = flat(&l0, &l1);

		if (0 == laid.items)
			return 0;

		for (const compose::Planes& some : planes)
			if (!in_planes(some, laid, l0, l1, src, dst, keep, last))
				return (&some == &planes[0]) ? 0 : -1;

		return 1;
	}

	bool in_planes(const compose::Planes& planes, const mrlang::planes::Slices& laid, Length l0, Length l1, const cplx* src, cplx* dst, bool keep, const Last& last) const
	{
		const auto part = [&](int64_t item, int64_t coil) -> const compose::Part& {

			return plan.parts[(size_t)(planes.first + std::min(item, planes.items - 1) * planes.item + std::min(coil, planes.coils - 1) * planes.coil)];
		};
		AnyPlanes a, b;
		Planes p = {};

		if (!plane_of(part(0, 0), part(0, 1), src, dst, keep, &a) || !plane_of(part(1, 0), part(1, 1), src, dst, keep, &b))
			return false;

		p.n0 = (unsigned)laid.n0;
		p.n1 = (unsigned)laid.n1;
		p.items = (unsigned)laid.items;
		p.coils = (unsigned)planes.coils;
		p.count = 1;
		p.centred = part(0, 0).passes[0].centred ? 1 : 0;
		p.t0 = twiddles(l0.P);
		p.t1 = twiddles(l1.P);

		if ((nullptr == p.t0) || (nullptr == p.t1))
			return false;

		l0.bare = l1.bare = tune().bare;

		const auto ops = many(a, b, Beside{ (unsigned)planes.items, (unsigned)planes.coils });
		const Answer answer = { last, dst };
		const unsigned kind = a.in.own.f0.kind & ~1u;
		const bool keeps = (1 == a.in.own.n) && conjugates(a.in.own, a.out.own) && ((compose::COMPLEX == kind) || (compose::PAIRS == kind));

		return by_lengths(l0, l1, [&](auto l) {

			using L = decltype(l);

			return launch_any_planes(p, laid, L{ l0 }, L{ l1 }, keeps, ops, stream(), answer);
		});
	}

	/* Whether the last pass of the last group makes each value of the one image that is written
	 * whole, in a kernel that has a solver's sums in its stores (`Ending`). */
	bool sums(void) const
	{
		const compose::Part& part = plan.parts[(size_t)groups.back().first];
		const compose::Pass& p = part.passes.back();
		const bool line = ((compose::Pass::LINE == p.kind) && (2 != p.axis)) || ((compose::Pass::ROUND == p.kind) && (2 != p.axis));

		return (1 == plan.outputs) && !plan.clears && (0 == plan.writes) && (p.out == plan.output) && (0 == p.store.table.many) && (0 == p.load.table.many) && (0 == p.store.row.many)
			&& (compose::Place::OUTPUT == p.store.array) && (line || ((compose::Pass::SIDE == p.kind) && !p.forward));
	}
#else
	/* A transform along the second axis, one along the last with weights or a matrix across `count`
	 * images and back, and the first one back, for each place of the first axis: planes that a
	 * core's cache holds, by two calls of the library.  No line is gathered, and the library takes
	 * both axes of 128^2 in the time of one (oneMKL, 92 against 40 GFlop/s of a core).  The answer:
	 * how many passes that were, 0: others. */
	size_t in_flat_trips(size_t which, size_t to, int64_t part_of, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip) const
	{
		const compose::Part& part = plan.parts[(size_t)part_of];
		size_t C = 0;

		while ((which + C < to) && (compose::Pass::LINE == part.passes[which + C].kind))
			C++;

		if ((0 == C) || (which + 2 * C + 1 > to) || strip.has(1) || strip.has(2))
			return 0;

		const compose::Pass& inner = part.passes[which + C];

		if ((compose::Pass::INNER != inner.kind) || ((size_t)inner.count != C) || ((1 == inner.matrices.size()) && ((size_t)inner.rows != C)) || (!inner.matrices.empty() && (nullptr != inner.matrices[0].blend.data)))
			return 0;

		const compose::Pass mid = strip.any() ? compose::cut(inner, strip) : inner;
		const compose::Pass& model = part.passes[which];
		const size_t P1 = (size_t)model.length, P2 = (size_t)mid.length, n0 = (size_t)mid.in[0], n2 = (size_t)mid.in[2];
		Side between[2];
		Across op{};

		if ((sizeof(cplx) * C * P1 * P2 > (size_t)MRLANG_FLAT) || (mid.in[1] != model.length) || !sides(mid, part, src, dst, adds, work, strip, between)
				|| !across(mid, between, &op))
			return 0;

		struct End { AnyLine<1> line; size_t rows; };
		std::vector<End> first, last;

		for (size_t k = 0; k < 2 * C + 1; k++) {

			if (C == k)
				continue;

			const bool there = k < C;
			const size_t c = there ? k : k - C - 1;
			const compose::Pass& one = part.passes[which + k];

			if ((compose::Pass::LINE != one.kind) || (1 != one.axis) || (there != one.forward) || (one.length != model.length) || (one.centred != model.centred))
				return 0;

			const compose::Pass p = strip.any() ? compose::cut(one, strip) : one;
			const compose::Triple& whole = there ? p.out : p.in;
			Side side[2];

			if (!sides(p, part, src, dst, adds, work, strip, side))
				return 0;

			/* What lies between the passes is whole lines, and nothing but the transforms. */
			const Side& lies = side[there ? 1 : 0];

			if (((there ? p.store.array : p.load.array) < 0) || (lies.p != between[0].p + c * between[0].image) || (lies.w.n > 0) || (there && lies.adds)
					|| (whole != mid.in) || (p.in[0] != mid.in[0]) || (p.out[0] != mid.in[0]) || (p.in[2] != mid.in[2]) || (p.out[2] != mid.in[2]))
				return 0;

			(there ? first : last).push_back({ AnyLine<1>{ side[0], side[1], (unsigned)P1, (unsigned)n2, { p.scale[0], p.scale[1] }, 0 },
					(size_t)(there ? p.from + p.in[1] : p.to + p.out[1]) });
		}

		/* A plane is stored before the next is loaded: not over what others still need. */
		for (size_t c = 0; c < C * C; c++) {

			const int from = part.passes[which + c / C].load.array, onto = part.passes[which + C + 1 + c % C].store.array;

			if ((from < 0) || (onto < 0) || (from == onto))
				continue;

			const compose::Array &x = part.arrays[(size_t)from], &y = part.arrays[(size_t)onto];

			if ((x.offset < y.offset + y.size()) && (y.offset < x.offset + x.size()))
				return 0;
		}

		/* What the first ones store goes nowhere: so nobody may read it later. */
		for (size_t k = which + 2 * C + 1; k < part.passes.size(); k++) {

			const compose::Place& at = part.passes[k].load;

			if ((at.array < 0) || (at.array != model.store.array))
				continue;

			/* It is what the last ones of these stored there, image by image. */
			bool anew = at.array == part.passes[which + 2 * C].store.array;

			for (size_t c = 0; anew && (c < C); c++) {

				const compose::Place &was = part.passes[which + c].store, &is = part.passes[which + C + 1 + c].store;

				anew = (was.array == is.array) && (was.image == is.image) && !is.adds;
			}

			if (!anew)
				return 0;
		}

		/* All that is one number for a plane goes with the last trip. */
		const cplx made = op.scale;
		const unsigned half = mid.centred ? (unsigned)P2 / 2 : 0;
		const size_t S = P1 * P2;

		op.scale = { 1.f, 0.f };
		const int64_t shape[2] = { (int64_t)P1, (int64_t)P2 }, strides[2] = { (int64_t)P2, 1 };

		over_threads(n0, [&](size_t begin, size_t end) {

			const Lent planes(C * S);

			for (size_t z = begin; z < end; z++) {

				const auto sign = [&](cplx* row, size_t j) {

					if (model.centred && (0 != (j & 1)))
						for (size_t c = 0; c < n2; c++)
							row[c] = cscale(row[c], -1.f);
				};

				for (size_t c = 0; c < C; c++) {

					cplx* const plane = planes.p + c * S;

					for (size_t j = 0; j < first[c].rows; j++) {

						cplx* const row = plane + j * P2;

						first[c].line.load_many((z * P1 + j) * n2, n2, row);
						sign(row, j);
						memset((void*)(row + n2), 0, sizeof(cplx) * (P2 - n2));
					}

					memset((void*)(plane + first[c].rows * P2), 0, sizeof(cplx) * (P1 - first[c].rows) * P2);

					mrlang_cpu_fft_strided_f32(plane, 2, shape, strides, 3, 1, 1., 1);
				}

				for (size_t y = 0; y < P1; y++) {

					const size_t g = (z * P1 + y) * P2;

					if (0 != op.matrices) {

						middle_run(op, planes.p + y * P2, S, (unsigned)C, g + half, 0, (unsigned)P2 - half);
						middle_run(op, planes.p + y * P2, S, (unsigned)C, g, (unsigned)P2 - half, (unsigned)P2);
						continue;
					}

					/* Weights alone: loops over all of the row. */
					op.mix_run(g + half, planes.p + y * P2, S, P2 - half);

					if (0 != half)
						op.mix_run(g, planes.p + y * P2 + P2 - half, S, half);
				}

				for (size_t c = 0; c < C; c++) {

					cplx* const plane = planes.p + c * S;
					AnyLine<1> line = last[c].line;

					line.scale = cmul(cmul(line.scale, first[c].line.scale), made);

					mrlang_cpu_fft_strided_f32(plane, 2, shape, strides, 3, 0, 1., 1);

					for (size_t j = 0; j < last[c].rows; j++) {

						cplx* const row = plane + j * P2;

						sign(row, j);
						line.store_many((z * P1 + j) * n2, n2, row);
					}
				}
			}
		});

		return 2 * C + 1;
	}
#endif

	size_t written(void) const { return (size_t)(plan.outputs * plan.output[0] * plan.output[1] * plan.output[2]); }

#ifdef MRLANG_LINES_LIBRARY
	/* The places of an image that a pass writes and no strip does. */
	void clear(cplx* dst) const
	{
		for (const compose::Part& part : plan.parts)
			for (const compose::Pass& p : part.passes) {

				const compose::Triple& n = plan.output;

				if ((compose::Place::OUTPUT != p.store.array) || p.store.adds || (compose::Pass::PICK != p.kind) || !strip.has(p.table.begin))
					continue;

				if (p.table.all >= p.samples[p.table.begin] * ((p.table.end - p.table.begin > 1) ? p.samples[p.table.begin + 1] : 1)
						* ((p.table.end - p.table.begin > 2) ? p.samples[2] : 1))
					continue;

				cplx* const to = dst + plan.writes + p.store.image * n[0] * n[1] * n[2];

				over_threads((size_t)(p.out[0] * p.out[1]), [&](size_t begin, size_t end) {

					for (size_t r = begin; r < end; r++)
						memset((void*)(to + ((int64_t)r / p.out[1] * n[1] + (int64_t)r % p.out[1]) * n[2]), 0, sizeof(cplx) * (size_t)p.out[2]);
				});
			}
	}

	/* Each thread takes some places of an axis that no pass mixes from the first pass to the
	 * last, all items that go together at once, and keeps them in its cache. */
	bool strips(const cplx* src, cplx* dst, bool keep) const
	{
		compose::Triple counts;

		for (int d = 0; d < 3; d++)
			counts[d] = strip.has(d) ? (strip.of[d] + strip.n[d] - 1) / strip.n[d] : 1;

		const size_t many = (size_t)(counts[0] * counts[1] * counts[2]);
		std::atomic<bool> ok{ true };

		if (!keep)
			clear(dst);

		over_threads(many, [&](size_t begin, size_t end) {

			const Lent work((size_t)held());

			for (size_t k = begin; ok && (k < end); k++) {

				compose::Strip mine = strip;

				mine.whole = mine.whole || holds();

				const compose::Triple at = { (int64_t)k / counts[2] / counts[1], (int64_t)k / counts[2] % counts[1], (int64_t)k % counts[2] };

				for (int d = 0; d < 3; d++) {

					mine.lo[d] = at[d] * strip.n[d];
					mine.n[d] = std::min(strip.n[d], strip.of[d] - mine.lo[d]);
				}

				for (const compose::Group& group : groups)
					if (!run(group, src, dst, keep, work.p, mine))
						ok = false;
			}
		});

		return ok;
	}

	/* Strips whose arrays a core's cache holds for all items, as far as they can be cut; and as
	 * many items as it does hold.  Rows stay whole where another axis can be cut: 48 x 80 x 160
	 * for 8 coils took 15 ms, in pieces of 64 of a row 19 (4 cores). */
	void in_strips(void)
	{
		const int64_t threads = mrlang_max_threads(), fits = MRLANG_STRIP / (int64_t)sizeof(cplx);
		const auto most = [](const std::vector<compose::Group>& groups) {

			int64_t items = 1;

			for (const compose::Group& group : groups)
				items = std::max(items, group.items);

			return items;
		};

		/* Only passes that fold gain from more items at once.  Else a strip is as wide as the
		 * cache allows, so that more of what lies in a row is read in a row. */
		bool folds = false;

		for (const compose::Pass& p : plan.parts[0].passes)
			folds = folds || compose::detail::Maker::picks(p.kind);

		/* Passes that keep nothing between them read and write what the others do: coils of
		 * an image that a cache then holds. */
		const auto size = [](const compose::Triple& n) { return n[0] * n[1] * n[2]; };
		const int64_t kept = (plan.work > 0) ? plan.work : (folds || (plan.parts.size() < 2)) ? 0 : size(plan.input) + size(plan.output);

		if (0 == kept)
			return;

		const int64_t together = folds ? most(compose::groups(plan, (int64_t)plan.parts.size())) : 1;
		const int64_t part = folds ? 4 : 1;
		/* Of such passes all threads end together. */
		const int64_t wanted = ((plan.work > 0) ? 2 : 1) * threads;
		int64_t held = together * kept, many = 1;
		compose::Strip cut;

		for (int d = 0; d < 3; d++) {

			const int64_t of = compose::detail::unmixed(plan, d), least = (2 != d) ? 1 : (plan.work > 0) ? MRLANG_LINES_RUN : 16;

			if ((of <= least) || ((((2 == d) ? 1 : part) * held <= fits) && (many >= wanted)))
				continue;

			const int64_t n = std::max(least, std::min(of * fits / part / held, of * many / wanted) / least * least);

			cut.of[d] = of;
			cut.n[d] = n;
			many *= (of + n - 1) / n;
			held = held / of * n;
		}

		const int64_t one = std::max(cut.held(kept), (int64_t)1);

		if ((many < wanted) || (one > fits))
			return;

		strip = cut;
		groups = compose::groups(plan, folds ? fits / one : 1);
	}

	/* A part whose passes mix all axes, in stages that do not: 3-D volumes, whose lines along the
	 * first axis are one trip through the memory and all else within a plane another.  A thread
	 * takes some places of a stage's axis through all of its passes, as many as its cache holds. */
	bool staged(int64_t which, const cplx* src, cplx* dst, bool keep, cplx* work) const
	{
		const compose::Part& part = plan.parts[(size_t)which];
		const int64_t threads = mrlang_max_threads(), fits = MRLANG_STRIP / (int64_t)sizeof(cplx);

		int64_t held = 1;

		for (const compose::Pass& p : part.passes)
			held = std::max(held, p.in[0] * p.in[1] * p.in[2]);

		const auto wide = [&](int axis, int64_t n) {

			const int64_t least = (2 == axis) ? MRLANG_LINES_RUN : 1;

			return std::max(least, std::min(n * fits / held, n / (2 * threads)) / least * least);
		};

		for (const compose::Stage& stage : compose::stages(part, [&](int axis, int64_t n) { return n >= threads * wide(axis, n); })) {

			if (stage.end - stage.begin < 2) {

				Expanding::mine().begin();

				if (!run(stage.begin, { which, 1 }, src, dst, keep, work))
					return false;

				continue;
			}

			const int64_t n = wide(stage.axis, stage.n);
			std::atomic<bool> ok{ true };

			over_threads((size_t)((stage.n + n - 1) / n), [&](size_t begin, size_t end) {

				for (size_t at = begin; ok && (at < end); at++) {

					compose::Strip mine;

					mine.whole = true;
					mine.of[(size_t)stage.axis] = stage.n;
					mine.lo[(size_t)stage.axis] = (int64_t)at * n;
					mine.n[(size_t)stage.axis] = std::min(n, stage.n - (int64_t)at * n);

					if (!run(stage.begin, stage.end, { which, 1 }, src, dst, keep, work, mine, {}))
						ok = false;
				}
			});

			if (!ok)
				return false;
		}

		return true;
	}

	/* The parts by the images of the output they share. */
	std::vector<std::vector<int64_t>> together(void) const
	{
		std::vector<int64_t> up(plan.parts.size());
		std::map<int64_t, int64_t> by;

		for (size_t k = 0; k < up.size(); k++)
			up[k] = (int64_t)k;

		const auto top = [&](int64_t k) {

			while (up[(size_t)k] != k)
				k = up[(size_t)k];

			return k;
		};

		for (size_t k = 0; k < up.size(); k++)
			for (const compose::Pass& p : plan.parts[k].passes)
				compose::written_by(p, [&](int64_t image) {

					const int64_t to = by.emplace(image, (int64_t)k).first->second;
					const int64_t a = top(to), b = top((int64_t)k);

					up[(size_t)std::max(a, b)] = std::min(a, b);
				});

		std::vector<std::vector<int64_t>> out;
		std::map<int64_t, size_t> at;

		for (size_t k = 0; k < up.size(); k++) {

			const auto found = at.emplace(top((int64_t)k), out.size());

			if (found.second)
				out.emplace_back();

			out[found.first->second].push_back((int64_t)k);
		}

		return out;
	}

	/* Whether two parts write to one image. */
	bool meets(void) const
	{
		std::vector<int64_t> by((size_t)plan.outputs, -1);
		bool some = false;

		for (size_t k = 0; k < plan.parts.size(); k++)
			for (const compose::Pass& p : plan.parts[k].passes)
				compose::written_by(p, [&](int64_t image) {

					int64_t& was = by[(size_t)image];

					some = some || ((was >= 0) && (was != (int64_t)k));
					was = (int64_t)k;
				});

		return some;
	}
#endif

	/* `keep`: the answer is added to what the output holds. */
	int run(const cplx* src, cplx* dst, bool keep) const
	{
		bool ok = true;

#ifdef MRLANG_LINES_LIBRARY
		const size_t parts = plan.parts.size();

		Expanding::runs()++;

		if (strip.any()) {

			if (!keep && plan.clears)
				memset((void*)dst, 0, sizeof(cplx) * written());

			return ran(strips(src, dst, keep));
		}

		/* Small images: a thread takes a part from the first pass to the last. */
		if ((parts > 1) && (groups.size() == parts) && side_by_side(parts, (size_t)plan.work, 1, true)) {

			/* Parts that write to one image, the coils of a plane, are one thread's: so none
			 * needs an image of its own to add up in. */
			if ((own.size() < parts) && (own.size() >= 2 * (size_t)threads_of())) {

				if (!keep)
					memset((void*)dst, 0, sizeof(cplx) * written());

				ok = planes_apart(own.size(), (size_t)plan.work, dst, written(), false, [&](size_t k, cplx* to, cplx* work) {

					bool done = true;

					for (int64_t part : own[k])
						done = done && run(compose::Group{ part, 1 }, src, to, true, work);

					return done;
				});

				return ran(ok);
			}

			const bool sums = meets();

			if (!keep && (sums || plan.clears))
				memset((void*)dst, 0, sizeof(cplx) * written());

			ok = planes_apart(parts, (size_t)plan.work, dst, written(), sums, [&](size_t k, cplx* to, cplx* work) {

				return run(compose::Group{ (int64_t)k, 1 }, src, to, keep || sums, work);
			});

			return ran(ok);
		}

		const Last last;
#else
		Ends* const ends = (!keep && sums()) ? ends_for(written()) : nullptr;
		const Last last = last_of(ends, true, 0);

		asked() = nullptr;	/* what was not taken is not for the next kernel either */
#endif
		if (!keep && plan.clears && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * written(), stream())))
			return 3;

#ifndef MRLANG_LINES_LIBRARY
		if (const int went = in_planes(src, dst, keep, last)) {

			if ((1 == went) && (nullptr != ends))
				ends->done = 1;

			return ran(1 == went);
		}
#endif
		cplx* const work = (cplx*)scratch(0, sizeof(cplx) * (size_t)std::max(held(keep), (int64_t)1));

		if (nullptr == work)
			return 2;

#ifdef MRLANG_LINES_LIBRARY
		if (groups.size() == parts) {

			for (size_t k = 0; k < parts; k++)
				ok = ok && staged((int64_t)k, src, dst, keep, work);

			return ran(ok);
		}
#endif
		for (const compose::Group& group : groups)
			ok = ok && run(group, src, dst, keep, work, {}, (&group == &groups.back()) ? last : Last{});

#ifndef MRLANG_LINES_LIBRARY
		if (ok && (nullptr != ends))
			ends->done = 1;
#endif
		return ran(ok);
	}
};

static bool takes_length(int64_t P, int axis)
{
	Length l;

	return (P < (1 << 15)) && length_of((unsigned)P, &l, 0) && ((2 == axis) ? (0 != row_tile_of((unsigned)P)) : (0 != tile_of((unsigned)P)));
}

static bool takes_group(int64_t P, int64_t count)
{
	return (count <= MRLANG_LINES_MOST) && (shared_of((unsigned)P, (unsigned)count) <= MRLANG_LINES_SHARED);
}

#ifdef MRLANG_LINES_CUBE
static std::array<int64_t, 2> cut(const compose::Triple& n)
{
	Length len[3];
	size_t size[3];
	unsigned P[3];

	for (int d = 0; d < 3; d++) {

		if (!length_of((unsigned)n[d], &len[d]))
			return {};

		size[d] = (size_t)n[d];
		P[d] = (unsigned)n[d];
	}

	const Cube m = cube_of(size, P, len, 1, 0);

	return { m.W, m.S };
}
#else
static constexpr std::array<int64_t, 2> (*cut)(const compose::Triple&) = nullptr;
#endif

} // namespace

/* A processor keeps the passes of a table and of a transform apart: both go over strips in a
 * thread's cache, and what lies between them stays there. */
#ifdef MRLANG_LINES_LIBRARY
#define MRLANG_ANY_TABLES false
#else
#define MRLANG_ANY_TABLES true
#endif

/* The passes of a product of `count` factors (compose.h), or null: `found` says how many
 * parts, passes, entries of working memory, launches on a card and bytes read and written;
 * `why` why there are none. */
extern "C" void* mrlang_lines_any(const compose::Factor* factors, int64_t count, int64_t* found, const char** why)
{
	std::unique_ptr<Any> any(new (std::nothrow) Any{ { factors, factors + count } });

	if (!any)
		return nullptr;

	any->plan = compose::plan(factors, count, { MRLANG_ANY_MOST, MRLANG_LISTED, takes_length, takes_group, cut, !MRLANG_ANY_TABLES, !MRLANG_ANY_TABLES, MRLANG_ANY_TABLES, !MRLANG_ANY_TABLES });
	*why = any->plan.why;

	if (!any->plan.good)
		return nullptr;

	found[0] = (int64_t)any->plan.parts.size();
	found[1] = 0;

#ifdef MRLANG_LINES_LIBRARY
	/* Coils that fold one after the other at each place, where that takes no memory. */
	const int64_t together = (0 == any->plan.work) ? (int64_t)any->plan.parts.size() : 1;
#else
	/* As many as fill a launch, as for a stack of flat images. */
	const int64_t together = std::max((int64_t)1, (int64_t)(MRLANG_LINES_TOGETHER / (size_t)std::max(any->plan.work, (int64_t)1)));
#endif
	any->groups = compose::groups(any->plan, std::min(together, (int64_t)(1 << 15)));
	any->planes = compose::planes(any->plan);
#ifdef MRLANG_LINES_LIBRARY
	any->in_strips();
	any->own = any->together();
#endif
	found[2] = any->held() * (any->strip.any() ? threads_of() : 1);
#ifndef MRLANG_LINES_LIBRARY
	if (const int64_t room = any->flat_room())
		found[2] = room;
#endif
	found[3] = 0;
	found[4] = compose::moved(any->plan);

	for (const compose::Group& group : any->groups)
		found[3] += (int64_t)any->plan.parts[(size_t)group.first].passes.size();

	for (const compose::Part& part : any->plan.parts)
		found[1] += (int64_t)part.passes.size();

	return any.release();
}

extern "C" int mrlang_lines_any_run(const void* any, const void* src, void* dst, int adds)
{
	return static_cast<const Any*>(any)->run((const cplx*)src, (cplx*)dst, 0 != adds);
}

/* For the runs from now on: the numbers of `Factor::RAMP`, three a row, the arrays that were
 * numbered (`MRLANG_ANY_GIVEN`), and whether they may write over their input. */
extern "C" void mrlang_lines_any_given(void* any, const double* numbers, int64_t rows, const void* const* arrays, int64_t count, int spends)
{
	Any& a = *static_cast<Any*>(any);

	a.numbers.assign(numbers, numbers + 3 * rows);
	a.given.assign((const char* const*)arrays, (const char* const*)arrays + count);
	a.spends = 0 != spends;
}

/* Likewise where the images lie that are read, written and kept (`Any::from`), one address each or
 * none at all, and where the sums of pairs go.  0: the passes keep something else. */
extern "C" int mrlang_lines_any_images(void* any, void* const* from, void* const* onto, void* const* hold, int64_t kept, double* found)
{
	Any& a = *static_cast<Any*>(any);
	const auto all = [](void* const* at, int64_t n) { return (nullptr == at) ? std::vector<cplx*>() : std::vector<cplx*>((cplx* const*)at, (cplx* const*)at + n); };

	a.from = all(from, a.plan.inputs);
	a.onto = all(onto, a.plan.outputs);
	a.hold = (!a.plan.parts.empty() && a.plan.parts[0].arrays.empty()) ? std::vector<cplx*>() : all(hold, kept);
	a.found = found;
	return a.hold.empty() || a.holds();
}

extern "C" void mrlang_lines_any_drop(void* any) { delete static_cast<Any*>(any); }

#endif
