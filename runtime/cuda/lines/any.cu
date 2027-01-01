/* Any product as passes (any.cuh): the entries, and what a processor does with a run. */
#include "any.cuh"
#include "pair.cuh"
#include "called.cuh"
#include "expand.cuh"
#include "finished.cuh"
#include "registers.cuh"
#include "../../common/cut.h"

#include <atomic>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <optional>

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
MRLANG_KINDS(finished, mrlang_lines::AnyFinishing<0>)
MRLANG_KINDS(finished, mrlang_lines::AnyFinishing<1>)
MRLANG_KINDS(finished, mrlang_lines::AnyFinished<0>)
MRLANG_KINDS(finished, mrlang_lines::AnyFinished<1>)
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

static compose::Limits limits_of(void);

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
	if (kind >= compose::REAL_FIRST) {	/* of the first images of a group alone */

		const bool has = (ptrdiff_t)w < 0;

		kind = !has ? (unsigned)compose::AS_IT_IS : (compose::REAL_FIRST == kind) ? (unsigned)compose::REAL_PART : kind - compose::COMPLEX_FIRST;
		w = reinterpret_cast<const char*>(first_of(w));
	}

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

			const size_t f = c + begin, half = (m.P + 1) / 2;	/* `f` + `start`: its frequency */

			if (f + m.start < half)
				end = std::min(n, half - m.start - c);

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

/* The weights of a list and a number `h` over a run of a row, on the way from `v` to `to`,
 * which may be `v`. */
static void weigh(const List& l, unsigned image, unsigned a, unsigned b, unsigned c, const cplx* v, cplx* to, size_t n, float h = 1.f)
{
	const Listed* const all[] = { &l.f0, &l.f1, &l.f2, &l.f3 };

	for (unsigned k = 0; k < l.n; k++) {

		const Listed& f = *all[k];

		if (compose::AS_IT_IS == f.kind)
			continue;

		put_on<false>(f, image, a, b, c, v, to, n, h);
		v = to;
		h = 1.f;
	}

	if (1.f != h) {

		const float* const from = reinterpret_cast<const float*>(v);
		float* const y = reinterpret_cast<float*>(to);

		MRLANG_LANES
		for (size_t i = 0; i < 2 * n; i++)
			y[i] = from[i] * h;

		return;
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
static Kept kept(const Side& s, unsigned a, unsigned b, unsigned c, size_t n)
{
	Kept k = { a, b, c, 0, n };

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
	load_at((unsigned)(g / d2 / d1), (unsigned)(g / d2 % d1), (unsigned)(g % d2), n, v, 1.f);
}

template <int AX>
void AnyLine<AX>::store_many(size_t g, size_t n, const cplx* v) const
{
	store_at((unsigned)(g / d2 / d1), (unsigned)(g / d2 % d1), (unsigned)(g % d2), n, v, 1.f);
}

template <int AX>
void AnyLine<AX>::load_at(unsigned a, unsigned b, unsigned c, size_t n, cplx* v, float h) const
{
	const Kept k = kept<AX>(in, a, b, c, n);

	if (k.n != n)
		memset((void*)v, 0, sizeof(cplx) * n);

	if (0 == k.n)
		return;

	const cplx* from = in.p + in.at(k.a, k.b, k.c);

	if (0 != in.row.many) {

		rowed_sum(in.row, from, v + k.before, k.n);
		from = v + k.before;
	}

	weigh(in.w, 0, k.a, k.b, k.c, from, v + k.before, k.n, h);
}

template <int AX>
void AnyLine<AX>::store_at(unsigned a, unsigned b, unsigned c, size_t n, const cplx* v, float h) const
{
	const cplx scale = cscale(this->scale, h);
	const Kept k = kept<AX>(out, a, b, c, n);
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

/* The images `S` apart times a number each, alike for a run of places, into `to`: the products with
 * their real and with their imaginary parts are sums of real numbers, and the two come together
 * once at the end.  A complex product for each image shuffled the parts of every value. */
static void alike_times(const std::vector<cplx>& by, const cplx* v, size_t S, cplx* to, size_t n)
{
	constexpr size_t R = 2 * MRLANG_LINES_RUN;
	const bool turns = std::any_of(by.begin(), by.end(), [](cplx e) { return 0.f != e.y; });

	for (size_t at = 0; at < n; at += R / 2) {

		const size_t some = 2 * std::min(n - at, R / 2);
		float re[R], im[R];

		memset(re, 0, sizeof(re));
		memset(im, 0, sizeof(im));

		for (size_t j = 0; j < by.size(); j += 4) {

			const size_t last = by.size() - 1;
			const auto image = [&](size_t c) { return reinterpret_cast<const float*>(v + std::min(j + c, last) * S + at); };
			const auto entry = [&](size_t c) { return (j + c <= last) ? by[j + c] : czero(); };
			const float *const x0 = image(0), *const x1 = image(1), *const x2 = image(2), *const x3 = image(3);
			const cplx e0 = entry(0), e1 = entry(1), e2 = entry(2), e3 = entry(3);

			MRLANG_APART
			for (size_t i = 0; i < some; i++)
				re[i] += e0.x * x0[i] + e1.x * x1[i] + e2.x * x2[i] + e3.x * x3[i];

			if (!turns)
				continue;

			MRLANG_APART
			for (size_t i = 0; i < some; i++)
				im[i] += e0.y * x0[i] + e1.y * x1[i] + e2.y * x2[i] + e3.y * x3[i];
		}

		float* const y = reinterpret_cast<float*>(to + at);

		MRLANG_APART
		for (size_t i = 0; i < some; i += 2) {

			y[i] = re[i] - im[i + 1];
			y[i + 1] = re[i + 1] + im[i];
		}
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

	if ((0 == s) && (0 == m.packed)) {

		std::vector<cplx> by(count);

		for (unsigned j = 0; j < count; j++)
			by[j] = weighed(cplx{ 1.f, 0.f }, from + (ptrdiff_t)i * m.row + (ptrdiff_t)j * m.column, 0, m.kind);

		alike_times(by, v, S, to, n);
		return;
	}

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

#ifdef MRLANG_SHUFFLES
/* C images `S` apart times the Hermitian matrices of which one triangle is kept, `row` bytes from
 * an entry to the next: all rows in one trip.  Each image is read once and not C times, and an
 * entry once for the two places it has.  1.5 to 2 times as fast as a row at a time for 2 to 8. */
template <bool ADDS, size_t... C>
static size_t square_times(const char* m, ptrdiff_t row, bool conj, const cplx* v, size_t S, cplx* to, size_t D, size_t n, std::index_sequence<C...> of)
{
	constexpr size_t W = Turned::W;
	constexpr std::make_index_sequence<W> lanes{};
	const Register::all signs = Turned::signs(lanes) * (conj ? -1.f : 1.f);
	size_t i = 0;

	for (; i + W / 2 <= n; i += W / 2) {

		const Register::all x[] = { Register::of((const float*)(v + C * S + i))... };
		const Register::all turned[] = { Turned::swap(x[C], lanes)... };
		Register::all re[] = { (void(C), Register::all{})... }, im[] = { (void(C), Register::all{})... };

		const auto entry = [&](auto lo, auto hi) __attribute__((always_inline)) {

			constexpr size_t L = decltype(lo)::value, H = decltype(hi)::value;

			if constexpr (L <= H) {

				const Register::all e = Register::of((const float*)(m + (ptrdiff_t)(L + H * (H + 1) / 2) * row) + 2 * i);
				const Register::all a = Turned::real(e, lanes), b = Turned::imag(e, lanes);

				re[L] += a * x[H];
				im[L] += b * turned[H];

				if constexpr (L < H) {

					re[H] += a * x[L];
					im[H] -= b * turned[L];
				}
			}
		};
		const auto column = [&](auto hi) __attribute__((always_inline)) { (entry(std::integral_constant<size_t, C>{}, hi), ...); };
		const auto store = [&](size_t c) __attribute__((always_inline)) {

			float* const y = (float*)(to + c * D + i);
			const Register::all sum = re[c] + im[c] * signs;

			Register::to(y, ADDS ? Register::of(y) + sum : sum);
		};

		(column(std::integral_constant<size_t, C>{}), ...);
		(store(C), ...);
	}

	(void)of;
	return i;
}
#endif

/* All rows of the matrices of a run of places times the images, `S` apart, into `to`, `D` apart.  */
static void rows_times(const Table& m, unsigned rows, unsigned count, size_t k, const cplx* v, size_t S, cplx* to, size_t D, size_t n)
{
	size_t done = 0;

#ifdef MRLANG_SHUFFLES
	if ((Table::NOWHERE != k) && (0 != m.packed) && (rows == count) && (1 == m.along()) && (compose::COMPLEX == m.kind / 2 * 2)) {

		const char* const from = m.p + (ptrdiff_t)k * (ptrdiff_t)compose::bytes_of(m.kind);
		const auto all = [&](auto of) { return square_times<false>(from, m.row, 0 != m.kind % 2, v, S, to, D, n, of); };

		switch (count) {
		case 2: done = all(std::make_index_sequence<2>{}); break;
		case 3: done = all(std::make_index_sequence<3>{}); break;
		case 4: done = all(std::make_index_sequence<4>{}); break;
		case 5: done = all(std::make_index_sequence<5>{}); break;
		case 6: done = all(std::make_index_sequence<6>{}); break;
		case 7: done = all(std::make_index_sequence<7>{}); break;
		case 8: done = all(std::make_index_sequence<8>{}); break;
		default: break;
		}
	}
#endif
	for (unsigned i = 0; (done < n) && (i < rows); i++)
		row_times(m, i, count, (Table::NOWHERE == k) ? k : k + done, v + done, S, to + i * D + done, n - done);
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

/* So many images may begin at the same place of a page, as those of 192^2 do, and stay in the
 * first cache together: it has 8 ways or more. */
#define MRLANG_LINES_WAYS 8

/* The images `F` apart in `from` with the weights ahead of a matrix, in one trip into `v`, `S`
 * apart, which may be `from`.  A few without weights are read where they lie: `v` and `S`
 * become theirs. */
template <class M>
static const cplx* ahead_of_matrix(const AcrossOf<M>& op, const cplx* from, size_t F, cplx* v, size_t* S, unsigned a, unsigned b, unsigned c, size_t n)
{
	const Listed* const all[] = { &op.before.f0, &op.before.f1, &op.before.f2, &op.before.f3 };

	if ((op.matrices > 0) && (op.count < MRLANG_LINES_WAYS) && std::all_of(all, all + op.before.n, [](const Listed* f) { return compose::AS_IT_IS == f->kind; })) {

		*S = F;
		return from;
	}

	for (unsigned j = 0; j < op.count; j++)
		weigh(op.before, j, a, b, c, from + j * F, v + j * *S, n);

	return v;
}

/* Up to MRLANG_LINES_RUN neighbours: the images `F` apart in `from`, `S` apart in `room`, which
 * is written over and may be `from`, and `D` apart in `to`. */
template <>
void AcrossOf<Table>::run(const cplx* from, size_t F, cplx* room, size_t S, cplx* to, size_t D, unsigned a, unsigned b, unsigned c, size_t n) const
{
	const cplx* const v = ahead_of_matrix(*this, from, F, room, &S, a, b, c, n);

	if (0 == matrices) {

		for (unsigned j = 0; j < count; j++) {

			weigh(middle, j, a, b, c, room + j * S, n);
			weigh(behind, j, a, b, c, room + j * S, n);

			if (to + j * D != v + j * S)
				memmove((void*)(to + j * D), v + j * S, sizeof(cplx) * n);
		}

		return;
	}

	const unsigned many = (1 == matrices) ? rows : count;
	cplx some[MRLANG_ANY_MOST * MRLANG_LINES_RUN];
	Working<cplx> more((many > MRLANG_ANY_MOST) ? (size_t)many * MRLANG_LINES_RUN : 0);
	cplx* const made = more.empty() ? some : more.data();
	cplx s[MRLANG_LINES_RUN];

	if (1 == matrices) {

		for (size_t from = 0, some; from < n; from += some) {

			const size_t k = there.at(a, b, (unsigned)(c + from));

			some = together(there, k, a, b, (unsigned)(c + from), n - from);

			rows_times(there, rows, count, k, v + from, S, made + from, MRLANG_LINES_RUN, some);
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
void AcrossOf<Blended>::run(const cplx* from, size_t F, cplx* room, size_t S, cplx* to, size_t D, unsigned a, unsigned b, unsigned c, size_t n) const
{
	const size_t R = MRLANG_LINES_RUN;
	const bool pair = 2 == matrices;
	const unsigned many = pair ? count : rows;
	Working<cplx> some(pair ? rows * R : 0);

	const cplx* const v = ahead_of_matrix(*this, from, F, room, &S, a, b, c, n);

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

	run(row, S, row, S, row, S, a, b, c, n);

	if ((1.f == scale.x) && (0.f == scale.y))
		return;

	for (unsigned j = 0; j < count; j++)
		for (size_t i = 0; i < n; i++)
			row[j * S + i] = cmul(row[j * S + i], scale);
}

template <class M>
void AcrossOf<M>::mix(size_t g, cplx* v) const { mix_run(g, v, 1, 1); }

__attribute__((always_inline)) inline void ask(const void* from, size_t bytes)
{
	const uintptr_t end = (uintptr_t)from + bytes;

	for (uintptr_t at = (uintptr_t)from / 64 * 64; at < end; at += 64)
		__builtin_prefetch((const void*)at, 0, 3);
}

template <class M>
static bool each(const AnyEachOf<M>& op, const size_t* n)
{
	over_threads(n[0] * n[1], [&](size_t begin, size_t end) {

		const unsigned made = (1 == op.op.matrices) ? op.op.rows : op.op.count;
		const size_t R = MRLANG_LINES_RUN;
		Working<cplx> v(R * op.op.count), w(R * made);

		for (size_t r = begin; r < end; r++)
			for (size_t c = 0; c < n[2]; c += R) {

				const unsigned a = (unsigned)(r / n[1]), b = (unsigned)(r % n[1]);
				const size_t some = std::min(R, n[2] - c);
				const cplx* const from = op.in.p + op.in.at(a, b, (unsigned)c);
				cplx* const to = op.out.p + op.out.at(a, b, (unsigned)c);

				/* Many images, a little of each: a processor does not read ahead for so many by
				 * itself.  The next run of each is asked for in time. */
				if (op.op.count >= MRLANG_LINES_WAYS)
					for (unsigned j = 0; j < op.op.count; j++)
						ask(from + j * op.in.image + R, sizeof(cplx) * R);

				op.op.run(from, op.in.image, v.data(), R, w.data(), R, a, b, (unsigned)c, some);

				for (unsigned j = 0; j < made; j++)
					write(to + j * op.out.image, w.data() + j * R, op.op.scale, (0 != op.out.adds) || ((0 == op.out.image) && (j > 0)), some);
			}
	});

	return true;
}

/* Zeros in `items` images, `out.image` apart. */
static void zero(const AnyZero& op, const size_t* n, size_t items)
{
	const size_t rows = n[0] * n[1];

	over_threads(rows * items, [&](size_t begin, size_t end) {

		for (size_t k = begin; k < end; k++) {

			const size_t r = k % rows;

			memset((void*)(op.out.p + op.out.at((unsigned)(r / n[1]), (unsigned)(r % n[1]), 0) + k / rows * op.out.image), 0, sizeof(cplx) * n[2]);
		}
	});
}

/* Neighbours that a thread folds together: short enough for the samples of a place to stay in
 * the first cache, and long rows are read ahead better than pieces of 64 of them. */
#define MRLANG_FOLD_RUN 256

/* The rows that fall on each other lie pages apart, where a processor does not read ahead by
 * itself: those of so many samples on are asked for in time (measured in fold.cuh).  Written
 * into its caller: GCC drops the call of a function that only asks. */
#define MRLANG_FOLD_AHEAD 8

/* Pieces of an image that coils which fold add to one after the other (`folds_in_turn`). */
#define MRLANG_FOLD_TURNS 64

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

/* y = x w h, or added to y, with a number for all neighbours. */
template <unsigned KIND, bool ADDS>
void times_all(const cplx* x, const char* w, size_t s, cplx* y, size_t n, cplx h)
{
	const auto loop = [&](auto at) {

		MRLANG_APART
		for (size_t i = 0; i < n; i++) {

			const cplx v = cmul(weighed(x[i], w, at(i), KIND), h);

			y[i] = ADDS ? cadd(y[i], v) : v;
		}
	};

	if (1 == s)
		loop([](size_t i) { return i; });
	else
		loop([s](size_t i) { return i * s; });
}

template <bool ADDS>
static void times_all(const cplx* x, const char* w, size_t s, unsigned kind, cplx* y, size_t n, cplx h)
{
	switch (kind) {
	case 0: times_all<0, ADDS>(x, w, s, y, n, h); return;
	case 1: times_all<1, ADDS>(x, w, s, y, n, h); return;
	case 2: times_all<2, ADDS>(x, w, s, y, n, h); return;
	case 3: times_all<3, ADDS>(x, w, s, y, n, h); return;
	case 4: times_all<4, ADDS>(x, w, s, y, n, h); return;
	default: times_all<5, ADDS>(x, w, s, y, n, h);
	}
}

/* `x` with the weights of a list written to `y`, or added to it, in as few loops as there are
 * weights that differ along the row: those that do not are one number, which goes with the last. */
template <bool ADDS>
static void weighed_to(const List& l, unsigned item, unsigned a, unsigned b, unsigned c, const cplx* x, cplx* y, size_t n, cplx h = { 1.f, 0.f })
{
	const Listed* const all[] = { &l.f0, &l.f1, &l.f2, &l.f3 };
	const auto of = [&](const Listed& f) { return f.w + (ptrdiff_t)item * f.step + (ptrdiff_t)compose::bytes_of(f.kind) * (ptrdiff_t)f.at(a, b, c); };
	const Listed* some[4];
	unsigned many = 0;
	bool in_order = false;	/* a real part of a product is not the product of real parts */
	cplx t[MRLANG_FOLD_RUN];

	for (unsigned k = 0; k < l.n; k++) {

		in_order = in_order || (compose::REAL_PART == all[k]->kind);

		if (compose::PHASES == all[k]->kind) {	/* made on the way */

			weigh(l, item, a, b, c, x, t, n);
			times_all<7, ADDS>(t, nullptr, 0, y, n, h);
			return;
		}
	}

	for (unsigned k = 0; k < l.n; k++) {

		if (compose::AS_IT_IS == all[k]->kind)
			continue;

		if ((0 == all[k]->s2) && !in_order)
			h = weighed(h, of(*all[k]), 0, all[k]->kind);
		else
			some[many++] = all[k];
	}

	const bool plain = (1.f == h.x) && (0.f == h.y);

	if (0 == many) {

		if (plain && !ADDS)
			memmove((void*)y, x, sizeof(cplx) * n);
		else if (plain)
			times<7, ADDS>(x, nullptr, 0, y, n, 1.f);
		else
			times_all<7, ADDS>(x, nullptr, 0, y, n, h);

		return;
	}

	for (unsigned k = 0; k + 1 < many; k++) {

		times<false>(x, of(*some[k]), some[k]->s2, some[k]->kind, t, n);
		x = t;
	}

	const Listed& last = *some[many - 1];

	if (plain) {

		times<ADDS>(x, of(last), last.s2, last.kind, y, n);

	} else if ((last.kind < 6) && (0 != last.s2)) {

		times_all<ADDS>(x, of(last), last.s2, last.kind, y, n, h);

	} else {

		times<false>(x, of(last), last.s2, last.kind, t, n);
		times_all<7, ADDS>(t, nullptr, 0, y, n, h);
	}
}

/* The sum of M neighbours' runs, each with a weight for every place, in one loop: the sum stays in
 * a register, where one loop for each reads and writes it M times. */
template <unsigned KIND, unsigned M, bool ADDS>
static void sum_of(const cplx* const* x, const char* const* w, cplx* y, size_t n)
{
	const cplx *x0 = x[0], *x1 = x[1], *x2 = x[(M > 2) ? 2 : 0], *x3 = x[(M > 3) ? 3 : 0];
	const char *w0 = w[0], *w1 = w[1], *w2 = w[(M > 2) ? 2 : 0], *w3 = w[(M > 3) ? 3 : 0];

	MRLANG_APART
	for (size_t i = 0; i < n; i++) {

		cplx v = cadd(weighed(x0[i], w0, i, KIND), weighed(x1[i], w1, i, KIND));

		if constexpr (M > 2)
			v = cadd(v, weighed(x2[i], w2, i, KIND));

		if constexpr (M > 3)
			v = cadd(v, weighed(x3[i], w3, i, KIND));

		y[i] = ADDS ? cadd(y[i], v) : v;
	}
}

template <unsigned M, bool ADDS>
static bool sum_of(unsigned kind, const cplx* const* x, const char* const* w, cplx* y, size_t n)
{
	switch (kind) {
	case 0: sum_of<0, M, ADDS>(x, w, y, n); return true;
	case 1: sum_of<1, M, ADDS>(x, w, y, n); return true;
	case 4: sum_of<4, M, ADDS>(x, w, y, n); return true;
	case 5: sum_of<5, M, ADDS>(x, w, y, n); return true;
	default: return false;
	}
}

/* What a thread folds with: the samples of a place, before and after. */
struct FoldRoom {

	Working<cplx> in, out;
	std::vector<std::array<unsigned, 3>> at;
	std::vector<const cplx*> from;

	FoldRoom(const AnyFold& f, size_t most) : in((RISE != f.way) ? most * MRLANG_FOLD_RUN : 0), out((FALL != f.way) ? most * MRLANG_FOLD_RUN : 0), at(most), from(most) {}
};

/* `some` neighbours, `p` the first of them. */
static void fold_run(const AnyFold& f, const Fallen& p, size_t some, FoldRoom& room)
{
	const size_t R = MRLANG_FOLD_RUN;
	const bool falls = RISE != f.way, rises = FALL != f.way;
	auto &in = room.in, &out = room.out;
	auto& at = room.at;
	auto& from = room.from;
	cplx v[MRLANG_FOLD_RUN];

	const size_t place = (FALL == f.way) ? f.out.at(p.i, p.j, p.k) : f.in.at(p.i, p.j, p.k);

	for (int m = 0; m < p.n; m++)
		p.sample(f, m, at[m][0], at[m][1], at[m][2]);

	const auto ahead = [&](const List& l, unsigned item, int m) __attribute__((always_inline)) {

		const int next = m + MRLANG_FOLD_AHEAD, then = next % p.n;

		item += (unsigned)(next / p.n);

		if (item < f.items)
			ask(l, item, at[then][0], at[then][1], at[then][2], some);
	};

	const bool one = (1.f == f.scale.x) && (0.f == f.scale.y);

	for (unsigned item = 0; item < f.items; item++) {

		const cplx* sum = v;

		if (falls) {

			for (int m = 0; ((0 == item) || (0 != f.in.image)) && (m < p.n); m++) {

				const auto [a, b, c] = at[m];

				from[m] = f.in.p + f.in.at(a, b, c) + item * f.in.image;

				if (f.in.w.n > 0) {	/* once for all items */

					weighed_to<false>(f.in.w, 0, a, b, c, from[m], in.data() + m * R, some);
					from[m] = in.data() + m * R;
				}
			}

			/* The sum is made where it goes, if nothing else is there or comes after. */
			const bool there = !rises && !f.summed(item) && (0 == f.middle.n) && one;
			cplx* const to = there ? f.out.p + place + item * f.out.image : v;

			if (0 == p.n)
				memset((void*)to, 0, sizeof(cplx) * some);

			int first = 0;

			/* Four or fewer together, where each has one weight and it goes along the row. */
			if ((1 == f.there.n) && (1 == f.there.f0.s2)) {

				const Listed& l = f.there.f0;

				while (p.n - first > 1) {

					const int together = std::min(p.n - first, 4);
					const char* w[4];

					for (int m = 0; m < together; m++) {

						const auto [a, b, c] = at[first + m];

						ahead(f.there, item, first + m);
						w[m] = l.w + (ptrdiff_t)item * l.step + (ptrdiff_t)compose::bytes_of(l.kind) * (ptrdiff_t)l.at(a, b, c);
					}

					const auto sum = [&](auto adds) {

						constexpr bool ADDS = decltype(adds)::value;
						const cplx* const* const x = from.data() + first;

						return (4 == together) ? sum_of<4, ADDS>(l.kind, x, w, to, some) : (3 == together) ? sum_of<3, ADDS>(l.kind, x, w, to, some)
							: sum_of<2, ADDS>(l.kind, x, w, to, some);
					};

					if (!((0 == first) ? sum(std::false_type{}) : sum(std::true_type{})))
						break;

					first += together;
				}
			}

			for (int m = first; m < p.n; m++) {

				ahead(f.there, item, m);

				if (0 == m)
					weighed_to<false>(f.there, item, at[m][0], at[m][1], at[m][2], from[m], to, some);
				else
					weighed_to<true>(f.there, item, at[m][0], at[m][1], at[m][2], from[m], to, some);
			}

			if (there)
				continue;

			weigh(f.middle, item, p.i, p.j, p.k, v, some);

		} else {

			sum = f.in.p + place + item * f.in.image;

			if (f.middle.n > 0) {

				weighed_to<false>(f.middle, item, p.i, p.j, p.k, sum, v, some);
				sum = v;
			}
		}

		if (!rises) {

			write(f.out.p + place + item * f.out.image, v, f.scale, f.summed(item), some);
			continue;
		}

		/* Straight to where they go, as nothing else is added there or weighs them. */
		if (((0 != f.out.image) || (1 == f.items)) && (0 == f.out.w.n)) {

			for (int m = 0; m < p.n; m++) {

				const auto [a, b, c] = at[m];
				cplx* const to = f.out.p + f.out.at(a, b, c) + item * f.out.image;

				if (!falls)
					ahead(f.back, item, m);

				if (f.summed(item))
					weighed_to<true>(f.back, item, a, b, c, sum, to, some, f.scale);
				else
					weighed_to<false>(f.back, item, a, b, c, sum, to, some, f.scale);
			}

			continue;
		}

		if ((0 == item) || (0 != f.out.image))
			memset((void*)out.data(), 0, sizeof(cplx) * p.n * R);

		for (int m = 0; m < p.n; m++) {

			if (!falls)
				ahead(f.back, item, m);

			weighed_to<true>(f.back, item, at[m][0], at[m][1], at[m][2], sum, out.data() + m * R, some);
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

/* `count` places of the short grid, what lies behind the table's axes in runs; none has
 * more than `most` samples. */
static bool fold(const AnyFold& f, size_t count, size_t most)
{
	const size_t R = MRLANG_FOLD_RUN;
	const size_t row = f.rest.n2.n, rows = f.each.n / row;

	/* Rows in front of the table's axes go one after the other, as they lie. */
	const bool front = rows > f.rest.n1.n;
	const size_t outer = front ? rows : 1, inner = front ? 1 : rows;

	const auto some_places = [&](size_t begin, size_t end) {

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

		FoldRoom room(f, most);

		for (size_t k = begin; k < end; k++)
			for (size_t l = 0; l < inner; l++)
				for (size_t from = 0; from < row; from += R) {

					const size_t some = std::min(R, row - from);

					fold_run(f, Fallen(f, (front ? k % count : k) * f.each.n + (front ? k / count : l) * row + from), some, room);
				}
	};

	if (nullptr == my_turn.turns) {

		over_threads(outer * count, some_places);
		return true;
	}

	/* This thread's coil adds to the image some places after the one before it. */
	const size_t all = outer * count;

	for (size_t g = 0; g < MRLANG_FOLD_TURNS; g++) {

		if (!my_turn.wait())
			return false;

		some_places(all * g / MRLANG_FOLD_TURNS, all * (g + 1) / MRLANG_FOLD_TURNS);
		my_turn.done();
	}

	return true;
}

#else

static void zero(const AnyZero& op, const size_t* n, size_t items) { pass_each(n[0] * n[1] * n[2] * items, op, stream()); }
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
	unsigned sets = 1;	/* `Twice` */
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

/* Weights that are told with every run (`compose::TOLD`). */
static bool told(const std::vector<const char*>& kept, const char** data)
{
#ifdef MRLANG_LINES_LIBRARY
	const std::vector<const char*>& given = arrays_here() ? *arrays_here() : kept;
#else
	const std::vector<const char*>& given = kept;
#endif
	const uint64_t at = (uint64_t)*data, which = at >> compose::TOLD;

	if (which > given.size())
		return false;

	if (which > 0)
		*data = given[which - 1] + (at & (((uint64_t)1 << compose::TOLD) - 1));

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
			compose::Weight w = one;

			if (!told(given, &w.data))
				return false;

			*all[l->n++] = expanded(w, box, (size_t)images);
			continue;
#else
			if (one.half < 0)
				return false;

			continue;	/* `Any::halved` */
#endif
		}

		if (compose::PHASES != one.number) {

			const char* data = one.data;

			if (!told(given, &data))
				return false;

			if (0 != one.first) {	/* of the first images alone */
#ifdef MRLANG_LINES_LIBRARY
				*all[l->n++] = Listed{ counted(data, one.first), (ptrdiff_t)1 << compose::COUNTED, (unsigned)one.s[0], (unsigned)one.s[1], (unsigned)one.s[2],
					compose::first_kind(one.number) };
				continue;
#else
				return false;
#endif
			}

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
/* What a thread holds of a strip, in bytes: half of the cache that is a core's own. */
static int64_t strip_bytes(void) { return mrlang::core_cache() / 2; }

/* Of a plane, which the library reads more often than a strip is read: twice that cache. */
static int64_t flat_bytes(void) { return 2 * mrlang::core_cache(); }

/* Of volumes, there and back by two calls of the library: two and a half of these caches for one.
 * With few threads more, as long as all of them together stay within what may be held beside
 * the images (a bound of the memory, not of the speed): 64 x 128 x 128 for 8 coils takes 15.0 ms
 * with a volume for each of 4 threads (32 MiB), 21.1 with one for all (2 MiB of cache a core). */
#define MRLANG_BOXES (32 << 20)
static size_t box_bytes(void) { return (size_t)(mrlang::core_cache() / 2 * 5); }

static int64_t threads_of(void) { return mrlang_max_threads(); }
#else
static int64_t threads_of(void) { return 1; }
#endif

#ifdef MRLANG_LINES_LIBRARY
/* Rows of weights that are asked for before they are read. */
#define MRLANG_ROWS_AHEAD 4

/* A transform along an axis of an array that a cache holds, where the values lie: no line is
 * gathered, and all of them are one call.  `rows` times P rows. */
template <int AX>
static bool where_it_lies(const AnyLine<AX>& op, const Geom& m, unsigned P, size_t rows, bool forward)
{
	const Side &in = op.in, &out = op.out;
	const unsigned na = (0 == AX) ? P : (unsigned)rows, nb = (0 == AX) ? (unsigned)rows : P;
	const int64_t shape[3] = { (int64_t)na, (int64_t)nb, (int64_t)m.nx }, strides[3] = { (int64_t)((size_t)out.e1 * out.e2), (int64_t)out.e2, 1 };
	const auto sign = [&](unsigned a, unsigned b) { return (m.centred && (0 != (((0 == AX) ? a : b) & 1))) ? -1.f : 1.f; };

	for (unsigned a = 0; a < na; a++)
		for (unsigned b = 0; b < nb; b++) {

			/* Maps come from far behind this cache, and a processor reads no further ahead than
			 * to the end of a page. */
			if (const unsigned then = a * nb + b + MRLANG_ROWS_AHEAD; then < na * nb)
				ask(in.w, 0, then / nb, then % nb, 0, m.nx);

			weigh(in.w, 0, a, b, 0, in.p + in.at(a, b, 0), out.p + out.at(a, b, 0), m.nx, sign(a, b));
		}

	mrlang_cpu_fft_strided_f32(out.p, 3, shape, strides, (0 == AX) ? 1 : 2, forward ? 1 : 0, 1., 1);

	for (unsigned a = 0; a < na; a++)
		for (unsigned b = 0; b < nb; b++) {

			cplx* const row = out.p + out.at(a, b, 0);

			weigh(out.w, 0, a, b, 0, row, row, m.nx, sign(a, b) * op.scale.x);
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
	/* Where a row is written over the one that is read, it can only be made there if every value
	 * is read before it is written: a row that is narrower, or a sum of several, is not. */
	const Side& in = op.in;
	const bool alike = (0 == in.from) && (in.n == P) && (0 == in.row.many) && (in.e1 == out.e1) && (in.e2 == out.e2);
	const bool there = ((in.p != out.p) || alike) && (0 == out.adds) && (0 == out.w.n) && (0 == out.row.many)
			&& (0 == out.from) && (out.n == P) && (out.e2 == P);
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
	/* How threads or blocks go through the passes, none of which changes the answer: by the rules
	 * below, or one of them that was asked for by its name (`way_of`). */
	enum Way { RULES, STRIPS, THIN, COILS, SLABS, FOLDS, PARTS, PASSES, PLACES, PLANES, LAUNCHES, IMAGES, TURNED, WAYS };

	Way way = RULES;
	/* Of a card's way: the parts of a launch, or the columns of a plane that a block has.  0: as
	 * many as the rules say.  Such a number is a part of the name. */
	int64_t sized = 0;
	bool may(Way w) const { return (RULES == way) || (w == way); }

	compose::Strip strip;	/* the first of the strips that a thread takes through all passes */
	std::vector<std::vector<int64_t>> own;	/* a processor's parts by the images they write to */
	std::vector<compose::Planes> planes;	/* for a card, which may take them a plane at a time */
	std::vector<double> numbers;	/* of the weights that follow from their place, of the next run */
	std::vector<const char*> given;	/* and the arrays of those that are told with it */
	std::vector<compose::Cut::Move> moves;	/* whose places they are (`mrlang_lines_any_at_v2`) */
#ifdef MRLANG_LINES_LIBRARY
	std::vector<std::vector<char, Unset<char>>> packs;	/* and what is packed for so many of them */
	int64_t packed = -1;	/* from this one on */
	/* The passes of one place along an axis that no factor looks along (`PLACES`), and how many
	 * entries of the image lie in front of that axis, along it and behind. */
	std::unique_ptr<Any> one;
	int64_t around[3] = { 1, 0, 1 };
#endif
	int64_t places = 0;	/* 0: this is a product by itself */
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
			items = std::max(items, group.all());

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

#ifndef MRLANG_LINES_LIBRARY
	/* The one weight of a pass that is made where it is used, or null. */
	static const compose::Weight* made_for(const compose::Pass& p)
	{
		for (const auto* all : { &p.load.weights, &p.store.weights })
			for (const compose::Weight& w : *all)
				if (w.made())
					return &w;

		return nullptr;
	}

	/* Its kernel and the matrices from the first place of the image `n` on. */
	static Expansion expansion(const compose::Weight& w, const compose::Triple& n)
	{
		Expansion e = { (const cplx*)w.data, {}, {}, {} };

		for (size_t d = 0; d < 3; d++) {

			e.m[d] = (unsigned)w.kernel.m[d];
			e.n[d] = ((nullptr == w.kernel.by[d]) && (d < 2)) ? 1 : (unsigned)n[d]; /* `half_of` */
			e.by[d] = (nullptr == w.kernel.by[d]) ? nullptr : (const cplx*)w.kernel.by[d] + w.kernel.from[d] * w.kernel.m[d];
		}

		return e;
	}

	/* What a pass along AX multiplies the image by, which lies in the array of its part. */
	template <int AX>
	static Halved<AX> halved(const compose::Pass& p, const compose::Part& part, const cplx* work)
	{
		const compose::Weight& w = *made_for(p);
		const compose::Triple& n = compose::holds_made(p.load) ? p.in : p.out;
		const Expansion e = expansion(w, n);

		return { work + part.arrays[(size_t)w.half].offset, e.by[AX], e.m[AX], (unsigned)n[AX], e.n[1 - AX], e.n[2], (w.number & 1u) };
	}

	/* The weights of passes `which` to `which + n` of a group along the axes that are not theirs. */
	bool lay_halves(size_t which, size_t n, const compose::Group& group, cplx* work) const
	{
		bool ok = true;

		for (int64_t i = 0; i < group.all(); i++) {

			const compose::Part& part = plan.parts[(size_t)(group.first + i)];

			for (size_t k = which; ok && (k < which + n); k++) {

				const compose::Pass& p = part.passes[k];
				const compose::Weight* const w = made_for(p);

				if ((nullptr == w) || !w->lays)
					continue;

				const Expansion e = expansion(*w, compose::holds_made(p.load) ? p.in : p.out);
				cplx* const to = work + i * plan.work + part.arrays[(size_t)w->half].offset;

				ok = (0 == p.axis) ? lay_half<0>(e, to, stream()) : lay_half<1>(e, to, stream());
			}
		}

		return ok;
	}
#endif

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
		const bool outer = (compose::Pass::INNER == p.kind) && (2 != p.axis);

		op->d1 = Divisor((unsigned)p.in[outer ? 2 : 1]);
		op->d2 = Divisor((unsigned)p.length);

		if (op->matrices > 0)
			table(p.matrices[0], &op->there);

		if (op->matrices > 1)
			table(p.matrices[1], &op->back);

		/* The kernels count a frequency along the last axis, its line by the other two. */
		if (outer) {

			const auto turned = [&](auto& f) {

				const unsigned s[3] = { f.s0, f.s1, f.s2 };

				f.s0 = s[1 - p.axis];
				f.s1 = s[2];
				f.s2 = s[p.axis];
			};

			for (List* const l : { &op->before, &op->middle, &op->behind })
				for (Listed* const f : { &l->f0, &l->f1, &l->f2, &l->f3 })
					turned(*f);

			turned(op->there);
			turned(op->back);
		}

		return ((op->matrices < 1) || told(given, &op->there.p)) && ((op->matrices < 2) || told(given, &op->back.p));
	}

	/* Entries that a pass of samples off the grid holds beside the arrays of the plan. */
	int64_t called_with(void) const
	{
		int64_t most = 0;

		for (const compose::Part& part : plan.parts)
			for (const compose::Pass& p : part.passes)
				most = std::max(most, (compose::Pass::CALL == p.kind) ? held_by_call(p) : 0);

		return most;
	}

	/* Samples that a function reads or spreads, for one place of the axes in front of its grid
	 * after the other. */
	bool called(const compose::Pass& p, const compose::Part& part, const cplx* src, cplx* dst, bool adds, cplx* work) const
	{
		for (int d = 0; d < p.table.begin; d++)
			if (p.in[d] > 1) {

				bool ok = true;

				for (int64_t k = 0; ok && (k < p.in[d]); k++) {

					compose::Strip one;

					one.whole = true;
					one.of[(size_t)d] = p.in[d];
					one.lo[(size_t)d] = k;
					one.n[(size_t)d] = 1;
					ok = called(compose::cut(p, one), part, src, dst, adds, work);
				}

				return ok;
			}

		Side side[2];
#ifdef MRLANG_LINES_LIBRARY
		std::unique_ptr<Lent> held;
		const auto room = [&](size_t n) { return (held = std::make_unique<Lent>(n))->p; };
#else
		const auto room = [](size_t n) { return (cplx*)scratch(1, sizeof(cplx) * n); };
#endif

		return sides(p, part, src, dst, adds, work, {}, side) && call(p, side, [&](const Side& in, const Side& out, const compose::Triple& n, bool whole) {

			compose::Pass one;
			const Side ends[2] = { in, out };
			Across op{};
			const size_t places[3] = { (size_t)n[0], (size_t)n[1], (size_t)n[2] };

			one.in = one.out = n;
			one.length = n[2];

			if (whole)
				std::copy(p.scale, p.scale + 2, one.scale);

			if (!across(one, ends, &op))
				return false;

			const AnyEach all{ in, out, op, Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) };
#ifdef MRLANG_LINES_LIBRARY
			return each(all, places);
#else
			return each(all, all, { 1, 1 }, places);
#endif
		}, room);
	}
	/* Zeros in the images that a launch of `items` begins: that of the first unless it adds to
	 * it, those of the others, `out.image` further each, unless they add.  A launch may end one
	 * image and begin the next. */
	static void begun(AnyZero op, const size_t* n, bool first, bool others, size_t items)
	{
		const size_t more = ((0 == op.out.image) || others) ? 0 : items - 1;

		if (first)
			op.out.p += op.out.image;

		if (const size_t all = more + (first ? 0 : 1))
			zero(op, n, all);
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
		AnyZero op = { first, Divisor((unsigned)n[0]), Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) };

		/* All in one launch: they are small where there are many. */
		op.out.image = (size_t)(next.p - first.p);

		begun(op, places, 0 != first.adds, 0 != next.adds, items);
	}

	/* `fills`: who stores by it writes the zeros of `unreached` too, where nothing is added. */
	static Gathered gathered(const compose::Place& at, bool stores = false, bool fills = false)
	{
		const compose::Table& t = at.table;
		unsigned step[3] = { 0, 0, 0 }, along[3] = { 1, 1, 1 }, behind = 1;

		for (int d = t.end - 1; d >= t.begin; d--) {

			step[d] = behind;
			behind *= (unsigned)at.grid[d];
			along[d] = (unsigned)at.samples[d];
		}

		/* The starts only count, start[i] = i, where all places of the grid are reached, none by two
		 * samples, and so there are as many samples as places.  In which order the samples come is up
		 * to `entries`; a strip asks by the place in the whole grid. */
		const bool counts = (1 == t.most) && (t.many == (int64_t)behind) && (t.all == t.many);
		const int* const start = (nullptr != t.whole) ? t.whole : (stores && counts) ? nullptr : t.start;

		return { start, t.entries, step[0], step[1], step[2], Divisor(along[1]), Divisor(along[2]), (unsigned)t.most, t.others, fills ? (unsigned)t.each : 0 };
	}
#endif

	/* Some places alone of those that a table reads; none: all. */
	struct Few { size_t from, n; };

	/* A pass that picks samples or folds, `side` of the first item and `other` of the second. */
	bool folded(const compose::Pass& p, const compose::Pass& next, const Side* side, const Side* other, unsigned items, const compose::Strip& strip, AnyFold* only = nullptr, bool zeros = true, const Few& few = {}) const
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

#ifndef MRLANG_LINES_LIBRARY
		if (p.listed) {

			const int64_t count = samples[0] * samples[1] * samples[2];
			const bool ordered = (t.most > 1) && (t.all == count) && !f.rowed;

			return pass_read(f, t.place, (size_t)count, ordered ? t.entries : nullptr, stream());
		}
#endif

		/* Places that nothing reaches hold zeros. */
		const compose::Triple& made = (FALL == f.way) ? grid : samples;
		const bool part = strip.has(t.begin);
		const int64_t reached = (FALL != f.way) ? t.all : part ? 0 : t.many;

		if (zeros && (0 == few.n) && (reached < made[0] * made[1] * made[2]) && !(part && (RISE == f.way))) {

			const size_t n[3] = { (size_t)p.out[0], (size_t)p.out[1], (size_t)p.out[2] };
			AnyZero op = { f.out, Divisor((unsigned)n[0]), Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) };

			if (part)	/* counted from the whole grid's first place */
				op.out.p += f.out.at((0 == t.begin) ? (unsigned)strip.lo[0] : 0, (1 == t.begin) ? (unsigned)strip.lo[1] : 0,
						(2 == t.begin) ? (unsigned)strip.lo[2] : 0);

			begun(op, n, f.summed(0), f.summed(1), items);
		}

#ifdef MRLANG_LINES_LIBRARY
		if (few.n > 0) {

			f.reached += few.from;
			f.start += few.from;
			return fold(f, few.n, (size_t)t.most);
		}
#endif

		if (nullptr != only) {	/* the caller goes over the places */

			*only = f;
			return true;
		}

		return fold(f, (size_t)t.many, (size_t)t.most);
	}

	/* Pass `which` of a group of parts, each with `plan.work` places of its own.  On a
	 * processor only passes that fold take more than one together. */
#ifdef MRLANG_LINES_LIBRARY
	/* Weights that are made for items which go together, one item's behind the other's: they are
	 * found there when they are asked for. */
	bool beside(const compose::Pass& p, const compose::Pass& next, size_t items) const
	{
		const compose::Place *const here[] = { &p.load, &p.store }, *const there[] = { &next.load, &next.store };

		for (size_t k = 0; k < 2; k++)
			for (size_t i = 0; i < here[k]->weights.size(); i++) {

				compose::Weight w = here[k]->weights[i];

				if (!w.made())
					continue;

				if (0 != w.step)
					return false;

				w.step = there[k]->weights[i].data - w.data;

				if (!told(given, &w.data))
					return false;

				expanded(w, (0 == k) ? p.in : p.out, items);
			}

		return true;
	}

	/* Whether all weights that are made are of a table's samples, none of the short grid. */
	static bool at_samples(const compose::Pass& p)
	{
		const auto none = [](const std::vector<compose::Weight>& w) { return std::none_of(w.begin(), w.end(), [](const compose::Weight& v) { return v.made(); }); };

		return none(p.middle) && ((compose::Pass::FOLD == p.kind) || none(p.forward ? p.load.weights : p.store.weights));
	}

	/* A pass whose samples fold: a thread takes some places of the short grid, and makes the
	 * weights of the rows that fall there alone, for one item after the other: what they share
	 * stays in its cache. */
	bool folds_boxed(size_t which, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work, int64_t fits) const
	{
		const compose::Pass& p = plan.parts[(size_t)group.first].passes[which];
		const compose::Table& t = p.table;
		const auto beside_it = [&](int d) { return ((t.begin <= d) && (d < t.end)) ? 1 : p.in[(size_t)d]; };
		const int64_t samples = p.samples[0] * p.samples[1] * p.samples[2], row = beside_it(0) * beside_it(1) * beside_it(2);
		/* Whole rows of the short grid, as they share the samples of its first axis. */
		const int64_t beside = (t.end - t.begin > 1) ? p.grid[1] : 1;
		const int64_t each = std::max((int64_t)1, t.many * fits / (samples * row) / beside) * beside;
		const int64_t some = std::max((int64_t)1, fits / std::max((int64_t)1, samples * row * each / std::max(t.many, (int64_t)1)));
		std::atomic<bool> ok{ true };

		/* Zeros where nothing falls, once for all. */
		Expanding::mine().begin(true);

		for (int64_t i = 0; i < group.items; i++) {

			const compose::Part& part = plan.parts[(size_t)(group.first + i)];
			Side side[2];
			AnyFold f;

			if (!sides(part.passes[which], part, src, dst, adds, work + i * plan.work, {}, side) || ((0 == i) && side[1].adds))
				break;

			if (!folded(part.passes[which], part.passes[which], side, side, 1, {}, &f, 0 == side[1].adds))
				ok = false;
		}

		over_threads((size_t)((t.many + each - 1) / each), [&](size_t begin, size_t end) {

			Expanding& mine = Expanding::mine();

			for (size_t at = begin; ok && (at < end); at++) {

				const int64_t from = (int64_t)at * each, to = std::min(from + each, t.many);

				mine.begin();
				mine.turns((size_t)group.items);
				mine.only({ (0 == t.begin) ? p.samples[0] : p.in[0], ((t.begin <= 1) && (t.end > 1)) ? p.samples[1] : p.in[1], 1 }, t.begin, t.end, [&](const auto& has) {

					for (int64_t k = t.start[from]; k < t.start[to]; k++) {

						const size_t s = (size_t)t.entries[k];

						if (t.end - t.begin > 1)
							has(s / (size_t)p.samples[1], s % (size_t)p.samples[1]);
						else
							has(s, s);
					}
				});

				for (int64_t i = 0; ok && (i < group.items); i += some)
					if (!run(which, { group.first + i, std::min(some, group.items - i) }, src, dst, adds, work + i * plan.work, {}, {}, 1, { (size_t)from, (size_t)(to - from) }))
						ok = false;

				mine.all();
			}

			Expanding::mine().turns(1);
		});

		return ok;
	}

	/* A pass by itself with weights that are made for it: each thread takes some places of an axis
	 * the pass does not mix, as many as its cache holds the weights of.  1: done, 0: they are few
	 * or all axes are mixed, below: it went wrong. */
	int by_boxes(size_t which, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work) const
	{
		const compose::Pass& p = plan.parts[(size_t)group.first].passes[which];
		const int64_t held = std::max(p.in[0] * p.in[1] * p.in[2], p.out[0] * p.out[1] * p.out[2]), fits = strip_bytes() / (int64_t)sizeof(cplx);

		if (!compose::makes(p) || (held <= fits))
			return 0;

		/* Coils that wait for each other do so once for a pass. */
		if (nullptr != my_turn.turns)
			return 0;

		if (compose::detail::Maker::picks(p.kind) && (p.table.end <= 2) && at_samples(p))
			return folds_boxed(which, group, src, dst, adds, work, fits) ? 1 : -1;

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

	bool run(size_t which, const compose::Group& given, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip = {}, const Completion& last = {}, int64_t alongside = 1, const Few& few = {}) const
	{
		/* Or, of one part, so many passes from this one on (`compose::alongside`). */
		bool inside = alongside > 1;
#ifndef MRLANG_LINES_LIBRARY
		if (!inside && (given.times > 1) && !compose::detail::doubled(plan, given, which)) {

			for (int64_t t = 0; t < given.times; t++)
				if (!run(which, { given.first + t * given.items, given.items }, src, dst, adds, work + t * given.items * plan.work, strip, (t + 1 == given.times) ? last : Completion{}))
					return false;

			return true;
		}
#endif
		compose::Group group = { given.first, inside ? alongside : given.items, given.times };
		size_t second = 0, away = 0;	/* the pass and the part of the first of `times` */
#ifndef MRLANG_LINES_LIBRARY
		if (inside && (given.items > 1)) {

			switch (compose::crossed(plan, given, which, alongside)) {
			case compose::Crossed::PART:
			case compose::Crossed::EACH:
				group.times = given.items;
				away = 1;
				break;
			case compose::Crossed::ACROSS:
				inside = false;
				group = { given.first, given.items, alongside };
				second = 1;
				break;
			default:
				/* The passes of each part that go on evenly, which need not be those of the first. */
				for (int64_t i = 0; i < given.items; i++) {

					const compose::Group one = { given.first + i, 1 };
					const size_t end = which + (size_t)alongside;

					for (size_t k = which; k < end;) {

						const int64_t n = compose::alongside(plan, plan.parts[(size_t)one.first], k, (int64_t)(end - k));

						if (!run(k, one, src, dst, adds, work + i * plan.work, strip, ((i + 1 == given.items) && (k + (size_t)n == end)) ? last : Completion{}, n))
							return false;

						k += (size_t)n;
					}
				}

				return true;
			}
		} else {

			away = (size_t)group.items;
		}
#endif
		const compose::Part& part = plan.parts[(size_t)group.first];
		const compose::Pass mine = strip.any() ? compose::cut(part.passes[which], strip) : compose::Pass{};
		const compose::Pass& p = strip.any() ? mine : part.passes[which];
		const int64_t held = strip.held(plan.work);
		if (compose::Pass::CALL == p.kind) {

			bool ok = !strip.any();

			for (int64_t i = 0; ok && (i < given.items * given.times); i++) {

				const compose::Part& one = plan.parts[(size_t)(given.first + i)];

				ok = called(one.passes[which], one, src, dst, adds, work + i * held);
			}

			return ok;
		}
		const bool blended = !p.matrices.empty() && (nullptr != p.matrices[0].blend.data);
		cudaStream_t s = stream();
		Side side[2];

#ifdef MRLANG_LINES_LIBRARY
		if (const int went = (inside || strip.any() || (few.n > 0)) ? 0 : by_boxes(which, group, src, dst, adds, work))
			return 1 == went;
#endif
		const compose::Part& after = plan.parts[(size_t)(group.first + (((group.items > 1) && !inside) ? 1 : 0))];
		const size_t following = which + (inside ? 1 : 0);
		const compose::Pass others = (strip.any() && (group.items > 1)) ? compose::cut(after.passes[following], strip) : compose::Pass{};
		const compose::Pass& next = (group.items <= 1) ? p : strip.any() ? others : after.passes[following];

#ifdef MRLANG_LINES_LIBRARY
		if ((group.items > 1) && compose::detail::Maker::picks(p.kind) && compose::makes(p) && !beside(p, next, (size_t)group.items))
			return false;
#endif
		if (!sides(p, part, src, dst, adds, work, strip, side))
			return false;

#ifdef MRLANG_LINES_LIBRARY
		const bool alone = !compose::detail::Maker::picks(p.kind);
#else
		const bool alone = (compose::Pass::MATRIX == p.kind) && (blended || is_wide((size_t)p.count, p.matrices.size(), (size_t)p.rows));
#endif

		if ((group.items > 1) && alone) {

			bool ok = true;

			for (int64_t i = 0; i < group.items; i++)
				ok = ok && (inside ? run(which + (size_t)i, given, src, dst, adds, work, strip)
						: run(which, { group.first + i, 1 }, src, dst, adds, work + i * held, strip));

			return ok;
		}

		Side other[2];

		if (!sides(next, after, src, dst, adds, work + (((group.items > 1) && !inside) ? held : 0), strip, other))
			return false;

		if (compose::detail::Maker::picks(p.kind))
			return folded(p, next, side, other, (unsigned)group.items, strip, nullptr, true, few);

#ifndef MRLANG_LINES_LIBRARY
		const bool one = (inside || (compose::Place::OUTPUT == p.store.array)) && (p.store.image == next.store.image);
		Beside beside = { one ? 1u : (unsigned)group.items, one ? (unsigned)group.items : 1u,
			!one && (side[0].p == other[0].p) };
		const Answer answer = { last, dst };

		/* The first that goes to the second image in which some add up (`compose::beside`, `crossed`). */
		const bool twice = group.times > 1;
		const compose::Part& more = plan.parts[(size_t)group.first + (twice ? away : 0)];
		const int64_t further = twice ? (int64_t)away * held : 0;
		bool swapped = false;	/* `other` and `far`, below */
		Side far[2];

		if (!sides(more.passes[which + (twice ? second : 0)], more, src, dst, adds, work + further, strip, far))
			return false;

		/* Each writes an image of its own, or part of one (`Twice::sets`).  Those that load one image follow each other. */
		const bool apart = twice && !one;

		if (apart) {

			const bool shared = !beside.one && (side[0].p == far[0].p);
			unsigned inner = (unsigned)group.times, outer = (unsigned)group.items;

			if (beside.one) {

				swapped = true;
				std::swap(other[0], far[0]);
				std::swap(other[1], far[1]);
				std::swap(inner, outer);
			}

			beside = { inner, 1u, beside.one || shared, outer };
		}
#endif

		const cplx scale = { p.scale[0], p.scale[1] };

#ifndef MRLANG_LINES_LIBRARY
		const bool falls = p.load.table.many > 0, rises = p.store.table.many > 0;

		for (Side* const ends : { side, other, far }) {

			if (falls)
				in_order(ends[0].w);

			if (rises)
				in_order(ends[1].w);
		}

		if (rises && !p.store.fills)
			unreached(p.store, p.out, side[1], twice ? far[1] : other[1], (unsigned)(twice ? group.times : group.items));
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

#ifndef MRLANG_LINES_LIBRARY
			/* The image meets weights that are made there. */
			const auto finished = [&](auto axis, auto loads, size_t rows) {

				constexpr int AX = decltype(axis)::value;
				using Op = Finished<AX, decltype(loads)::value>;
				const auto of = [&](const Side* ends, const compose::Pass& p, const compose::Part& part, int64_t from) {
					return Op{ AnyLine<AX>{ ends[0], ends[1], d1, d2, scale, 0 }, halved<AX>(p, part, work + from), 0 };
				};
				const int64_t behind = ((group.items > 1) && !inside) ? held : 0;
				const auto item = [&](const Side* ends) { return of(ends, next, after, behind); };
				const auto time = [&](const Side* ends) { return of(ends, more.passes[which + (twice ? second : 0)], more, further); };
				const Twice<Op> ops(many(of(side, p, part, 0), swapped ? time(other) : item(other), (twice && !apart) ? Beside{ (unsigned)group.times, (unsigned)group.items } : beside),
					swapped ? item(far) : time(far), twice, beside.sets);

				return by_length(l, [&](auto l) { return launch_finished(m, l, ops, s, rows, p.forward, answer); });
			};

			if (compose::makes(p)) {

				const std::integral_constant<int, 0> z;
				const std::integral_constant<int, 1> y;

				if (compose::holds_made(p.load))
					return (0 == p.axis) ? finished(z, std::true_type{}, d[1]) : finished(y, std::true_type{}, d[0]);

				return (0 == p.axis) ? finished(z, std::false_type{}, d[1]) : finished(y, std::false_type{}, d[0]);
			}
#endif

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

					auto then = one, there = one;

					line_of(then) = decltype(op){ other[0], other[1], d1, d2, scale, 0 };
					line_of(there) = decltype(op){ far[0], far[1], d1, d2, scale, 0 };

					const Twice<decltype(one)> ops(many(one, then, (twice && !apart) ? Beside{ (unsigned)group.times, (unsigned)group.items } : beside), there, twice, beside.sets);

					/* What the coils of a block do one after the other: all to one image, or each to its own. */
					const bool sums = (ops.coils > 1) && (other[1].p == side[1].p) && (0 != other[1].adds) && (0 == side[1].row.many)
						&& (!twice || (far[1].adds == side[1].adds));

					return by_length(l, [&](auto l) { return launch_any_strided(m, l, ops, s, rows, p.forward, answer, sums, side[1].adds); });
				};
				constexpr int AX = decltype(op)::axis;
				const Gathered fall = gathered(p.load), rise = gathered(p.store, true, p.store.fills && !side[1].adds);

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

			const size_t row = (size_t)p.in[2], plane = (size_t)p.in[1] * row;
			const LinesAt where = (2 == p.axis) ? LinesAt{ 1, row, (unsigned)row, 1, 1 }
					: LinesAt{ (0 == p.axis) ? plane : row, (0 == p.axis) ? row : plane, (unsigned)p.in[p.axis], (unsigned)row, (unsigned)mrlang::planes::BESIDE };
			const size_t planes = (2 == p.axis) ? rows : (size_t)p.in[1 - p.axis];

			const auto mixed = [&](auto known) {

				using Op = Mixed<decltype(known)::value>;

				const auto ops = many(Op{ op }, Op{ then }, beside);

				return by_length(l, [&](auto l) { return launch_any_mixed(side[0].p, step, planes, where, op.count, side[0].image, l, outer, ops, s); });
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
	bool run(size_t from, size_t to, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip, const Completion& last, bool own = false) const
	{
#ifdef MRLANG_LINES_LIBRARY
		Expanding::mine().begin();
#endif
		for (size_t which = from; which < to; which++) {
#ifdef MRLANG_LINES_LIBRARY
			size_t went = 0;

			/* A volume at once is one thread's: where each has a part of its own. */
			if (1 == group.items)
				went = own ? at_once(axes_of(plan.parts[(size_t)group.first]), which, to, group.first, src, dst, adds, work, strip) : 0;

			if ((1 == group.items) && (0 == went))
				went = at_once(6, which, to, group.first, src, dst, adds, work, strip);

			if (went > 0) {

				which += went - 1;
				continue;
			}
			const int64_t n = 1;
#else
			const int64_t n = (IMAGES == way) ? compose::alongside(plan, plan.parts[(size_t)group.first], which, 1 << 15) : 1;

			if (!lay_halves(which, (size_t)n, group, work))
				return false;
#endif
			if (!run(which, group, src, dst, adds, work, strip, (which + (size_t)n == plan.parts[(size_t)group.first].passes.size()) ? last : Completion{}, n))
				return false;

			which += (size_t)n - 1;
		}

		return true;
	}

	/* `own`: this thread's alone. */
	bool run(const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip = {}, const Completion& last = {}, bool own = false) const
	{
		return run(0, plan.parts[(size_t)group.first].passes.size(), group, src, dst, adds, work, strip, last, own);
	}

#ifndef MRLANG_LINES_LIBRARY
	/* One end of the planes, whose passes run along `axis`: that of the first part, with the steps
	 * to the next coil in the lists. */
	bool end_of(const compose::Place& at, const compose::Place& coil, const compose::Triple& box, const compose::Triple& n,
			cplx* base, int axis, const compose::Planes& planes, int64_t from, bool loads, AnyPlanes::End* to) const
	{
		const size_t e[3] = { (size_t)(box[1] * box[2]), (size_t)box[2], 1 };
		List all, next;

		if (!list(at.weights, n, 1, &all) || !list(coil.weights, n, 1, &next))
			return false;

		all.beside(next);
		*to = AnyPlanes::End{ base + (size_t)at.image * e[0] * (size_t)box[0], e[axis], e[planes.across(axis)], e[planes.row], (unsigned)from, (unsigned)n[axis], {}, {} };
		shared(all, true, loads, &to->all, &to->own);

		for (List* const l : { &to->all, &to->own })
			by_lines(l, axis, planes);

		return true;
	}

	/* The axes as a plane has them: its lines, the planes, a row. */
	static void by_lines(List* l, int axis, const compose::Planes& planes)
	{
		for (Listed* const w : { &l->f0, &l->f1, &l->f2, &l->f3 }) {

			const auto s0 = w->s0;
			const auto s1 = w->s1;
			const auto s2 = w->s2;
			const auto of = [&](int d) { return (0 == d) ? s0 : (1 == d) ? s1 : s2; };

			w->s0 = of(axis);
			w->s1 = of(planes.across(axis));
			w->s2 = of(planes.row);
		}
	}

	/* All that an item of the planes is, from its first coil on. */
	bool plane_of(const compose::Planes& planes, const compose::Part& part, const compose::Part& coil, const cplx* src, cplx* dst, bool keep, AnyPlanes* to) const
	{
		const compose::Pass &there = part.passes[0], &row = part.passes[1], &back = part.passes[2];
		const cplx a = { there.scale[0], there.scale[1] }, b = { back.scale[0], back.scale[1] };
		List next;

		if (   !end_of(there.load, coil.passes[0].load, plan.input, there.in, (cplx*)src + plan.reads, there.axis, planes, there.from, true, &to->in)
		    || !end_of(back.store, coil.passes[2].store, plan.output, back.out, dst + plan.writes, there.axis, planes, back.to, false, &to->out))
			return false;

		/* All that stands between, as in `weighing`. */
		std::vector<compose::Weight> middle, others;

		for (const auto& [p, l] : { std::make_pair(&part, &middle), std::make_pair(&coil, &others) })
			for (const auto* w : { &p->passes[0].store.weights, &p->passes[1].load.weights, &p->passes[1].middle, &p->passes[1].store.weights, &p->passes[2].load.weights })
				l->insert(l->end(), w->begin(), w->end());

		if (!list(middle, there.out, 1, &to->mid) || !list(others, there.out, 1, &next))
			return false;

		to->mid.beside(next);

		by_lines(&to->mid, there.axis, planes);

		const auto times = [](cplx x, cplx y) { return cplx{ x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x }; };

		to->scale = times(times(a, b), { row.scale[0], row.scale[1] });
		to->adds = keep ? 1 : 0;
		to->planes = (unsigned)slabs(planes, there);
		return true;
	}

	/* Whether all weights between the transforms of a plane go in one list, as `plane_of` has them.  The
	 * three passes have a list each, so a plan may have more. */
	bool lists_middle(void) const
	{
		const std::vector<compose::Pass>& p = plan.parts[0].passes;

		return p[0].store.weights.size() + p[1].load.weights.size() + p[1].middle.size() + p[1].store.weights.size() + p[2].load.weights.size() <= MRLANG_LISTED;
	}

	/* The planes of an item, or as many of them as go as one (`mrlang::planes::BESIDE`). */
	size_t slabs(const compose::Planes& planes, const compose::Pass& there) const
	{
		return (size_t)there.in[(size_t)planes.across(there.axis)] / together(planes);
	}
	size_t together(const compose::Planes& planes) const { return ((2 == planes.row) || (TURNED == way)) ? 1 : mrlang::planes::BESIDE; }

	/* The planes were asked for by the name of their way. */
	bool flatly(void) const { return (PLANES == way) || (TURNED == way); }

	/* The planes as plane.cuh has them, with the lengths of their two axes; none: another way. */
	mrlang::planes::Slices flat(Length* l0, Length* l1) const
	{
		if (planes.empty() || (!flatly() && !planes_wanted()) || !launches_together() || (0 != tune().upto) || !lists_middle())
			return {};

		const compose::Pass &there = plan.parts[0].passes[0], &row = plan.parts[0].passes[1], &back = plan.parts[0].passes[2];

		/* Planes along the last axis alone lie in pieces, and a launch has those of one image. */
		if ((TURNED == way) && (2 != planes[0].across(there.axis)))
			return {};

		const size_t beside = together(planes[0]), slices = (size_t)((TURNED == way) ? 1 : planes[0].items) * slabs(planes[0], there);

		/* Planes that go several as one are a way that has to be asked for: nothing tells yet
		 * when it is the faster one. */
		if ((1 != beside) && (((PLANES != way) && !planes_asked()) || (0 != there.in[(size_t)planes[0].across(there.axis)] % beside)))
			return {};

		if (((int64_t)slices * planes[0].coils < 2) || (there.centred != row.centred) || !length_of((unsigned)there.length, l0) || !length_of((unsigned)row.length, l1) || !is_wide(*l0) || !is_wide(*l1))
			return {};

		return { (size_t)std::max(there.from + there.in[there.axis], back.to + back.out[there.axis]), (size_t)there.in[(size_t)planes[0].row] * beside, l0->P, l1->P, 1, slices, beside,
			flatly() ? (size_t)sized : 0 };
	}

	/* `go` with the kind of kernel that has both lengths. */
	template <class Go>
	static auto by_lengths(const Length& l0, const Length& l1, const Go& go)
	{
		return (is_light(l0) && is_light(l1)) ? go(Light{}) : go(Wide{});
	}

	/* The working memory that planes take, 0: they do not go this way.  `columns`: those of a block. */
	int64_t flat_room(int64_t* columns = nullptr) const
	{
		Length l0, l1;
		const auto slices = flat(&l0, &l1);

		if (0 == slices.items)
			return 0;

		const auto laid = by_lengths(l0, l1, [&](auto l) { return (1 == slices.beside) ? any_planes_laid<decltype(l), 1>(slices) : any_planes_laid<decltype(l), mrlang::planes::BESIDE>(slices); });

		if ((nullptr != columns) && laid)
			*columns = (int64_t)laid.T0;

		const int64_t room = (int64_t)(laid.slices * slices.P0 * slices.n1);
		Slab slab;

		return ((TURNED != way) || (0 == room)) ? room : (nullptr == slabbed(planes[0], 0, nullptr, nullptr, false, laid.slices, &slab)) ? room + (int64_t)(slab.bytes / sizeof(cplx)) : 0;
	}

	/* An array that is turned with the planes, so that those of a slab lie one behind the other. */
	struct Laying {

		Listed from;
		unsigned bytes;	/* of an entry */
		int64_t rows, columns, coils;	/* as many as differ */
		size_t to;	/* bytes from the slab's beginning */
	};

	/* Some planes along the last axis, brought together: the image, the answer, and the weights
	 * that differ from plane to plane and lie as they do.  Legal wherever a weight's planes lie
	 * beside each other; any other weight stays where it is. */
	struct Slab {

		AnyPlanes op;
		size_t planes = 0, bytes = 0;
		int64_t in[2], out[2];	/* lines and columns of the image and of the answer */
		std::vector<Laying> laid;
	};

	template <class Run>
	static void each_listed(AnyPlanes* op, const Slab& s, int64_t P0, int64_t P1, const Run& run)
	{
		const auto all = [&](List* l, int64_t rows, int64_t columns) {

			Listed* const w[MRLANG_LISTED] = { &l->f0, &l->f1, &l->f2, &l->f3 };

			for (unsigned k = 0; k < std::min(l->n, (unsigned)MRLANG_LISTED); k++)
				run(w[k], rows, columns);
		};

		all(&op->in.all, s.in[0], s.in[1]);
		all(&op->in.own, s.in[0], s.in[1]);
		all(&op->mid, P0, P1);
		all(&op->out.all, s.out[0], s.out[1]);
		all(&op->out.own, s.out[0], s.out[1]);
	}
	static bool goes_along(const Listed& w) { return (1 == w.s1) && ((0 != w.s0) || (0 != w.s2)); }

	/* The slabs of an item of the planes, of which `slices` are under way at a time; null, or why
	 * there are none. */
	const char* slabbed(const compose::Planes& planes, int64_t item, const cplx* src, cplx* dst, bool keep, size_t slices, Slab* to) const
	{
		const compose::Part& part = plan.parts[(size_t)(planes.first + item * planes.item)];
		const compose::Part& coil = plan.parts[(size_t)(planes.first + item * planes.item + std::min((int64_t)1, planes.coils - 1) * planes.coil)];
		const compose::Pass &there = part.passes[0], &row = part.passes[1], &back = part.passes[2];
		const size_t axis = (size_t)there.axis, along = (size_t)planes.row, all = (size_t)there.in[2];
		const char* why = nullptr;
		size_t each = 0;	/* bytes of a plane */

		if (!plane_of(planes, part, coil, src, dst, keep, &to->op))
			return "weights that no list has";

		to->in[0] = there.in[axis];
		to->in[1] = there.in[along];
		to->out[0] = back.out[axis];
		to->out[1] = back.out[along];

		std::vector<size_t> planar;

		each_listed(&to->op, *to, there.length, row.length, [&](Listed* w, int64_t rows, int64_t columns) {

			if (!goes_along(*w))
				return;

			if (0 == compose::bytes_of(w->kind)) {

				why = "weights that lie nowhere";
				return;
			}

			const Laying one = { *w, (unsigned)compose::bytes_of(w->kind), (0 != w->s0) ? rows : 1, (0 != w->s2) ? columns : 1, (0 != w->step) ? planes.coils : 1, 0 };

			if ((0 != w->step % (ptrdiff_t)one.bytes) || (one.rows * one.coils > 65535))
				why = "weights too many or too far apart to turn";

			for (const Laying& k : to->laid)
				if ((k.from.w == w->w) && (k.from.step == w->step) && (k.from.s0 == w->s0) && (k.from.s2 == w->s2) && (k.rows == one.rows) && (k.columns == one.columns))
					return;

			to->laid.push_back(one);
			planar.push_back((size_t)one.bytes * (size_t)(one.rows * one.columns * one.coils));
			each += planar.back();
		});

		if (nullptr != why)
			return why;

		const size_t images = sizeof(cplx) * (size_t)(to->in[0] * to->in[1] + to->out[0] * to->out[1]);

		to->planes = mrlang::planes::ahead(all, std::max(slices, (size_t)1), std::max((size_t)1, (each + images) / (size_t)(there.length * row.length)));
		to->bytes = to->planes * images;

		for (size_t k = 0; k < planar.size(); k++) {

			to->laid[k].to = to->bytes;
			to->bytes += (to->planes * planar[k] + 15) / 16 * 16;
		}

		return nullptr;
	}

	/* An array's planes from x on, one behind the other. */
	bool lay(const Laying& w, size_t x, size_t planes, unsigned char* slab) const
	{
		const int64_t from[4] = { w.from.step / (ptrdiff_t)w.bytes, 1, w.from.s0, w.from.s2 };
		const int64_t into[4] = { (int64_t)planes * w.rows * w.columns, w.rows * w.columns, w.columns, 1 };
		const int64_t shape[4] = { w.coils, (int64_t)planes, w.rows, w.columns };
		const auto go = [&](auto entry) {

			using T = decltype(entry);

			return mrlang_turned::turned((const T*)w.from.w + x, from, (T*)(slab + w.to), into, shape, stream());
		};

		return (8 == w.bytes) ? go(cplx{}) : (4 == w.bytes) ? go(uint32_t{}) : go(uint16_t{});
	}

	/* The planes of an item, a slab after the other: brought together, through the card's cache in
	 * one launch, and back.  Read where they lie, 32 bytes at a time, they cost an A40 twice the
	 * time (256^3, 8 coils: 18.4 ms, and 9.8 where they lie together). */
	bool in_slabs_of(const compose::Planes& planes, int64_t item, mrlang::planes::Slices slices, const Planes& p, Length l0, Length l1, const cplx* src, cplx* dst, bool keep, const Completion& last) const
	{
		const auto way = by_lengths(l0, l1, [&](auto l) { return any_planes_laid<decltype(l), 1>(slices); });
		Slab slab;

		if (!way || (nullptr != slabbed(planes, item, src, dst, keep, way.slices, &slab)))
			return false;

		const compose::Part& part = plan.parts[(size_t)(planes.first + item * planes.item)];
		unsigned char* const room = (unsigned char*)scratch(1, slab.bytes);

		if (nullptr == room)
			return false;

		const size_t all = slices.items, n = slab.planes;
		const int64_t P0 = part.passes[0].length, P1 = part.passes[1].length;
		cplx *const image = (cplx*)room, *const answer = image + n * (size_t)(slab.in[0] * slab.in[1]);

		slices.items = n;

		for (size_t start = 0; start < all; start += n) {

			const size_t x = std::min(start, all - n), known = start - x;	/* the last ones begin earlier */
			AnyPlanes op = slab.op;
			const auto end = [&](AnyPlanes::End* e, cplx* at, const int64_t* box) {

				const int64_t from[4] = { 1, 1, (int64_t)e->line, (int64_t)e->row }, into[4] = { 1, box[0] * box[1], box[1], 1 };
				const int64_t shape[4] = { 1, (int64_t)n, box[0], box[1] }, fresh[4] = { 1, (int64_t)(n - known), box[0], box[1] };
				cplx* const there = e->p + x;

				e->p = at;
				e->line = (size_t)box[1];
				e->plane = (size_t)(box[0] * box[1]);
				e->row = 1;

				return (at == image) ? mrlang_turned::turned((const cplx*)there, from, at, into, shape, stream())
					: mrlang_turned::turned((const cplx*)at + known * e->plane, into, there + known, from, fresh, stream(), mrlang_turned::Same{},
							Returned{ { last, dst }, slab.op.adds });
			};

			for (const Laying& w : slab.laid)
				if (!lay(w, x, n, room))
					return false;

			each_listed(&op, slab, P0, P1, [&](Listed* w, int64_t, int64_t) {

				if (!goes_along(*w)) {

					w->w += (size_t)compose::bytes_of(w->kind) * w->s1 * x;
					return;
				}

				for (const Laying& k : slab.laid)
					if ((k.from.w == w->w) && (k.from.step == w->step) && (k.from.s0 == w->s0) && (k.from.s2 == w->s2)
							&& ((1 == k.rows) == (0 == w->s0)) && ((1 == k.columns) == (0 == w->s2))) {

						const unsigned plane = (unsigned)(k.rows * k.columns);

						*w = { (const char*)room + k.to, (0 != w->step) ? (ptrdiff_t)(n * plane * k.bytes) : 0, (0 != w->s0) ? (unsigned)k.columns : 0, plane, (0 != w->s2) ? 1u : 0, w->kind };
						return;
					}
			});

			op.planes = (unsigned)n;
			op.adds = 0;

			AnyPlanes::End out = op.out;

			if (!end(&op.in, image, slab.in))
				return false;

			op.out.p = answer;
			op.out.line = (size_t)slab.out[1];
			op.out.plane = (size_t)(slab.out[0] * slab.out[1]);
			op.out.row = 1;

			if (!planes_go(p, slices, l0, l1, op, op, Beside{ 1, (unsigned)planes.coils }, Answer{ Completion{}, answer }) || !end(&out, answer, slab.out))
				return false;
		}

		return true;
	}

	/* The launch of planes that lie one behind the other, or several beside each other. */
	bool planes_go(Planes p, const mrlang::planes::Slices& laid, Length l0, Length l1, const AnyPlanes& a, const AnyPlanes& b, const Beside& beside, const Answer& answer) const
	{
		const auto ops = many(a, b, beside);
		const unsigned kind = a.in.own.f0.kind & ~1u;
		const bool keeps = (1 == a.in.own.n) && conjugates(a.in.own, a.out.own) && ((compose::COMPLEX == kind) || (compose::PAIRS == kind));

		p.items = (unsigned)laid.items;

		return by_lengths(l0, l1, [&](auto l) {

			using L = decltype(l);

			return (1 == laid.beside) ? launch_any_planes<L, 1>(p, laid, L{ l0 }, L{ l1 }, keeps, ops, stream(), answer)
					: launch_any_planes<L, mrlang::planes::BESIDE>(p, laid, L{ l0 }, L{ l1 }, keeps, ops, stream(), answer);
		});
	}

	/* Why planes in blocks of `sized` columns do not go in one launch. */
	const char* unfit(void) const
	{
		Length l0, l1;
		const auto slices = flat(&l0, &l1);

		if (planes.empty())
			return "passes that are not three over planes";

		if (!lists_middle())
			return "more weights between the transforms than one launch over planes lists";

		if ((TURNED == way) && (2 != planes[0].across(plan.parts[0].passes[0].axis)))
			return "planes that lie together as they are";

		if (0 == slices.items)
			return "planes too few, or of lengths, that no such launch takes";

		if (0 == sized)
			return "planes that fit a card in blocks of no width";

		if ((TURNED == way) && (0 != sized)) {

			Slab slab;

			if (const char* const why = slabbed(planes[0], 0, nullptr, nullptr, false, 1, &slab))
				return why;
		}

		if (0 != sized % (int64_t)slices.beside)
			return "columns that planes which go as one do not share evenly";

		const auto laid = mrlang::planes::laid(slices, (size_t)sized);

		return (!laid || (laid.room > mrlang::planes::OPT_IN)) ? "planes that take more shared memory than a block may have"
			: "a plane of more blocks, which wait for each other, than the card holds at once";
	}

	/* The parts of the largest launch. */
	int64_t largest(void) const
	{
		int64_t most = 1;

		for (const compose::Group& group : groups)
			most = std::max(most, group.all());

		return most;
	}

	/* The three passes of planes in one launch, where they fit a card's cache.  Nothing of the
	 * plan's own working memory is taken then.  1: done, 0: not this way, -1: a launch after the
	 * first failed. */
	int in_planes(const cplx* src, cplx* dst, bool keep, const Completion& last) const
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

	bool in_planes(const compose::Planes& planes, const mrlang::planes::Slices& laid, Length l0, Length l1, const cplx* src, cplx* dst, bool keep, const Completion& last) const
	{
		const auto part = [&](int64_t item, int64_t coil) -> const compose::Part& {

			return plan.parts[(size_t)(planes.first + std::min(item, planes.items - 1) * planes.item + std::min(coil, planes.coils - 1) * planes.coil)];
		};
		AnyPlanes a, b;
		Planes p = {};

		if ((TURNED != way) && (!plane_of(planes, part(0, 0), part(0, 1), src, dst, keep, &a) || !plane_of(planes, part(1, 0), part(1, 1), src, dst, keep, &b)))
			return false;

		p.n0 = (unsigned)laid.n0;
		p.n1 = (unsigned)laid.n1;
		p.coils = (unsigned)planes.coils;
		p.count = 1;
		p.centred = part(0, 0).passes[0].centred ? 1 : 0;
		p.t0 = twiddles(l0.P);
		p.t1 = twiddles(l1.P);

		if ((nullptr == p.t0) || (nullptr == p.t1))
			return false;

		l0.bare = l1.bare = tune().bare;

		if (TURNED == way) {

			for (int64_t item = 0; item < planes.items; item++)
				if (!in_slabs_of(planes, item, laid, p, l0, l1, src, dst, keep, last))
					return false;

			return true;
		}

		return planes_go(p, laid, l0, l1, a, b, Beside{ (unsigned)planes.items, (unsigned)planes.coils }, { last, dst });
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

	/* Replacing the input in the last store is stricter than summing there.
	 * One full image on either side, with the original input still intact.
	 * The last launch must read its data entirely from intermediate arrays.
	 * Earlier launches, including earlier groups, precede it on this stream.
	 * Plane fusion and pass interleaving may re-read the input in that launch. */
	bool descends(void) const
	{
		if (spends || (1 != plan.inputs) || (plan.input != plan.output) || (0 != plan.reads)
				|| !from.empty() || !onto.empty() || !hold.empty() || (IMAGES == way))
			return false;

		const compose::Group& group = groups.back();

		if (1 != group.times)
			return false;

		for (int64_t i = 0; i < group.items; i++) {

			const auto& passes = plan.parts[(size_t)(group.first + i)].passes;

			if ((passes.size() < 2) || (passes.back().load.array < 0))
				return false;
		}

		return true;
	}
#else
	/* Transforms of one image along several axes, one after the other with nothing between them:
	 * `axes` a bit each. */
	struct Chain {

		size_t first, last;	/* its passes */
		int axes;
		int array;		/* where it lies between them, always the same place */
		int64_t image;
	};

	/* The passes from `which` on that are transforms along `axes` in one direction, by chains.
	 * `alone`: the first chain only.  How many passes, 0: other ones are between them. */
	/* Whether a place is image `image` of an array, or one of its row is. */
	static bool holds_image(const compose::Place& at, int array, int64_t image)
	{
		for (int64_t j = 0; j < std::max(at.row.many, (int64_t)1); j++)
			if ((at.array == array) && (at.image + j * at.row.step == image))
				return true;

		return false;
	}

	/* Whether two places have an image in common. */
	static bool share_image(const compose::Place& a, const compose::Place& b)
	{
		for (int64_t j = 0; j < std::max(a.row.many, (int64_t)1); j++)
			if (holds_image(b, a.array, a.image + j * a.row.step))
				return true;

		return false;
	}

	static size_t chains(const compose::Part& part, size_t which, size_t to, int axes, bool alone, std::vector<Chain>* out)
	{
		size_t k = which, open = 0;

		for (; k < to; k++) {

			const compose::Pass& p = part.passes[k];

			if ((compose::Pass::LINE != p.kind) || (p.forward != part.passes[which].forward) || (alone && (k > which) && (0 == open)))
				break;

			if ((0 == (axes >> p.axis & 1)) || (p.load.table.many > 0) || (p.store.table.many > 0) || (p.first != compose::Triple{}) || (p.then != compose::Triple{}))
				return 0;

			const auto on = std::find_if(out->begin(), out->end(), [&](const Chain& c) {

				return (c.axes != axes) && (c.array == p.load.array) && (c.image == p.load.image) && (0 == p.load.row.many);
			});

			/* What one leaves between its axes is not stored: so nothing else may add to it, as
			 * the other terms of a sum do where the first of them goes on, or write over it. */
			for (auto c = out->begin(); out->end() != c; ++c)
				if ((c != on) && (c->axes != axes) && holds_image(p.store, c->array, c->image))
					return 0;

			if (out->end() == on) {

				/* What another one of these makes is read only once that is done. */
				for (const Chain& c : *out) {

					const compose::Place& made = part.passes[c.last].store;

					if (share_image(made, p.load) || holds_image(p.load, c.array, c.image))
						return 0;
				}

				if (alone && (k > which))
					return 0;

				out->push_back({ k, k, 1 << p.axis, p.store.array, p.store.image });
				open += (axes != 1 << p.axis);
				continue;
			}

			const compose::Pass& was = part.passes[on->last];

			if ((0 != (on->axes >> p.axis & 1)) || was.store.adds || (0 != was.store.row.many) || !was.store.weights.empty() || !p.load.weights.empty() || (was.out != p.in))
				return 0;

			on->last = k;
			on->axes |= 1 << p.axis;

			if (on->axes == axes)
				open--;
			else if ((p.store.array != on->array) || (p.store.image != on->image))
				return 0;
		}

		return (0 == open) ? k - which : 0;
	}

	/* Parts that are one call of `at_once` each, whose coils add to an image one after the other:
	 * so none needs a sum of its own, and the answer is that of one thread.  For each part the
	 * images it stores, and how many do so before it.  Passes may come before that call
	 * (`alone`), such as a basis, where they leave the answer alone. */
	struct Turn { int64_t image; size_t rank; };
	std::vector<std::vector<Turn>> in_turn;
	std::vector<size_t> alone;
	/* Entries that a thread holds for them. */
	size_t before_turns(void) const { return std::any_of(alone.begin(), alone.end(), [](size_t n) { return n > 0; }) ? (size_t)plan.work : 0; }
	size_t box = box_bytes();	/* bytes of a volume that a thread may hold */

	/* The groups of rows that take turns.  None goes on from one plane into the next: a thread
	 * that takes the planes one by one, and in each the coils one after the other, would wait for
	 * the rest of a group that it only comes to later. */
	size_t rows_apart(void) const { return (size_t)(plan.output[0] * ((plan.output[1] + MRLANG_LINES_GROUP - 1) / MRLANG_LINES_GROUP)); }

	/* The axes that the passes of a part mix. */
	static int axes_of(const compose::Part& part, size_t from = 0)
	{
		int axes = 0;

		for (size_t k = from; k < part.passes.size(); k++)
			axes |= 1 << ((compose::Pass::INNER == part.passes[k].kind) ? 2 : part.passes[k].axis);

		return axes;
	}

	void in_boxes(void)
	{
		std::vector<size_t> many((size_t)plan.outputs, 0);

		if (plan.clears || (plan.parts.size() < 2))
			return;

		box = std::max(box_bytes(), (size_t)MRLANG_BOXES / std::min(plan.parts.size(), (size_t)threads_of()));

		for (size_t k = 0; k < plan.parts.size(); k++) {

			const compose::Part& part = plan.parts[k];
			std::vector<int64_t> images;

			const size_t passes = part.passes.size();
			size_t from = 0;

			while ((from < passes) && (passes - from != at_once(axes_of(part, from), from, passes, (int64_t)k, nullptr, nullptr, false, nullptr, {}, &images))) {

				images.clear();
				from = (compose::Place::OUTPUT == part.passes[from].store.array) ? passes : from + 1;
			}

			if (from >= passes) {

				in_turn.clear();
				alone.clear();
				return;
			}

			alone.push_back(from);
			in_turn.emplace_back();

			for (int64_t image : images)
				in_turn.back().push_back({ image, many[(size_t)image]++ });
		}
	}

	/* Images that fold and are then transformed along one axis alone, there and back, as those of
	 * a regular pattern where only some of its lines were left out: at each place of the
	 * other outer axis a thread folds, transforms and unfolds the coils one after the other.  It
	 * holds one line for each place of a row, and what the coils share stays in its cache.  A
	 * volume of each coil went through the memory three times before. */
	bool in_slabs = false;
	std::vector<compose::Group> slabs;	/* coils that go together: what they share is read once */
	std::vector<int> which_place;	/* the entry of the table for a place of its grid */

	void folds_in_slabs(void)
	{
		if (plan.clears || strip.any() || (plan.parts.size() < 2))
			return;

		const compose::Pass& first = plan.parts[0].passes[0];
		const compose::Table& t = first.table;

		int64_t reached = 1;

		for (int d = t.begin; d < t.end; d++)
			reached *= first.grid[(size_t)d];

		if ((3 != plan.parts[0].passes.size()) || (t.end > 2) || (t.many != reached) || (first.out[2] < 8))
			return;

		for (const compose::Part& part : plan.parts) {

			/* Those of all coils would be made for the whole volume. */
			if ((3 != part.passes.size()) || std::any_of(part.passes.begin(), part.passes.end(), compose::makes))
				return;

			const compose::Pass &there = part.passes[0], &mid = part.passes[1], &back = part.passes[2];
			const compose::Pass& like = plan.parts[0].passes[1];

			if ((compose::Pass::PICK != there.kind) || there.forward || (compose::Pass::PICK != back.kind) || !back.forward || (compose::Pass::ROUND != mid.kind))
				return;

			if (!(there.table == t) || !(back.table == t) || (there.grid != first.grid) || (back.grid != first.grid) || (there.samples != first.samples) || (back.samples != first.samples))
				return;

			if ((mid.axis > 1) || !mid.matrices.empty())
				return;

			for (const compose::Pass& p : part.passes)
				if ((0 != p.load.row.many) || (0 != p.store.row.many))
					return;

			if ((there.load.array >= 0) || (back.store.array != compose::Place::OUTPUT) || (there.out != first.out) || (mid.in != there.out) || (mid.out != there.out) || (back.in != there.out))
				return;

			if ((mid.axis != like.axis) || (mid.length != there.out[(size_t)mid.axis]) || (0 != mid.from) || (0 != mid.to) || (1 != mid.count) || (mid.load.table.many > 0) || (mid.store.table.many > 0))
				return;

			for (const compose::Triple* n : { &there.first, &there.then, &mid.first, &mid.then, &back.first, &back.then })
				if (*n != compose::Triple{})
					return;

			/* One array between each two of them, and nothing beside it. */
			const compose::Place* const same[] = { &there.store, &mid.load, &mid.store, &back.load };

			for (const compose::Place* at : same)
				if ((at->array < 0) || (at->array != there.store.array) || (at->image != there.store.image) || at->adds || (part.arrays[(size_t)at->array].box != there.out))
					return;
		}

		const compose::Triple& n = first.out;
		const int axis = plan.parts[0].passes[1].axis;

		if (((size_t)n[(size_t)(1 - axis)] < (size_t)threads_of()) || (sizeof(cplx) * slab() > (size_t)flat_bytes()))
			return;

		slabs = compose::groups(plan, std::max((int64_t)1, strip_bytes() / (int64_t)(sizeof(cplx) * slab())));

		which_place.assign((size_t)t.many, 0);

		for (int64_t k = 0; k < t.many; k++)
			which_place[(size_t)t.reached[k]] = (int)k;

		in_slabs = true;
	}

	size_t slab(void) const
	{
		const compose::Pass& mid = plan.parts[0].passes[1];

		int64_t items = 1;

		for (const compose::Group& group : slabs)
			items = std::max(items, group.items);

		return (size_t)(items * mid.length * mid.in[2]);
	}

	bool run_slabs(const cplx* src, cplx* dst, bool keep) const
	{
		struct Both { AnyFold there, back; Side in, out; List middle; cplx scale; bool centred; unsigned items; };
		std::vector<Both> all(slabs.size());
		const compose::Pass& first = plan.parts[0].passes[1];
		const compose::Table& t = plan.parts[0].passes[0].table;
		const size_t P = (size_t)first.length, n1 = (size_t)first.in[1], n2 = (size_t)first.in[2];
		const bool outer = 0 == first.axis;

		for (size_t k = 0; k < all.size(); k++) {

			const compose::Part& part = plan.parts[(size_t)slabs[k].first];
			const unsigned items = (unsigned)slabs[k].items;
			const compose::Part& next = plan.parts[(size_t)slabs[k].first + (items > 1 ? 1 : 0)];
			Side side[3][2], other[3][2];
			List beside;

			for (size_t i = 0; i < 3; i++)	/* where the array lies is known below */
				if (!sides(part.passes[i], part, src, dst, keep, dst, {}, side[i]) || !sides(next.passes[i], next, src, dst, keep, dst, {}, other[i]))
					return false;

			/* Places that no sample falls on are set to zero here, once for all. */
			if (   !folded(part.passes[0], next.passes[0], side[0], other[0], items, {}, &all[k].there, false)
			    || !folded(part.passes[2], next.passes[2], side[2], other[2], items, {}, &all[k].back)
			    || !middle(part.passes[1], &all[k].middle) || !middle(next.passes[1], &beside))
				return false;

			all[k].middle.beside(beside);
			side[1][0].w.beside(other[1][0].w);
			side[1][1].w.beside(other[1][1].w);
			all[k].items = items;

			all[k].in = side[1][0];
			all[k].out = side[1][1];
			all[k].scale = { part.passes[1].scale[0], part.passes[1].scale[1] };
			all[k].centred = part.passes[1].centred;
		}

		over_threads((size_t)first.in[(size_t)(1 - first.axis)], [&](size_t begin, size_t end) {

			const Lent held(slab());
			FoldRoom down(all[0].there, (size_t)t.most), up(all[0].back, (size_t)t.most);
			const int64_t shape[2] = { (int64_t)P, (int64_t)n2 }, strides[2] = { (int64_t)n2, 1 };

			for (size_t u = begin; u < end; u++)
				for (const Both& one : all) {

					AnyFold there = one.there, back = one.back;

					/* The place of the other axis is not counted in what is held. */
					for (Side* const at : { &there.out, &back.in }) {

						at->p = held.p - (outer ? u * n2 : 0);
						at->e1 = outer ? 1 : 0;
						at->e2 = (unsigned)n2;
						at->image = P * n2;
					}

					const auto folds = [&](const AnyFold& f, FoldRoom& room) {

						for (size_t j = 0; j < P; j++) {

							const size_t a = outer ? j : u, b = outer ? u : j;
							const bool has[2] = { 0 == t.begin, 2 == t.end };
							const size_t place = has[0] ? (has[1] ? a * n1 + b : a) : b;
							const size_t rest = has[0] ? (has[1] ? 0 : b) : a;

							for (size_t c = 0; c < n2; c += MRLANG_FOLD_RUN)
								fold_run(f, Fallen(f, (size_t)which_place[place], rest * n2 + c), std::min((size_t)MRLANG_FOLD_RUN, n2 - c), room);
						}
					};
					const auto rows = [&](unsigned item, const List& w, cplx scale, bool centred) {

						for (size_t j = 0; j < P; j++) {

							const bool odd = centred && (0 != (j & 1));
							const cplx by = odd ? cscale(scale, -1.f) : scale;
							cplx* const row = held.p + (item * P + j) * n2;

							weigh(w, item, (unsigned)(outer ? j : u), (unsigned)(outer ? u : j), 0, row, n2);

							if ((1.f != by.x) || (0.f != by.y))
								write(row, row, by, false, n2);
						}
					};

					folds(there, down);

					for (unsigned item = 0; item < one.items; item++) {

						cplx* const lines = held.p + item * P * n2;

						rows(item, one.in.w, { 1.f, 0.f }, one.centred);
						mrlang_cpu_fft_strided_f32(lines, 2, shape, strides, 1, 1, 1., 1);
						rows(item, one.middle, { 1.f, 0.f }, false);
						mrlang_cpu_fft_strided_f32(lines, 2, shape, strides, 1, 0, 1., 1);
						rows(item, one.out.w, one.scale, one.centred);
					}

					folds(back, up);
				}
		});

		return true;
	}

	/* Parts that end with a fold onto the output, whose arrays a thread may hold: each thread
	 * takes parts from the first pass to the last, and the coils of an image add to it in their
	 * order, a piece of it at a time.  For each part the coils before it. */
	std::vector<size_t> in_folds;

	void folds_in_turn(void)
	{
		const size_t many = std::max(box_bytes(), (size_t)MRLANG_BOXES / std::min(std::max(plan.parts.size(), (size_t)1), (size_t)threads_of()));
		std::map<int64_t, std::pair<size_t, size_t>> by;	/* of an image: the first part, and how many */

		if (plan.clears || strip.any() || !in_turn.empty() || (plan.parts.size() < 2) || (0 == plan.work) || (sizeof(cplx) * (size_t)held() > many))
			return;

		for (size_t k = 0; k < plan.parts.size(); k++) {

			const compose::Part& part = plan.parts[k];
			const compose::Pass& p = part.passes.back();
			bool good = (compose::Pass::PICK == p.kind) && p.forward && (compose::Place::OUTPUT == p.store.array) && (1 == p.count) && (0 == p.store.row.many);

			for (size_t i = 0; i + 1 < part.passes.size(); i++)
				good = good && (compose::Place::OUTPUT != part.passes[i].store.array);

			const auto at = by.emplace(p.store.image, std::make_pair(k, (size_t)0)).first;
			const compose::Pass& was = plan.parts[at->second.first].passes.back();

			/* The same piece of the image is the same places for all of them. */
			if (!good || !(was.table == p.table) || (was.in != p.in) || (was.out != p.out) || (was.grid != p.grid) || (was.samples != p.samples)) {

				in_folds.clear();
				return;
			}

			in_folds.push_back(at->second.second++);
		}

		box = many;
	}

	bool run_folds(const cplx* src, cplx* dst, bool keep) const
	{
		const size_t parts = plan.parts.size();
		Turns turns((size_t)plan.outputs * MRLANG_FOLD_TURNS);

		over_threads(std::min(parts, (size_t)threads_of()), [&](size_t, size_t) {

			const Lent work((size_t)held());

			for (size_t k; !turns.stop && ((k = turns.next++) < parts);) {

				const size_t last = plan.parts[k].passes.size() - 1;
				const compose::Group one = { (int64_t)k, 1 };
				bool ok = run(0, last, one, src, dst, keep, work.p, {}, {}, true);

				my_turn = MyTurn{ &turns, in_folds[k], (size_t)plan.parts[k].passes[last].store.image * MRLANG_FOLD_TURNS };
				ok = ok && run(last, one, src, dst, keep, work.p);
				my_turn = MyTurn{};

				if (!ok)
					turns.stop = true;
			}
		});

		return !turns.stop;
	}

	/* Which passes `at_once` takes in one call: it follows from the plan alone.  Each coil of
	 * each place asks for it, and working it out took a tenth of the time of 24 planes of 64^2:
	 * what was found is kept (`joined`). */
	struct Joined {

		int axes;
		size_t which, to;
		int64_t only;
		bool good;
		std::vector<Chain> there, back;
		const compose::Pass* inner;
		size_t end, images;
	};

	struct Known {

		std::atomic<const Joined*> found{ nullptr };

		~Known() { delete found.load(); }
	};

	std::vector<std::vector<Known>> known;	/* for each pass of each part, once nothing changes the plan */

	/* What is kept, or `now` where it is another question than the first one asked there. */
	const Joined* joined(int axes, size_t which, size_t to, size_t part, int64_t only, std::unique_ptr<const Joined>* now) const
	{
		const size_t at = which + (size_t)std::max(only, (int64_t)0);
		Known* const slot = ((part < known.size()) && (at < known[part].size())) ? const_cast<Known*>(&known[part][at]) : nullptr;
		const Joined* kept = (nullptr != slot) ? slot->found.load(std::memory_order_acquire) : nullptr;

		if ((nullptr != kept) && (axes == kept->axes) && (to == kept->to) && (only == kept->only) && (which == kept->which))
			return kept;

		std::unique_ptr<Joined> made(new Joined{ axes, which, to, only, false, {}, {}, nullptr, 0, 1 });

		made->good = join(plan.parts[part], axes, which, to, only, made.get());

		if (!made->good) {	/* nobody reads them */

			made->there = std::vector<Chain>();
			made->back = std::vector<Chain>();
		}

		if ((nullptr != slot) && (nullptr == kept) && slot->found.compare_exchange_strong(kept, made.get(), std::memory_order_acq_rel))
			return made.release();

		*now = std::move(made);
		return now->get();
	}

	static bool join(const compose::Part& part, int axes, size_t which, size_t to, int64_t only, Joined* made)
	{
		const auto is = [&](size_t k, compose::Pass::Kind kind) { return (k < to) && (kind == part.passes[k].kind); };
		std::vector<Chain> &there = made->there, &back = made->back;
		size_t &end = made->end, &C = made->images;
		const compose::Pass*& inner = made->inner;

		end = which;

		while (is(end, compose::Pass::LINE) && part.passes[end].forward && (2 != part.passes[end].axis))
			end++;

		if ((end > which) && (is(end, compose::Pass::INNER) || is(end, compose::Pass::ROUND))) {

			inner = &part.passes[end];
			C = (size_t)inner->count;

			const int axis = is(end, compose::Pass::INNER) ? 2 : inner->axis;

			if ((0 == (axes >> axis & 1)) || (inner->load.table.many > 0) || (inner->store.table.many > 0))
				return false;

			/* A pair of images whose matrix is made on the way is a pass of its own kind. */
			if (((compose::Pass::ROUND == inner->kind) && !inner->matrices.empty()) || (0 != inner->load.row.many) || (0 != inner->store.row.many))
				return false;

			if (((1 == inner->matrices.size()) && ((size_t)inner->rows != C)) || (!inner->matrices.empty() && (nullptr != inner->matrices[0].blend.data)))
				return false;

			if ((end - which != chains(part, which, end, axes & ~(1 << axis), false, &there)) || (0 == (end = chains(part, which + (end - which) + 1, std::min(to, 2 * end - which + 1), axes & ~(1 << axis), false, &back))))
				return false;

			if ((there.size() != C) || (back.size() != C) || part.passes[back[0].first].forward)
				return false;

			end = (size_t)(inner - part.passes.data()) + 1 + end;

			const auto by_image = [](const Chain& a, const Chain& b) { return a.image < b.image; };

			std::sort(there.begin(), there.end(), by_image);
			std::sort(back.begin(), back.end(), by_image);

			/* The images of the pass between them, as they are left and taken. */
			for (size_t c = 0; c < C; c++) {

				const compose::Pass &one = part.passes[there[c].last], &two = part.passes[back[c].first];
				const int64_t j = (int64_t)c;

				if ((one.store.array < 0) || (one.store.array != inner->load.array) || (one.store.image != inner->load.image + j * inner->load.step) || one.store.adds || (0 != one.store.row.many)
						|| !one.store.weights.empty() || (one.out != inner->in) || (inner->in[(size_t)axis] != inner->length))
					return false;

				if ((two.load.array != inner->store.array) || (two.load.image != inner->store.image + j * inner->store.step) || inner->store.adds || (0 != two.load.row.many)
						|| !two.load.weights.empty() || (two.in != inner->out) || (inner->in != inner->out))
					return false;

				if ((inner->load.array != inner->store.array) || (inner->load.image != inner->store.image) || (inner->load.step != inner->store.step))
					return false;
			}

		} else {

			size_t n = chains(part, which, to, axes, true, &there);

			if (0 == n) {

				there.clear();
				n = chains(part, which, to, axes, false, &there);
			}

			if ((0 == n) || (n < 2 * there.size()))	/* the library gains with two axes and more */
				return false;

			end = which + n;

			if (only >= 0)
				there = { there[(size_t)only] };

			back = there;
		}

		/* What is left out between them: so nobody may read it later, but for what the last
		 * ones store there. */
		for (size_t k = end; k < part.passes.size(); k++) {

			const compose::Pass& p = part.passes[k];

			for (int64_t j = 0; j < p.count * std::max(p.load.row.many, (int64_t)1); j++) {

				const int64_t image = p.load.image + j % p.count * p.load.step + j / p.count * p.load.row.step;
				const auto left = [&](const Chain& a) { return (a.array == p.load.array) && (a.image == image); };

				if ((p.load.array < 0) || (std::none_of(there.begin(), there.end(), left) && std::none_of(back.begin(), back.end(), left)))
					continue;

				if (std::none_of(back.begin(), back.end(), [&](const Chain& a) {

					const compose::Place& at = part.passes[a.last].store;

					return holds_image(at, p.load.array, image) && !at.adds;
				}))
					return false;
			}
		}

		/* One is stored before the next is loaded: not over what others still need. */
		for (const Chain& a : there)
			for (const Chain& b : back) {

				const int from = part.passes[a.first].load.array, onto = part.passes[b.last].store.array;

				if ((from < 0) || (onto < 0) || (from == onto))
					continue;

				const compose::Array &x = part.arrays[(size_t)from], &y = part.arrays[(size_t)onto];

				if ((x.offset < y.offset + y.size()) && (y.offset < x.offset + x.size()))
					return false;
			}

		return true;
	}

	/* All that goes along `axes` with nothing else between it, by one call of the library for
	 * each direction: transforms there, weights or a matrix across the images beside a transform
	 * along the last axis and its adjoint, and those back; or transforms one way only.  Over a
	 * plane that a core's cache holds, or over a small volume; no line is gathered, and the
	 * library takes both axes of 128^2 in the time of one (oneMKL, 92 against 40 GFlop/s of a
	 * core) and a volume of 48 x 96 x 96 in that of its first axis (0.56 ms).  A
	 * volume lies in what there is for the arrays between its passes.  `asked`: nothing is done, and these are the
	 * images it would store, in that order; `turns`: others add to them too (`in_boxes`).  The
	 * answer: how many passes that were, 0: others.  Several images that go one way only are
	 * taken one after the other (`only`), once each of them is known to go so (`dry`). */
	size_t at_once(int axes, size_t which, size_t to, int64_t part_of, const cplx* src, cplx* dst, bool adds, cplx* work, const compose::Strip& strip, std::vector<int64_t>* asked = nullptr, Turns* turns = nullptr, int64_t only = -1, bool dry = false) const
	{
		const compose::Part& part = plan.parts[(size_t)part_of];
		static cplx nowhere;	/* what is only asked has no arrays */

		if (nullptr != asked) {

			src = &nowhere;
			dst = work = &nowhere;
		}

		Expanding::mine().begin(nullptr != asked);

		for (int d = 0; d < 3; d++)
			if ((0 != (axes >> d & 1)) && strip.has(d))
				return 0;

		std::unique_ptr<const Joined> now;
		const Joined* const joined = this->joined(axes, which, to, (size_t)part_of, only, &now);

		if (!joined->good)
			return 0;

		const std::vector<Chain> &there = joined->there, &back = joined->back;
		const size_t end = joined->end, C = joined->images;
		const compose::Pass* const inner = joined->inner;

		if ((nullptr == inner) && (there.size() > 1)) {

			const auto each = [&](bool dry) {

				for (size_t c = 0; c < there.size(); c++)
					if (0 == at_once(axes, which, to, part_of, src, dst, adds, work, strip, asked, turns, (int64_t)c, dry))
						return false;

				return true;
			};

			return (((nullptr != asked) || each(true)) && each(false)) ? end - which : 0;
		}

		/* What of the box is read and written, and the signs of the centred ones. */
		struct End { AnyLine<1> line; compose::Triple at, n; bool sign[3]; };
		compose::Triple P = { 1, 1, 1 };
		std::vector<End> first, last;
		size_t n0 = 0;

		const auto ends = [&](const Chain& chain, bool load, std::vector<End>* all) {

			const compose::Pass& own = part.passes[load ? chain.first : chain.last];
			const compose::Pass some = strip.any() ? compose::cut(own, strip) : compose::Pass{};
			const compose::Pass& p = strip.any() ? some : own;	/* a copy of it takes as long as a row */
			End e = {};
			Side side[2];

			if (!sides(p, part, src, dst, adds, work, strip, side) || (0 != side[load ? 0 : 1].lacks))
				return false;

			side[load ? 0 : 1].from = 0;
			side[load ? 0 : 1].n = ~0u;
			e.n = load ? p.in : p.out;
			e.line = { side[0], side[1], (unsigned)e.n[1], (unsigned)e.n[2], { 1.f, 0.f }, 0 };

			for (size_t k = chain.first; k <= chain.last; k++) {

				const compose::Pass& q = part.passes[k];

				/* Those of the other images lie between them. */
				if ((k != chain.first) && !((q.load.array == chain.array) && (q.load.image == chain.image)))
					continue;

				e.at[(size_t)q.axis] = load ? q.from : q.to;
				e.sign[q.axis] = q.centred;

				if ((P[(size_t)q.axis] != 1) && (P[(size_t)q.axis] != q.length))
					return false;

				P[(size_t)q.axis] = q.length;
				e.line.scale = cmul(e.line.scale, cplx{ q.scale[0], q.scale[1] });
			}

			if (0 == (axes & 1)) {

				if ((n0 != 0) && (n0 != (size_t)e.n[0]))
					return false;

				n0 = (size_t)e.n[0];
				e.n[0] = 1;
			}

			all->push_back(e);
			return true;
		};

		for (size_t c = 0; c < C; c++)
			if (!ends(there[c], true, &first) || !ends(back[c], false, &last))
				return 0;

		const compose::Pass some = ((nullptr != inner) && strip.any()) ? compose::cut(*inner, strip) : compose::Pass{};
		const compose::Pass& mid = ((nullptr != inner) && !strip.any()) ? *inner : some;
		Across op{};
		unsigned half = 0;

		if (nullptr != inner) {

			Side between[2];

			if (!sides(mid, part, src, dst, adds, work, strip, between) || !across(mid, between, &op))
				return 0;

			const size_t axis = (compose::Pass::INNER == mid.kind) ? 2 : (size_t)mid.axis;

			P[axis] = mid.length;

			/* The rows of an innermost pass are left as they come. */
			if (compose::Pass::INNER == mid.kind)
				half = mid.centred ? (unsigned)P[2] / 2 : 0;
			else if ((between[0].w.n > 0) || (between[1].w.n > 0))
				return 0;
			else
				for (std::vector<End>* all : { &first, &last })
					for (End& e : *all)
						e.sign[axis] = mid.centred;

			/* Centred transforms leave the signs of the samples to those that go back:
			 * so both ways are centred along an axis, or neither. */
			for (const std::vector<End>* all : { &first, &last })
				for (const End& e : *all)
					for (size_t d = 0; d < 3; d++)
						if (e.sign[d] != first[0].sign[d])
							return 0;

			op.d2 = Divisor((unsigned)mid.in[2]);

			for (size_t d = (axes & 1) ? 0 : 1; d < 3; d++) {

				if (0 == (axes >> d & 1))
					P[d] = mid.in[d];

				if (mid.in[d] != P[d])
					return 0;
			}

		} else {

			for (size_t d = (axes & 1) ? 0 : 1; d < 3; d++)
				if (0 == (axes >> d & 1))
					P[d] = first[0].n[d];
		}

		for (const std::vector<End>* all : { &first, &last })
			for (const End& e : *all)
				for (size_t d = (axes & 1) ? 0 : 1; d < 3; d++)
					if (e.at[d] + e.n[d] > P[d])
						return 0;

		const bool whole = 0 != (axes & 1);
		const size_t P2 = (size_t)P[2], rows = (size_t)(P[0] * P[1]);

		if ((sizeof(cplx) * C * rows * P2 > (whole ? box : (nullptr != turns) || (nullptr != asked) ? std::max(box, (size_t)flat_bytes()) : (size_t)flat_bytes())) || (((axes & 1) != 0) && in_folds.empty() && ((which > 0) || (end < part.passes.size()))))
			return 0;

		if (nullptr != asked) {

			for (const Chain& a : back) {

				const compose::Pass& p = part.passes[a.last];

				if ((compose::Place::OUTPUT != p.store.array) || (0 != p.store.row.many) || (p.out != plan.output) || (p.then != compose::Triple{}))
					return 0;

				asked->push_back(p.store.image);
			}

			return end - which;
		}

		if (dry)
			return end - which;

		/* All that is one number goes with the last trip. */
		cplx made = { 1.f, 0.f };

		if (nullptr != inner) {

			made = op.scale;
			op.scale = { 1.f, 0.f };
		}

		/* An answer that is a box, and this one's alone or first, is made where it goes. */
		const End& goes = last[0];
		const compose::Place &from = part.passes[there[0].first].load, &onto = part.passes[back[0].last].store;
		const bool same = (from.array >= 0) && (from.array == onto.array) && (from.image == onto.image);
		const bool here = (whole || same) && (nullptr == inner) && !goes.line.out.adds && (0 == goes.line.out.row.many) && ((nullptr == turns) || (!adds && (0 == in_turn[(size_t)part_of][(size_t)std::max(only, (int64_t)0)].rank)))
			&& (whole ? (goes.n == P) : ((goes.n[1] == P[1]) && (goes.n[2] == P[2]))) && (goes.line.out.e1 == (unsigned)P[1]) && (goes.line.out.e2 == (unsigned)P[2]) && ((compose::Place::OUTPUT == onto.array) || (same && (first[0].n == goes.n)));

		/* Rows that begin a page's part apart fall on one another in a cache: 512^2 took 0.38 ms,
		 * 0.29 with 8 entries between them, 1024^2 2.4 and 1.7. */
		const size_t R = P2 + ((!here && (P2 >= 128) && (0 == P2 % 64)) ? 8 : 0), S = rows * R;
		const int64_t shape[3] = { P[0], P[1], P[2] }, strides[3] = { P[1] * (int64_t)R, (int64_t)R, 1 };
		/* Where what lies between them only multiplies, alike along the rows, every place of a row
		 * is a plane of its own.  The planes are turned to lie in one piece each: the library takes
		 * 1.1 ns a point for 128 x 256 so and 1.5 to 2.5 for some columns at a time, and one row of
		 * weights serves all of them. */
		List turned;
		const bool turns_over = whole && (nullptr != inner) && (1 == C) && (3 == axes) && (0 == op.matrices)
			&& std::all_of(mid.middle.begin(), mid.middle.end(), [](const compose::Weight& w) { return (0 == w.s[2]) && (compose::REAL_PART != w.number) && (compose::PHASES != w.number) && !w.made(); });

		if (turns_over) {

			std::vector<compose::Weight> some = mid.middle;

			for (compose::Weight& w : some)
				std::swap(w.s[1], w.s[2]);

			if (!list(some, mid.in, 1, &turned))
				return 0;
		}

		/* A plane's rows, and from one plane to the next. */
		const size_t R1 = (size_t)P[1] + (((P[1] >= 64) && (0 == P[1] % 64)) ? 8 : 0), S1 = (size_t)P[0] * R1 + 8;
		constexpr size_t ROWS = 16;
		const auto over_rows = [&](cplx* box, cplx* some, size_t a, size_t b, size_t n, bool there) {

			for (size_t c0 = 0; c0 < P2; c0 += ROWS)
				for (size_t j = 0; j < n; j++)
					for (size_t c = c0; c < std::min(P2, c0 + ROWS); c++) {

						cplx &row = some[j * P2 + c], &plane = box[c * S1 + a * R1 + b + j];

						if (there)
							plane = row;
						else
							row = plane;
					}
		};

		const auto transform = [&](cplx* box, bool forward) {

			if (whole)
				mrlang_cpu_fft_strided_f32(box, 3, shape, strides, axes, forward ? 1 : 0, 1., 1);
			else
				mrlang_cpu_fft_strided_f32(box, 2, shape + 1, strides + 1, axes >> 1, forward ? 1 : 0, 1., 1);
		};
		/* There, the weights, and back, for each plane by itself. */
		const auto planes_through = [&](cplx* box) {

			const int64_t size[2] = { P[0], P[1] }, apart[2] = { (int64_t)R1, 1 };

			for (size_t c = 0; c < P2; c++) {

				cplx* const plane = box + c * S1;

				mrlang_cpu_fft_strided_f32(plane, 2, size, apart, 3, 1, 1., 1);

				for (size_t a = 0; a < (size_t)P[0]; a++)
					weigh(turned, 0, (unsigned)a, 0, 0, plane + a * R1, (size_t)P[1]);

				mrlang_cpu_fft_strided_f32(plane, 2, size, apart, 3, 0, 1., 1);
			}
		};
		const auto sign_of = [](const End& e, size_t a, size_t b) {

			return ((e.sign[0] && (0 != (a & 1))) != (e.sign[1] && (0 != (b & 1)))) ? -1.f : 1.f;
		};
		/* A row of the box, its signs in turn. */
		const auto sign = [&](const End& e, cplx* row, size_t a, size_t b, float scale = 1.f) {

			const float even = scale * sign_of(e, a, b);
			const size_t n = (size_t)e.n[2];

			if (e.sign[2]) {

				const float first = (0 != (e.at[2] & 1)) ? -even : even;
				float* const v = (float*)row;

				MRLANG_LANES
				for (size_t c = 0; c < n / 2; c++) {

					v[4 * c] *= first;
					v[4 * c + 1] *= first;
					v[4 * c + 2] *= -first;
					v[4 * c + 3] *= -first;
				}

				if (0 != (n & 1))
					row[n - 1] = cscale(row[n - 1], first);

			} else if (1.f != even) {

				for (size_t c = 0; c < n; c++)
					row[c] = cscale(row[c], even);
			}
		};

		over_threads(whole ? 1 : n0, [&](size_t begin, size_t end) {

			const Lent own(turns_over ? P2 * S1 + ROWS * P2 : here ? 0 : C * S);
			cplx* const some = own.p + P2 * S1;	/* rows on their way into the planes */

			for (size_t z = begin; z < end; z++) {

				cplx* const room = here ? goes.line.out.p + z * S : own.p;

				for (size_t c = 0; c < C; c++) {

					const End& e = first[c];
					const size_t lo = (size_t)e.at[2], n = (size_t)e.n[2];

					/* Rows are counted, not divided: for one of 64 that took as long as its weights. */
					for (size_t r = 0, a = 0, b = 0; r < rows; r++, b = (b + 1 == (size_t)P[1]) ? 0 : b + 1, a += (0 == b)) {

						const size_t i = a - (size_t)e.at[0], j = b - (size_t)e.at[1];
						cplx* const row = turns_over ? some + (b % ROWS) * P2 : room + c * S + r * R;

						if ((i >= (size_t)e.n[0]) || (j >= (size_t)e.n[1])) {

							memset((void*)row, 0, sizeof(cplx) * P2);

						} else if (here && same && (0 == e.line.in.w.n) && (0 == e.line.in.row.many)) {

							sign(e, row, a, b);	/* it is there */

						} else {

							memset((void*)row, 0, sizeof(cplx) * lo);
							/* One sign for all of a row goes with the weights. */
							e.line.load_at((unsigned)((whole ? 0 : z) + i), (unsigned)j, 0, n, row + lo, e.sign[2] ? 1.f : sign_of(e, a, b));

							if (e.sign[2])
								sign(e, row + lo, a, b);

							memset((void*)(row + lo + n), 0, sizeof(cplx) * (P2 - lo - n));
						}

						if (turns_over && ((ROWS == b % ROWS + 1) || (b + 1 == (size_t)P[1])))
							over_rows(room, some, a, b / ROWS * ROWS, b % ROWS + 1, true);
					}

					if (turns_over)
						planes_through(room);
					else
						transform(room + c * S, (nullptr != inner) || part.passes[which].forward);
				}

				for (size_t r = 0; (nullptr != inner) && !turns_over && (r < rows); r++) {

					const size_t g = ((whole ? 0 : z * (size_t)P[1]) + r) * P2;

					if (0 != op.matrices) {

						middle_run(op, room + r * R, S, (unsigned)C, g + half, 0, (unsigned)P2 - half);
						middle_run(op, room + r * R, S, (unsigned)C, g, (unsigned)P2 - half, (unsigned)P2);
						continue;
					}

					/* Weights alone: loops over all of the row. */
					op.mix_run(g + half, room + r * R, S, P2 - half);

					if (0 != half)
						op.mix_run(g, room + r * R + P2 - half, S, half);
				}

				for (size_t c = 0; c < C; c++) {

					const End& e = last[c];
					const size_t lo = (size_t)e.at[2], n = (size_t)e.n[2];
					AnyLine<1> line = e.line;

					if (nullptr != inner) {

						line.scale = cmul(cmul(line.scale, first[c].line.scale), made);

						if (!turns_over)
							transform(room + c * S, false);
					}

					const size_t many = (size_t)(e.n[0] * e.n[1]);
					MyTurn turn;

					if (nullptr != turns) {

						const Turn& mine = in_turn[(size_t)part_of][c + (size_t)std::max(only, (int64_t)0)];

						turn = MyTurn{ turns, mine.rank, (size_t)mine.image * rows_apart() };
						turn.group += (whole ? 0 : z) * (((size_t)e.n[1] + MRLANG_LINES_GROUP - 1) / MRLANG_LINES_GROUP);
						line.out.adds = adds || (mine.rank > 0);
					}

					for (size_t r = 0, plane = 0, of = 0; r < many; r++, of = (of + 1 == (size_t)e.n[1]) ? 0 : of + 1, plane += (0 == of)) {

						const size_t a = plane + (size_t)e.at[0], b = of + (size_t)e.at[1], in = of % ROWS;
						cplx* const row = (turns_over ? some + in * P2 : room + c * S + (a * (size_t)P[1] + b) * R) + lo;

						if (turns_over && (0 == in))
							over_rows(room, some, a, b, std::min(ROWS, (size_t)(e.n[1] + e.at[1]) - b), false);

						if ((nullptr != turns) && (0 == of % MRLANG_LINES_GROUP) && !turn.wait())
							return;

						if (here && (0 == line.out.w.n) && (0.f == line.scale.y)) {

							sign(e, row, a, b, line.scale.x);

						} else {

							if (e.sign[2])
								sign(e, row, a, b);

							line.store_at((unsigned)((whole ? 0 : z) + plane), (unsigned)of, 0, n, row, e.sign[2] ? 1.f : sign_of(e, a, b));
						}

						if ((nullptr != turns) && ((0 == (of + 1) % MRLANG_LINES_GROUP) || (of + 1 == (size_t)e.n[1])))
							turn.done();
					}
				}
			}
		});

		return end - which;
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
					if (!run(group, src, dst, keep, work.p, mine, {}, true))
						ok = false;
			}
		});

		return ok;
	}

	/* Strips whose arrays a core's cache holds for all items, as far as they can be cut; and as
	 * many items as it does hold.  Rows stay whole where another axis can be cut: 48 x 80 x 160
	 * for 8 coils took 15 ms, in pieces of 64 of a row 19 (4 cores). */
	void in_strips(const int64_t run = MRLANG_LINES_RUN, const int64_t turns = 2)
	{
		const int64_t threads = mrlang_max_threads(), fits = strip_bytes() / (int64_t)sizeof(cplx);
		const int64_t room = std::max(flat_bytes(), (int64_t)MRLANG_BOXES / threads) / (int64_t)sizeof(cplx);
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
		const int64_t wanted = ((plan.work > 0) ? turns : 1) * threads;
		int64_t held = together * kept, many = 1;
		compose::Strip cut;

		for (int d = 0; d < 3; d++) {

			const int64_t of = compose::detail::unmixed(plan, d);
			int64_t least = (2 != d) ? 1 : (plan.work > 0) ? run : 16;

			while ((least > 16) && (of > 0) && (held / of * least > room))
				least /= 2;

			if ((of <= least) || ((((2 == d) ? 1 : part) * held <= fits) && (many >= wanted)))
				continue;

			const int64_t n = std::max(least, std::min(of * fits / part / held, of * many / wanted) / least * least);

			cut.of[d] = of;
			cut.n[d] = n;
			many *= (of + n - 1) / n;
			held = held / of * n;
		}

		const int64_t one = std::max(cut.held(kept), (int64_t)1);

		/* Where it cannot be less, as much as whole planes, which are held by who transforms them. */
		if (!cut.any() || (many < wanted) || (one > room))
			return;

		strip = cut;
		groups = compose::groups(plan, folds ? fits / one : 1);
		box = std::max(box, (size_t)one * sizeof(cplx));
	}

	/* A part whose passes mix all axes, in stages that do not: 3-D volumes, whose lines along the
	 * first axis are one trip through the memory and all else within a plane another.  A thread
	 * takes some places of a stage's axis through all of its passes, as many as its cache holds. */
	bool staged(int64_t which, const cplx* src, cplx* dst, bool keep, cplx* work) const
	{
		const compose::Part& part = plan.parts[(size_t)which];
		const int64_t threads = mrlang_max_threads(), fits = strip_bytes() / (int64_t)sizeof(cplx);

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

#ifdef MRLANG_LINES_LIBRARY
	/* The last axis of the image whose places have nothing to do with one another, by a rule of
	 * the factors alone (runtime/common/cut.h), and the passes of one of them. */
	bool by_places(void)
	{
		const compose::Factor &first = factors.front(), &last = factors.back();
		const int64_t *const n = first.adjoint ? first.out : first.in, *const m = last.adjoint ? last.in : last.out;
		const int64_t rank = first.adjoint ? first.out_rank : first.in_rank;

		if ((rank != (last.adjoint ? last.in_rank : last.out_rank)) || !std::equal(n, n + rank, m))
			return false;

		for (int64_t axis = rank; axis-- > 0;) {

			if (n[axis] < 2)
				continue;

			compose::Cut c = compose::cut(factors, axis, 1, nullptr, nullptr, true);

			if (nullptr != c.why)
				continue;

			const compose::Plan plan = compose::plan(c.factors.data(), (int64_t)c.factors.size(), limits_of());

			if (!plan.good)
				continue;

			one.reset(new Any{ std::move(c.factors) });
			one->plan = plan;
			one->moves = std::move(c.moves);
			one->settle(RULES);

			const auto times = std::multiplies<int64_t>();

			around[0] = std::accumulate(n, n + axis, (int64_t)1, times);
			around[1] = n[axis];
			around[2] = std::accumulate(n + axis + 1, n + rank, (int64_t)1, times);
			return true;
		}

		return false;
	}

	/* How many a thread takes at once: a line of the cache holds eight entries, so as many where
	 * those of neighbours share one, and every thread gets some. */
	int64_t at_a_time(void) const
	{
		const auto close = [](const compose::Cut::Move& m) { return (0 != m.entry) && (nullptr == m.by) && (0 != m.step) && (m.step < 64); };

		if ((around[2] >= 8) && std::none_of(one->moves.begin(), one->moves.end(), close))
			return 1;

		return std::min((int64_t)8, (around[1] + threads_of() - 1) / threads_of());
	}

	/* Whether the image of a place is in one piece, and read and written where it lies. */
	bool in_one(void) const { return 1 == around[0]; }

	/* Entries of an image of one place, up to the border of a line. */
	int64_t place(void) const { return (around[0] * around[2] + 7) / 8 * 8; }

	/* Entries that a thread works in: places of the input and the output, and their weights that
	 * lie between those of others. */
	int64_t room_of_places(void) const
	{
		int64_t all = in_one() ? 0 : 2 * at_a_time() * place();

		for (const compose::Cut::Move& m : one->moves)
			if (0 != m.entry)
				all += (((0 != m.step) ? at_a_time() : 1) * m.bytes() + 63) / 64 * 8;

		return all;
	}

	static void put(cplx* to, const cplx* from, int64_t n, bool keep)
	{
		if (!keep)
			std::copy_n(from, n, to);
		else
			for (int64_t k = 0; k < n; k++)
				to[k] = { to[k].x + from[k].x, to[k].y + from[k].y };
	}

	/* Every thread brings a few places together and takes them through all passes, one after the
	 * other, so what lies between the passes stays in its cache. */
	bool run_places(const cplx* src, cplx* dst, bool keep) const
	{
		const int64_t before = around[0], count = around[1], behind = around[2];
		const int64_t some = at_a_time(), size = place();
		const uint64_t outer_run = ++Expanding::runs();
		std::atomic<bool> ok{ true };

		over_threads((size_t)((count + some - 1) / some), [&](size_t begin, size_t end) {

			const Lent room((size_t)room_of_places());
			const bool apart = !in_one();
			cplx *const x = room.p, *const y = x + (apart ? some * size : 0);
			char* at = (char*)(y + (apart ? some * size : 0));
			std::vector<char*> packs;
			std::vector<const char*> here(one->moves.size());
			const std::vector<const char*>* const outer = arrays_here();

			for (const compose::Cut::Move& m : one->moves) {

				packs.push_back(at);

				if (0 == m.entry)
					continue;

				if (0 == m.step)	/* all places share it */
					m.pack(0, 1, at, 0, m.rows());

				at += (((0 != m.step) ? some : 1) * m.bytes() + 63) / 64 * 64;
			}

			arrays_here() = &here;

			for (size_t g = begin; ok && (g < end); g++) {

				const int64_t first = (int64_t)g * some, now = std::min(some, count - first);

				for (size_t k = 0; k < here.size(); k++)
					if (const compose::Cut::Move& m = one->moves[k]; (0 != m.entry) && (0 != m.step))
						m.pack(first, now, packs[k], 0, m.rows());

				for (int64_t b = 0; apart && (b < before); b++)
					for (int64_t p = 0; p < now; p++)
						std::copy_n(src + (b * count + first + p) * behind, behind, x + p * size + b * behind);

				for (int64_t p = 0; p < now; p++) {

					for (size_t k = 0; k < here.size(); k++) {

						const compose::Cut::Move& m = one->moves[k];

						here[k] = (0 != m.entry) ? packs[k] + ((0 != m.step) ? p * m.bytes() : 0) : m.data + (first + p) * m.step;
					}

					Expanding::alone() = ++Expanding::runs();
					Expanding::within() = outer_run;

					const int64_t there = (first + p) * behind;

					if (0 != (apart ? one->run(x + p * size, y + p * size, false) : one->run(src + there, dst + there, keep)))
						ok = false;
				}

				for (int64_t b = 0; apart && (b < before); b++)
					for (int64_t p = 0; p < now; p++)
						put(dst + (b * count + first + p) * behind, y + p * size + b * behind, behind, keep);
			}

			Expanding::alone() = 0;
			arrays_here() = outer;
		});

		return ok;
	}
#endif

	/* `keep`: the answer is added to what the output holds. */
	int run(const cplx* src, cplx* dst, bool keep) const
	{
		bool ok = true;

#ifdef MRLANG_LINES_LIBRARY
		const size_t parts = plan.parts.size();

		if (0 == Expanding::alone())
			Expanding::runs()++;

		if (strip.any()) {

			if (!keep && plan.clears)
				memset((void*)dst, 0, sizeof(cplx) * written());

			return ran(strips(src, dst, keep));
		}

		/* Images that lie one by one are taken pass by pass. */
		const bool apart = !from.empty() || !onto.empty() || !hold.empty();

		if (!apart && (PLACES == way))
			return ran(run_places(src, dst, keep));

		/* Coils that a thread's own cache holds. */
		if (!apart && !in_turn.empty() && ((COILS == way) || side_by_side(parts, before_turns(), 1, true))) {

			Turns turns((size_t)plan.outputs * rows_apart());
			const size_t held = before_turns();
			const bool adds = keep || (held > 0);	/* no array of a part lies in the output */

			if (!keep && adds)
				memset((void*)dst, 0, sizeof(cplx) * written());

			over_threads(std::min(parts, (size_t)threads_of()), [&](size_t, size_t) {

				const Lent own(held);

				for (size_t k; !turns.stop && ((k = turns.next++) < parts);) {

					const size_t from = alone[k];

					if (((from > 0) && !run(0, from, { (int64_t)k, 1 }, src, dst, adds, own.p, {}, {}, true))
							|| (0 == at_once(axes_of(plan.parts[k], from), from, plan.parts[k].passes.size(), (int64_t)k, src, dst, adds, own.p, {}, nullptr, &turns)))
						turns.stop = true;
				}
			});

			return ran(!turns.stop);
		}

		if (!apart && in_slabs)
			return ran(run_slabs(src, dst, keep));

		if (!apart && !in_folds.empty() && ((FOLDS == way) || side_by_side(parts, 0, 1, true)))
			return ran(run_folds(src, dst, keep));

		/* Small images: a thread takes a part from the first pass to the last. */
		if (may(PARTS) && (parts > 1) && (groups.size() == parts) && ((PARTS == way) || side_by_side(parts, (size_t)plan.work, 1, true))) {

			/* Parts that write to one image, the coils of a plane, are one thread's: so none
			 * needs an image of its own to add up in. */
			if ((own.size() < parts) && (own.size() >= 2 * (size_t)threads_of())) {

				if (!keep)
					memset((void*)dst, 0, sizeof(cplx) * written());

				ok = planes_apart(own.size(), (size_t)plan.work, dst, written(), false, [&](size_t k, cplx* to, cplx* work) {

					bool done = true;

					for (int64_t part : own[k])
						done = done && run(compose::Group{ part, 1 }, src, to, true, work, {}, {}, true);

					return done;
				});

				return ran(ok);
			}

			const bool sums = meets();

			if (!keep && (sums || plan.clears))
				memset((void*)dst, 0, sizeof(cplx) * written());

			ok = planes_apart(parts, (size_t)plan.work, dst, written(), sums, [&](size_t k, cplx* to, cplx* work) {

				return run(compose::Group{ (int64_t)k, 1 }, src, to, keep || sums, work, {}, {}, true);
			});

			return ran(ok);
		}

		const Completion last;
#else
		const bool whole = !keep && sums();
		const bool trial = whole && (nullptr != asked()) && (nullptr != asked()->b) && mrlang_point::trial_on_card();
		Ends* const step = trial ? descent_for(src, written()) : nullptr;
		Ends* ends = whole ? ends_for(written()) : nullptr;
		Completion last = { last_of(ends, true, 0), {} };

		asked() = nullptr;	/* what was not taken is not for the next kernel either */
#endif
		if (!keep && plan.clears && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * written(), stream())))
			return 3;

#ifndef MRLANG_LINES_LIBRARY
		if (const int went = (may(PLANES) || flatly()) ? in_planes(src, dst, keep, last) : 0) {

			if ((1 == went) && (nullptr != ends))
				ends->done = 1;

			return ran(1 == went);
		}

		if (flatly())	/* asked for by its name: nothing takes its place */
			return ran(false);

		/* Only now is it known that the planes did not run as one launch. */
		if ((nullptr != step) && (src != dst) && (step->b != dst) && descends()) {

			ends = step;
			last.down = descent_of(step);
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
			ok = ok && run(group, src, dst, keep, work, {}, (&group == &groups.back()) ? last : Completion{});

#ifndef MRLANG_LINES_LIBRARY
		if (ok && (nullptr != ends))
			ends->done = 1;
#endif
		return ran(ok);
	}

	/* While the ways are looked for, the arrays that a run tells are somewhere: none is read then,
	 * and a way that asks for them would be taken for one that there is not. */
	struct Somewhere {

		Any& a;

		explicit Somewhere(Any& a): a(a)
		{
			static const char there[64] = {};
			int64_t many = 0;

			for (const compose::Factor& f : a.factors)
				many = std::max(many, compose::told_as(f.data));

			a.given.assign((size_t)many, there);
		}

		~Somewhere() { a.given.clear(); }
	};

	/* What its passes need beside them, for one way or for the rules.  Null, or why it has none. */
	const char* settle(Way asked, int64_t count = 0)
	{
		const Somewhere here(*this);

		way = asked;
		sized = count;

#ifdef MRLANG_LINES_LIBRARY
		/* Coils that fold one after the other at each place, where that takes no memory. */
		const int64_t together = (0 == plan.work) ? (int64_t)plan.parts.size() : 1;
#else
		/* As many as fill a launch, as for a stack of flat images. */
		const int64_t fills = std::max((int64_t)1, (int64_t)(MRLANG_LINES_TOGETHER / (size_t)std::max(plan.work, (int64_t)1)));
		const int64_t together = ((LAUNCHES == way) && (0 != sized)) ? sized : fills;
#endif
		const int64_t some = (IMAGES == way) ? std::max(sized, (int64_t)1) : std::min(together, (int64_t)(1 << 15));

		groups = compose::groups(plan, some);
#ifndef MRLANG_LINES_LIBRARY
		if (IMAGES != way)
			groups = compose::beside(plan, groups, some);
#endif
#ifdef MRLANG_LINES_LIBRARY
		if (may(STRIPS))
			in_strips();

		/* As thin as pays for its trips to the memory, and one for each thread at least. */
		if (THIN == way)
			in_strips(16, 1);

		if (may(COILS))
			in_boxes();

		if (may(SLABS))
			folds_in_slabs();

		if (may(FOLDS))
			folds_in_turn();

		own = this->together();
		known = std::vector<std::vector<Known>>(plan.parts.size());

		for (size_t k = 0; k < known.size(); k++)
			known[k] = std::vector<Known>(plan.parts[k].passes.size());

		switch (way) {
		case RULES: case PASSES: return nullptr;
		case STRIPS: case THIN: return strip.any() ? nullptr : "no axis that all passes leave alone, with a strip for every thread's cache";
		case COILS: return !in_turn.empty() ? nullptr : "parts that do not end with one transform in a thread's memory";
		case SLABS: return in_slabs ? nullptr : "parts that are not a fold, one axis there and back, and a fold";
		case FOLDS: return !in_folds.empty() ? nullptr : "parts that do not end with a fold onto one image in a thread's memory";
		case PLACES: return by_places() ? nullptr : "no axis whose places have nothing to do with one another";
		case PARTS: return ((plan.parts.size() > 1) && (groups.size() == plan.parts.size())) ? nullptr : "one part, or parts that go together";
		default: return "a card's way";
		}
#else
		if (may(PLANES) || flatly())
			planes = compose::planes(plan);

		switch (way) {
		case RULES: return nullptr;
		case LAUNCHES: {

			const bool all = (0 == sized) || (largest() == sized);

			sized = largest();
			return all ? nullptr : "parts of which not so many go side by side";
		}
		/* Each part by itself or so many side by side, the like passes of their images in one launch
		 * (`compose::alongside`). */
		case IMAGES: return (largest() != std::max(sized, (int64_t)1)) ? "parts of which not so many go side by side" : (compose::launches(plan, groups, true) < compose::launches(plan, groups)) ? nullptr : "no like passes in a part that leave each other's images alone";
		case PLANES: case TURNED: return (0 != flat_room(&sized)) ? nullptr : unfit();
		default: return "a processor's way";
		}
#endif
	}

	/* The way that the next run takes, unless its images lie apart. */
	Way taken(void) const
	{
		if (RULES != way)
			return way;
#ifdef MRLANG_LINES_LIBRARY
		const size_t parts = plan.parts.size();
		const bool each = side_by_side(parts, 0, 1, true);

		return strip.any() ? STRIPS : (!in_turn.empty() && side_by_side(parts, before_turns(), 1, true)) ? COILS : in_slabs ? SLABS : (!in_folds.empty() && each) ? FOLDS
			: ((parts > 1) && (groups.size() == parts) && side_by_side(parts, (size_t)plan.work, 1, true)) ? PARTS : PASSES;
#else
		return (0 != flat_room()) ? PLANES : LAUNCHES;
#endif
	}

	/* What it is called. */
	std::string named(void) const;

	/* The numbers that `sized` may be of a way: any launch from one part to all of them. */
	static std::vector<int64_t> numbers_of(Way way, const compose::Plan& plan)
	{
		std::vector<int64_t> all;
#ifndef MRLANG_LINES_LIBRARY
		const int64_t parts = (int64_t)plan.parts.size();

		if (LAUNCHES == way) {

			for (int64_t n = 1; n < parts; n *= 2)
				all.push_back(n);

			all.push_back(parts);
		}

		if (IMAGES == way) {

			all.push_back(0);

			for (int64_t n = 2; n < parts; n *= 2)
				all.push_back(n);

			if (parts > 1)
				all.push_back(parts);
		}

		if (((PLANES == way) || (TURNED == way)) && !compose::planes(plan).empty())
			for (const size_t columns : mrlang::planes::COLUMNS)
				all.push_back((int64_t)columns);
#endif
		return all.empty() ? std::vector<int64_t>{ 0 } : all;
	}

	/* What its launches read, write and transform (score.h), none where the card does not tell
	 * enough, and for a processor. */
	std::optional<std::vector<mrlang::counts::Pass>> counted(void) const
	{
#ifdef MRLANG_LINES_LIBRARY
		return {};
#else
		/* How long samples off the grid take is not known here: it is not said to be nothing. */
		for (const compose::Part& part : plan.parts)
			for (const compose::Pass& p : part.passes)
				if (compose::Pass::CALL == p.kind)
					return {};

		mrlang::score::Room room;
		int device = 0, bytes = 0;

		room.processors = (double)processors();
		room.tile = [](int64_t P, int axis) { return (int64_t)((2 == axis) ? row_tile_of((unsigned)P) : tile_of((unsigned)P)); };
		room.most = MRLANG_LINES_MOST;
		room.rows = MRLANG_ANY_MOST;

		if ((cudaSuccess == cudaGetDevice(&device)) && (cudaSuccess == cudaDeviceGetAttribute(&bytes, cudaDevAttrReservedSharedMemoryPerBlock, device)))
			room.reserved = (double)bytes;
		else
			cudaGetLastError();

		if ((PLANES != taken()) && !flatly())
			return mrlang::score::launches(plan, groups, room, IMAGES == way);

		int64_t columns = 0;

		flat_room(&columns);
		return mrlang::score::in_planes(plan, planes, room, (size_t)columns, TURNED == way);
#endif
	}

	/* Entries of memory that a run takes beside its input and output. */
	int64_t takes(void) const
	{
#ifdef MRLANG_LINES_LIBRARY
		const int64_t threads = std::min((int64_t)threads_of(), std::max((int64_t)plan.parts.size(), (int64_t)1));

		switch (taken()) {
		case STRIPS: case THIN: return held() * (int64_t)threads_of();
		case SLABS: return (int64_t)slab() * (int64_t)threads_of();
		case COILS: case FOLDS: return held() * threads;
		case PLACES: return (room_of_places() + one->held()) * std::min((int64_t)threads_of(), around[1]);
		case PARTS: return (held() + (meets() ? (int64_t)written() : 0)) * threads;
		default: return held();
		}
#else
		const int64_t room = (may(PLANES) || flatly()) ? flat_room() : 0;

		return (0 != room) ? room : held();
#endif
	}
};

static const char* const way_names[Any::WAYS] = { "", "strips", "thin strips", "coils", "slabs", "folds", "parts", "passes", "places", "planes", "launches", "images", "turned" };

static std::string way_name(Any::Way way, int64_t many) { return way_names[way] + ((0 != many) ? " " + std::to_string(many) : std::string()); }

std::string Any::named(void) const
{
	const Way w = taken();
	int64_t n = 0;
#ifndef MRLANG_LINES_LIBRARY
	if ((PLANES == w) || (TURNED == w))
		flat_room(&n);
	else if (LAUNCHES == w)
		n = largest();
	else if ((IMAGES == w) && (largest() > 1))
		n = largest();
#endif
	return way_name(w, n);
}

static bool takes_length(int64_t P, int axis)
{
	Length l;

	return (P < (1 << 15)) && length_of((unsigned)P, &l, 0) && ((2 == axis) ? (0 != row_tile_of((unsigned)P)) : (0 != tile_of((unsigned)P)));
}

static bool takes_group(int64_t P, int64_t count, int axis)
{
	const unsigned lines = (unsigned)count * ((2 == axis) ? 1 : mrlang::planes::BESIDE);

	return (count <= MRLANG_LINES_MOST) && (shared_of((unsigned)P, lines) <= MRLANG_LINES_SHARED);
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

static compose::Limits limits_of(void)
{
	compose::Limits all = { MRLANG_ANY_MOST, MRLANG_LISTED, takes_length, takes_group, cut, !MRLANG_ANY_TABLES, !MRLANG_ANY_TABLES, MRLANG_ANY_TABLES, MRLANG_ANY_TABLES, true };

	all.groups = all.listed = all.halves = all.orders = MRLANG_ANY_TABLES;
	all.calls = true;
	all.firsts = !MRLANG_ANY_TABLES;	/* asked for at every value, they cost all kernels of a card registers */
	return all;
}

static void said(const Any& any, int64_t* found)
{
	found[0] = (int64_t)any.plan.parts.size();
	found[1] = (int64_t)compose::detail::passes_of(any.plan);
	found[2] = any.takes() + any.called_with();
	found[3] = 0;
	found[4] = compose::moved(any.plan);

#ifdef MRLANG_LINES_LIBRARY
	if (any.one) {

		found[1] = (int64_t)compose::detail::passes_of(any.one->plan);
		/* What lies between the passes of a place stays in the cache of a core that has room for it. */
		const int64_t beside = 8 * (any.room_of_places() + any.one->held());

		found[4] = any.around[1] * compose::moved(any.one->plan, beside <= mrlang::core_cache());
	}
#else
	if (Any::PLANES == any.taken()) {	/* all that lies between the passes stays in the cache */

		found[3] = (int64_t)any.planes.size();
		found[4] = compose::moved(any.plan, true);
		return;
	}
#endif
	found[3] = compose::launches(any.plan, any.groups, Any::IMAGES == any.taken());
}

/* The passes of a product of `count` factors (compose.h), or null: `found` says how many
 * parts, passes, entries of working memory, launches on a card and bytes read and written;
 * `why` why there are none. */
extern "C" void* mrlang_lines_any(const compose::Factor* factors, int64_t count, int64_t* found, const char** why)
{
	std::unique_ptr<Any> any(new (std::nothrow) Any{ { factors, factors + count } });

	if (!any)
		return nullptr;

	any->plan = compose::plan(factors, count, limits_of());
	*why = any->plan.why;

	if (!any->plan.good)
		return nullptr;

	any->settle(Any::RULES);
	said(*any, found);
	return any.release();
}

/* The way `way` through a plan, or null: `why` it has none. */
static std::unique_ptr<Any> way_through(const compose::Factor* factors, int64_t count, const compose::Plan& plan, Any::Way way, int64_t many, const char** why)
{
	std::unique_ptr<Any> any(new Any{ { factors, factors + count } });

	any->plan = plan;
	*why = any->settle(way, many);

	if (nullptr != *why)
		any.reset();

	return any;
}

/* The way of a name that `mrlang_lines_any_ways` lists, as `mrlang_lines_any` gives one, or null:
 * nothing takes its place. */
extern "C" void* mrlang_lines_any_named(const compose::Factor* factors, int64_t count, const char* name, int64_t* found, const char** why)
{
	const std::string all = name;
	const size_t at = all.rfind(" / ");

	*why = "no way of that name";

	for (int k = 1; (std::string::npos != at) && (k < Any::WAYS); k++) {

		/* A number behind it, if any (`Any::sized`). */
		const std::string said_way = all.substr(at + 3), word = way_names[k];
		int64_t many = 0;

		if (0 != said_way.compare(0, word.size(), word))
			continue;

		if (said_way != word) {

			many = strtoll(said_way.c_str() + word.size(), nullptr, 10);

			if ((many < 1) || (way_name((Any::Way)k, many) != said_way))
				continue;
		}

		/* That by the rules is there at once. */
		compose::Plan plan = compose::plan(factors, count, limits_of());

		if (!plan.good || (compose::name_of(plan) != all.substr(0, at)))
			plan = compose::plan(factors, count, limits_of(), all.substr(0, at));

		if (!plan.good) {

			*why = plan.why;
			return nullptr;
		}

		std::unique_ptr<Any> any = way_through(factors, count, plan, (Any::Way)k, many, why);

		if (any)
			said(*any, found);

		return any.release();
	}

	return nullptr;
}

/* Every way through a product: the plans of compose.h, each with the ways that threads or blocks
 * can go through it, the one by the rules first.  The rest, without `lacking` not listed, are
 * those there is no kernel for or that a plan does not have, with the reason. */
struct AnyWay {

	std::string name;
	const char* why;	/* null: it can run */
	int64_t found[5];
	std::unique_ptr<Any> any;
};

extern "C" void* mrlang_lines_any_ways(const compose::Factor* factors, int64_t count, int lacking, int64_t* many)
{
	auto* const all = new std::vector<AnyWay>();
	std::vector<compose::Candidate> plans = compose::plans(factors, count, limits_of(), 0 != lacking);

	/* Of two that a name does not tell apart it means the one by the rules, or neither. */
	std::map<std::string, size_t> named;

	for (const compose::Candidate& c : plans)
		named[c.name] += (compose::Candidate::ELIGIBLE == c.state) ? 1 : 0;

	for (compose::Candidate& c : plans) {

		if ((compose::Candidate::ELIGIBLE == c.state) && !c.chosen && (named[c.name] > 1)) {

			c.state = compose::Candidate::NOT_REPRESENTABLE;
			c.plan.why = "a name that two plans have";
		}

		if (compose::Candidate::ELIGIBLE != c.state) {

			if (0 != lacking)
				all->push_back({ c.name, c.plan.why, {}, nullptr });

			continue;
		}

		const auto add = [&](Any::Way way, int64_t n) {

			AnyWay one = { std::string(), nullptr, {}, nullptr };

			one.any = way_through(factors, count, c.plan, way, n, &one.why);
			one.name = c.name + " / " + (one.any ? one.any->named() : way_name(way, n));

			if (one.any)
				said(*one.any, one.found);

			if ((one.any || (0 != lacking)) && std::none_of(all->begin(), all->end(), [&](const AnyWay& other) { return other.name == one.name; }))
				all->push_back(std::move(one));
		};

		/* The way that the rules take, by its own name, then the others. */
		if (c.chosen) {

			const char* why;
			const auto rules = way_through(factors, count, c.plan, Any::RULES, 0, &why);
			const std::string name = rules->named();
			const size_t at = name.find(' ');

			add(rules->taken(), (std::string::npos == at) ? 0 : strtoll(name.c_str() + at, nullptr, 10));
		}

		for (int k = 1; k < Any::WAYS; k++) {

			const Any::Way way = (Any::Way)k;
#ifdef MRLANG_LINES_LIBRARY
			if (way >= Any::PLANES)
				continue;
#else
			if (way < Any::PLANES)
				continue;
#endif
			if ((Any::PLACES == way) && !c.chosen)	/* their passes are not those of this plan */
				continue;

			for (const int64_t n : Any::numbers_of(way, c.plan))
				add(way, n);
		}
	}

	*many = (int64_t)all->size();
	return all;
}

/* What `mrlang_lines_any` says, of way `k`, and its name; null: `why` it cannot run. */
extern "C" const char* mrlang_lines_any_way(const void* ways, int64_t k, int64_t* found, const char** why)
{
	const AnyWay& one = (*static_cast<const std::vector<AnyWay>*>(ways))[(size_t)k];

	std::copy(one.found, one.found + 5, found);
	*why = one.why;
	return one.name.c_str();
}

/* Way `k` itself, as `mrlang_lines_any` gives one, or null. */
extern "C" void* mrlang_lines_any_take(void* ways, int64_t k) { return (*static_cast<std::vector<AnyWay>*>(ways))[(size_t)k].any.release(); }

extern "C" void mrlang_lines_any_ways_drop(void* ways) { delete static_cast<std::vector<AnyWay>*>(ways); }

/* What the launches of `any` do, the fields of `counts::Pass` in their order, one row each: how
 * many there are, of which `most` are written, or -1 if that is not known. */
extern "C" int64_t mrlang_lines_any_counts(const void* any, double* rows, int64_t most)
{
	const auto all = static_cast<const Any*>(any)->counted();

	if (!all)
		return -1;

	for (int64_t k = 0; k < std::min(most, (int64_t)all->size()); k++) {

		const mrlang::counts::Pass& p = (*all)[(size_t)k];
		const double row[] = { p.moved, p.work, p.flight, (double)p.calls, p.library ? 1. : 0., p.apart ? 1. : 0., p.points, p.folds, p.meanwhile ? 1. : 0., p.again, p.fill };

		std::copy(std::begin(row), std::end(row), rows + k * (int64_t)std::size(row));
	}

	return (int64_t)all->size();
}

#ifdef MRLANG_LINES_LIBRARY
/* Places after one another (`mrlang_lines_any_few_v2`), each with the arrays that are its own. */
static int row(const Any* a, const cplx* src, cplx* dst, int64_t places, int64_t from, bool keep)
{
	if (a->packs.size() != a->moves.size())	/* nobody said which places */
		return 1;

	const int64_t image = a->plan.inputs * a->plan.input[0] * a->plan.input[1] * a->plan.input[2];
	std::atomic<int> bad{ 0 };

	const auto run = [&](size_t begin, size_t end) {

		static thread_local std::vector<const char*> here;
		const std::vector<const char*>* const before = arrays_here();

		here.resize(a->moves.size());
		arrays_here() = &here;

		for (size_t p = begin; p < end; p++) {

			for (size_t k = 0; k < here.size(); k++)
				here[k] = a->given[k] + (from + (int64_t)p) * a->moves[k].next();

			if (const int code = a->run(src + (int64_t)p * image, dst + (int64_t)p * image, keep))
				bad = code;
		}

		arrays_here() = before;
	};

	/* A thread takes whole places, where there are enough for all. */
	if (places < threads_of())
		run(0, (size_t)places);
	else
		over_threads((size_t)places, run);

	return bad;
}
#endif

extern "C" int mrlang_lines_any_run(const void* any, const void* src, void* dst, int adds)
{
#ifdef MRLANG_LINES_LIBRARY
	if (const Any* const a = static_cast<const Any*>(any); 0 != a->places)
		return row(a, (const cplx*)src, (cplx*)dst, a->places, 0, 0 != adds);
#endif
	return static_cast<const Any*>(any)->run((const cplx*)src, (cplx*)dst, 0 != adds);
}

#ifdef MRLANG_LINES_LIBRARY
/* The same, called as a line kernel is, with the settings of one: the passes are its only
 * number between the two arrays. */
extern "C" int mrlang_lines_any_call(const void* src, const void*, int64_t any, void* dst, void*)
{
	if (queried())
		return ABLE | ADDS;

	return mrlang_lines_any_run((const void*)any, src, dst, keeps());
}

#define MRLANG_ANY_MOVES 6

/* The passes of one of the places along the first axis of the image, for `mrlang_lines_any_places`
 * (runtime/common/cut.h), or null: `why` there are none.  `data`: the arrays of the first place that
 * are told with the run, null for the one that is gathered, `steps`: bytes to those of the next,
 * `count` of them. */
extern "C" void* mrlang_lines_any_cut(const void* any, const char* gathered, const char* dropped,
		const char** data, int64_t* steps, int64_t* count, int64_t* found, const char** why)
{
	const compose::Cut c = compose::cut(static_cast<const Any*>(any)->factors, 0, 1, gathered, dropped);

	*why = c.why ? c.why : c.moves.size() > MRLANG_ANY_MOVES ? "too many arrays" : nullptr;

	if (*why)
		return nullptr;

	*count = (int64_t)c.moves.size();

	for (size_t k = 0; k < c.moves.size(); k++) {

		data[k] = c.moves[k].data;
		steps[k] = c.moves[k].step;
	}

	return mrlang_lines_any(c.factors.data(), (int64_t)c.factors.size(), found, why);
}

/* The same for a product in which every place along the first axis of the image is a problem of its
 * own: the passes of all `places`, and those of one, whose arrays `w` are told with the run.  One
 * that is null was gathered for this place: `gathered`, which begins like a memref. */
extern "C" int mrlang_lines_any_places(const void* src, const void*, void* dst, void*, int64_t places, int64_t all, int64_t one,
		const char* w0, const char* w1, const char* w2, const char* w3, const char* w4, const char* w5, const char* gathered)
{
	if (queried())
		return ABLE | ADDS;

	if (1 != places)
		return mrlang_lines_any_run((const void*)all, src, dst, keeps());

	static thread_local std::vector<const char*> here(MRLANG_ANY_MOVES);
	const char* const told[MRLANG_ANY_MOVES] = { w0, w1, w2, w3, w4, w5 };

	for (int k = 0; k < MRLANG_ANY_MOVES; k++)
		here[k] = told[k] ? told[k] : gathered;

	arrays_here() = &here;
	const int bad = mrlang_lines_any_run((const void*)one, src, dst, keeps());
	arrays_here() = nullptr;

	return bad;
}
#else
/* The same on a card, where the loop of a solver starts it as it starts a line kernel (`LINES`,
 * runtime/solvers.h), with what it asks of the last store (`Ends`). */
extern "C" int mrlang_lines_any_step(const void* src, const void*, int64_t any, void* dst, void*)
{
	return queried() ? ABLE : mrlang_lines_any_run((const void*)any, src, dst, 0);
}
#endif

/* For the runs from now on: the numbers of `Factor::RAMP`, three a row, the arrays that were
 * numbered (`compose::TOLD`), and whether they may write over their input. */
extern "C" void mrlang_lines_any_given(void* any, const double* numbers, int64_t rows, const void* const* arrays, int64_t count, int spends)
{
	Any& a = *static_cast<Any*>(any);

	a.numbers.assign(numbers, numbers + 3 * rows);
	a.given.assign((const char* const*)arrays, (const char* const*)arrays + count);
	a.spends = 0 != spends;
}

#ifdef MRLANG_LINES_LIBRARY
/* The weights of so many places, made in full from the numbers of each. */
static void make_whole(const compose::Cut::Move& m, int64_t first, int64_t places, char* to)
{
	const int64_t images = m.images(), rows = m.rows() / images;
	const uint64_t all = ++Expanding::runs();

	over_threads((size_t)(places * images), [&](size_t begin, size_t end) {

		Array<cplx> numbers((size_t)m.bytes() / sizeof(cplx));

		Expanding::within() = all;

		for (int64_t at = (int64_t)begin; at < (int64_t)end; at++) {

			const int64_t image = at % images;
			char* const own = (char*)numbers.data();

			m.pack(first + at / images, 1, own, image * rows, (image + 1) * rows);
			Expanding::alone() = ++Expanding::runs();
			Expanding::mine().whole(Boxed{ own + image * (m.bytes() / images), m.rest, m.n }, (cplx*)(to + at * m.image()));
		}

		Expanding::alone() = 0;
	});
}
#endif

/* From now on the passes of `mrlang_lines_any_few_v2` are those of the places from `first` on.
 * `others`, `count` of them, are there already, as the terms of a sum before this one: weights
 * that they have packed are read there, for as long as they stay at these places. */
extern "C" int mrlang_lines_any_at_v2(void* any, int64_t first, const void* const* others, int64_t count)
{
	Any& a = *static_cast<Any*>(any);

	a.given.resize(a.moves.size());
#ifdef MRLANG_LINES_LIBRARY
	a.packs.resize(a.moves.size());
#endif
	for (size_t k = 0; k < a.moves.size(); k++) {

		const compose::Cut::Move& m = a.moves[k];

		a.given[k] = m.data + first * m.step;
#ifdef MRLANG_LINES_LIBRARY
		if (0 == m.entry)
			continue;

		/* What all places share is packed once. */
		const int64_t places = (0 != m.step) ? a.places : 1;
		const bool there = (0 == m.step) && !a.packs[k].empty();
		const char* same = nullptr;

		for (int64_t o = 0; !there && !same && (o < count); o++) {

			const Any& b = *static_cast<const Any*>(others[o]);

			for (size_t j = 0; (b.packed == first) && (b.places == a.places) && !same && (j < b.packs.size()); j++)
				if (!b.packs[j].empty() && b.moves[j].alike(m))
					same = b.packs[j].data();
		}

		if (same) {

			a.packs[k] = {};
			a.given[k] = same;
			continue;
		}

		a.packs[k].resize((size_t)(places * m.images() * m.image()));

		char* const to = a.packs[k].data();

		a.given[k] = to;

		if (there)
			continue;

		if (m.whole()) {

			make_whole(m, first, places, to);
			continue;
		}

		over_threads((size_t)m.rows(), [&](size_t begin, size_t end) {

			m.pack(first, places, to, (int64_t)begin, (int64_t)end);
		});
#endif
	}
#ifdef MRLANG_LINES_LIBRARY
	a.packed = first;
#endif

	return 0;
}

/* The passes of `size` neighbours along `axis` of the image, where no factor looks from one place
 * to another (runtime/common/cut.h), or null: `why` there are none.  `mrlang_lines_any_at_v2` says
 * which; on a card they are the first ones until then.  A card runs them together, on an image whose axes lie as they
 * did, and reads the weights where they are.  A processor has the places in front, and runs one
 * after the other (`mrlang_lines_any_row`), whose weights stay in its cache.  Those that are made
 * it makes once for all runs on the same places, where they take no more than `most` bytes. */
extern "C" void* mrlang_lines_any_few_v2(const void* any, int64_t axis, int64_t size, int64_t most, int64_t* found, const char** why)
{
#ifdef MRLANG_LINES_LIBRARY
	const auto places = [&](bool whole) { return compose::cut(static_cast<const Any*>(any)->factors, axis, 1, nullptr, nullptr, true, whole); };
	const auto bytes = [&](const compose::Cut& all) {

		return std::accumulate(all.moves.begin(), all.moves.end(), (int64_t)0, [&](int64_t sum, const compose::Cut::Move& m) {

			return sum + (m.whole() ? size * m.images() * m.image() : 0);
		});
	};
	compose::Cut c = places(0 < most);

	if (bytes(c) > most)
		c = places(false);
#else
	const compose::Cut c = compose::cut(static_cast<const Any*>(any)->factors, axis, size);
#endif
	*why = c.why;

	void* const few = c.why ? nullptr : mrlang_lines_any(c.factors.data(), (int64_t)c.factors.size(), found, why);

	if (few) {

		static_cast<Any*>(few)->moves = c.moves;
		static_cast<Any*>(few)->places = size;
#ifndef MRLANG_LINES_LIBRARY
		mrlang_lines_any_at_v2(few, 0, nullptr, 0);
#endif
	}

	return few;
}

#ifdef MRLANG_LINES_LIBRARY
/* Gives back what `mrlang_lines_any_at_v2` packed, until it is called again. */
extern "C" void mrlang_lines_any_rest(void* any) { static_cast<Any*>(any)->packs = {}, static_cast<Any*>(any)->packed = -1; }

/* So many of the places of `mrlang_lines_any_few_v2` from `from` on, each a problem of its own. */
extern "C" int mrlang_lines_any_row(const void* src, const void*, void* dst, void*, int64_t places, int64_t any, int64_t from)
{
	return queried() ? ABLE | ADDS : row((const Any*)any, (const cplx*)src, (cplx*)dst, places, from, keeps());
}
#endif

/* How many images `any` reads and writes, and whether each may lie at an address of its own
 * (`mrlang_lines_any_images`) in every way that a run may go: nothing is cleared or kept in the
 * output as a whole, and no plane is found by a distance from the first.  On a processor threads
 * add up in outputs of their own, and most ways want the images together. */
extern "C" int mrlang_lines_any_apart(const void* any, int64_t* images)
{
	const Any& a = *static_cast<const Any*>(any);

	images[0] = a.plan.inputs;
	images[1] = a.plan.outputs;
#ifdef MRLANG_LINES_LIBRARY
	return 0;
#else
	return !a.plan.clears && (a.plan.lodged < 0) && a.planes.empty() && !a.strip.any();
#endif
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
