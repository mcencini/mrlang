/* Any product as passes (any.cuh): the entries, and what a processor does with a run. */
#include "any.cuh"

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

/* y = x w, or added to y, for n neighbours; `s` entries from a weight to the next. */
template <unsigned KIND, bool ADDS>
void times(const cplx* __restrict x, const char* w, size_t s, cplx* __restrict y, size_t n)
{
	const auto loop = [&](auto at) {

		MRLANG_APART
		for (size_t i = 0; i < n; i++) {

			const cplx v = weighed(x[i], w, at(i), KIND);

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
void times(const cplx* x, const char* w, size_t s, unsigned kind, cplx* y, size_t n)
{
	switch (kind) {
	case 0: times<0, ADDS>(x, w, s, y, n); return;
	case 1: times<1, ADDS>(x, w, s, y, n); return;
	case 2: times<2, ADDS>(x, w, s, y, n); return;
	case 3: times<3, ADDS>(x, w, s, y, n); return;
	case 4: times<4, ADDS>(x, w, s, y, n); return;
	case 5: times<5, ADDS>(x, w, s, y, n); return;
	case 6: times<6, ADDS>(x, w, s, y, n); return;
	case compose::SQUARES: times<compose::SQUARES, ADDS>(x, w, s, y, n); return;
	case compose::BF16_SQUARES: times<compose::BF16_SQUARES, ADDS>(x, w, s, y, n); return;
	default: times<7, ADDS>(x, w, s, y, n);
	}
}

/* The weights of a list over a run of a row, in place. */
static void weigh(const List& l, unsigned image, unsigned a, unsigned b, unsigned c, cplx* v, size_t n)
{
	const Listed* const all[] = { &l.f0, &l.f1, &l.f2, &l.f3 };
	cplx t[MRLANG_LINES_RUN];

	for (size_t from = 0; (0 != l.n) && (from < n); from += MRLANG_LINES_RUN) {

		const size_t some = std::min(n - from, (size_t)MRLANG_LINES_RUN);

		for (unsigned k = 0; k < l.n; k++) {

			const Listed& f = *all[k];

			if (compose::AS_IT_IS == f.kind)
				continue;

			const size_t size = (size_t)compose::bytes_of(f.kind);
			const char* w = f.w + (ptrdiff_t)image * f.step + size * f.at(a, b, (unsigned)(c + from));

			memcpy(t, v + from, sizeof(cplx) * some);
			times<false>(t, w, f.s2, f.kind, v + from, some);
		}
	}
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

template <int AX>
void AnyLine<AX>::load_many(size_t g, size_t n, cplx* v) const
{
	const Kept k = kept<AX>(in, d1, d2, g, n);

	if (k.n != n)
		memset((void*)v, 0, sizeof(cplx) * n);

	if (0 == k.n)
		return;

	memcpy(v + k.before, in.p + in.at(k.a, k.b, k.c), sizeof(cplx) * k.n);
	weigh(in.w, 0, k.a, k.b, k.c, v + k.before, k.n);
}

template <int AX>
void AnyLine<AX>::store_many(size_t g, size_t n, const cplx* v) const
{
	const Kept k = kept<AX>(out, d1, d2, g, n);
	cplx t[MRLANG_LINES_RUN];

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

/* A row of a matrix times a run of the images, `S` apart, into `to`. */
static void row_times(const Table& m, unsigned i, unsigned count, size_t k, const cplx* v, size_t S, cplx* to, size_t n)
{
	memset((void*)to, 0, sizeof(cplx) * n);

	for (unsigned j = 0; (Table::NOWHERE != k) && (j < count); j++) {

		unsigned kind = m.kind;
		ptrdiff_t at = (ptrdiff_t)i * m.row + (ptrdiff_t)j * m.column;

		if (0 != m.packed) {

			const unsigned lo = std::min(i, j), hi = std::max(i, j);

			at = (ptrdiff_t)(lo + hi * (hi + 1) / 2) * m.row;
			kind = (i > j) ? compose::conjugate(kind) : kind;
		}

		times<true>(v + j * S, m.p + at + (ptrdiff_t)k * (ptrdiff_t)compose::bytes_of(kind), m.along(), kind, to, n);
	}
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

/* `count` samples, or places that have some; what lies behind the table's axes in runs. */
static bool pick(const AnyPick& op, size_t count)
{
	const size_t R = MRLANG_LINES_RUN;
	const size_t row = op.rest.n2.n, rows = op.each.n / row;

	over_threads(count, [&](size_t begin, size_t end) {

		if (1 == op.each.n) {

			for (size_t g = begin; g < end; g++)
				op.store(g, 0);

			return;
		}

		cplx v[R], t[R];

		for (size_t which = begin; which < end; which++)
			for (size_t at = 0; at < rows; at++)
				for (size_t from = 0; from < row; from += R) {

					const size_t some = std::min(R, row - from);
					unsigned a, b, c, i, j, k;

					op.rest.at(at * row + from, a, b, c);

					const auto read = [&](size_t of, const Places& places, cplx* to) {

						places.at(of, i, j, k);
						memcpy((void*)to, op.in.p + op.in.at(a + i, b + j, c + k), sizeof(cplx) * some);
						weigh(op.in.w, 0, a + i, b + j, c + k, to, some);
					};

					if (0 != op.forward) {

						if (op.place[which] >= 0)
							read((size_t)op.place[which], op.grid, v);
						else
							memset((void*)v, 0, sizeof(cplx) * some);

						op.samples.at(which, i, j, k);

					} else {

						read((size_t)op.entries[op.start[which]], op.samples, v);

						for (int e = op.start[which] + 1; e < op.start[which + 1]; e++) {

							read((size_t)op.entries[e], op.samples, t);

							for (size_t l = 0; l < some; l++)
								v[l] = cadd(v[l], t[l]);
						}

						op.grid.at((size_t)op.reached[which], i, j, k);
					}

					weigh(op.out.w, 0, a + i, b + j, c + k, v, some);
					write(op.out.p + op.out.at(a + i, b + j, c + k), v, op.scale, 0 != op.out.adds, some);
				}
	});

	return true;
}

#else

static void zero(const AnyZero& op, const size_t* n) { pass_each(n[0] * n[1] * n[2], op, stream()); }
static bool pick(const AnyPick& op, size_t count) { return pass_each(count * op.each.n, op, stream()); }
static bool is_wide(size_t count, size_t matrices, size_t rows)
{
	return (count > MRLANG_LINES_MOST) || ((1 == matrices) && (rows > MRLANG_LINES_MOST));
}

/* Items as `Many` has them. */
struct Beside {

	unsigned items, coils;
};

template <class Op>
static Many<Op> many(const Op& a, const Op& b, Beside n) { return Many<Op>(a, b, n.items, n.coils); }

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

static bool list(const std::vector<compose::Weight>& w, List* l)
{
	*l = List{};
	l->n = (unsigned)w.size();

	if (w.size() > MRLANG_LISTED)
		return false;

	Listed* const all[] = { &l->f0, &l->f1, &l->f2, &l->f3 };

	for (size_t k = 0; k < w.size(); k++)
		*all[k] = Listed{ w[k].data, (ptrdiff_t)w[k].step, (unsigned)w[k].s[0], (unsigned)w[k].s[1], (unsigned)w[k].s[2], w[k].number };

	return true;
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

struct Any {

	std::vector<compose::Factor> factors;
	compose::Plan plan;
	std::vector<compose::Group> groups;	/* parts that go together */

	/* Entries of working memory. */
	int64_t held(void) const
	{
		int64_t items = 1;

		for (const compose::Group& group : groups)
			items = std::max(items, group.items);

		return items * plan.work;
	}

	/* Where a pass of a part reads and writes; `dst` with `adds` in place of the output
	 * where a thread has its own. */
	bool sides(const compose::Pass& p, const compose::Part& part, const cplx* src, cplx* dst, bool adds, cplx* work, Side* side) const
	{
		const compose::Place* const places[2] = { &p.load, &p.store };

		for (unsigned k = 0; k < 2; k++) {

			const compose::Place& at = *places[k];
			const bool own = at.array >= 0;
			const compose::Triple& box = own ? part.arrays[at.array].box : (0 == k) ? plan.input : plan.output;
			const size_t size = (size_t)(box[0] * box[1] * box[2]);
			cplx* const base = own ? work + part.arrays[at.array].offset : (0 == k) ? (cplx*)src + plan.reads : dst + plan.writes;

			const compose::Triple& begin = (0 == k) ? p.first : p.then;

			side[k].p = base + (size_t)at.image * size + (size_t)((begin[0] * box[1] + begin[1]) * box[2] + begin[2]);
			side[k].image = (size_t)at.step * size;
			side[k].e1 = (unsigned)box[1];
			side[k].e2 = (unsigned)box[2];
			side[k].from = (unsigned)((0 == k) ? p.from : p.to);
			side[k].n = (unsigned)((0 == k) ? p.in : p.out)[p.axis];
			side[k].adds = at.adds || (adds && !own);

			if (!list(at.weights, &side[k].w))
				return false;
		}

		return true;
	}

	/* What lies in the middle of an innermost pass, or is all of one of its own. */
	template <class M>
	bool across(const compose::Pass& p, const Side* side, AcrossOf<M>* op) const
	{
		op->before = side[0].w;
		op->behind = side[1].w;

		if (!list(p.middle, &op->middle))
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

		return true;
	}

	/* Pass `which` of a group of parts, each with `plan.work` places of its own.  On a
	 * processor there is one part to a group. */
	bool run(size_t which, const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work) const
	{
		const compose::Part& part = plan.parts[(size_t)group.first];
		const compose::Pass& p = part.passes[which];
		const bool blended = !p.matrices.empty() && (nullptr != p.matrices[0].blend.data);
		cudaStream_t s = stream();
		Side side[2];

		if (!sides(p, part, src, dst, adds, work, side))
			return false;

#ifndef MRLANG_LINES_LIBRARY
		const compose::Part& after = plan.parts[(size_t)(group.first + (group.items > 1 ? 1 : 0))];
		const compose::Pass& next = after.passes[which];

		if ((group.items > 1) && ((compose::Pass::PICK == p.kind) || ((compose::Pass::MATRIX == p.kind) && (blended || is_wide((size_t)p.count, p.matrices.size(), (size_t)p.rows))))) {

			bool ok = true;

			for (int64_t i = 0; i < group.items; i++)
				ok = ok && run(which, { group.first + i, 1 }, src, dst, adds, work + i * plan.work);

			return ok;
		}

		Side other[2];

		if (!sides(next, after, src, dst, adds, work + (group.items > 1 ? plan.work : 0), other))
			return false;

		const bool one = (compose::Place::OUTPUT == p.store.array) && (p.store.image == next.store.image);
		const Beside beside = { one ? 1u : (unsigned)group.items, one ? (unsigned)group.items : 1u };
#endif

		const cplx scale = { p.scale[0], p.scale[1] };

		if (compose::Pass::LINE == p.kind) {

			const unsigned P = (unsigned)p.length;
			size_t d[3] = { (size_t)p.in[0], (size_t)p.in[1], (size_t)p.in[2] };
			Length l;

			d[p.axis] = P;

			if (!length_of(P, &l))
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
				return pass(m, l, op, s, rows, p.forward);
#else
				const auto ops = many(op, decltype(op){ other[0], other[1], d1, d2, scale, 0 }, beside);

				return by_length(l, [&](auto l) { return launch_any_strided(m, l, ops, s, rows, p.forward); });
#endif
			};

			return (0 == p.axis) ? strided(AnyLine<0>{ side[0], side[1], d1, d2, scale, 0 }, d[1])
					     : strided(AnyLine<1>{ side[0], side[1], d1, d2, scale, 0 }, d[0]);
		}

#ifdef MRLANG_LINES_CUBE
		if ((compose::Pass::SIDE == p.kind) || (compose::Pass::TURN == p.kind)) {

			Length first, rows;

			if (!length_of((unsigned)p.in[0], &first) || !length_of((unsigned)p.in[2], &rows))
				return false;

			const Cube m = { { (unsigned)p.in[0], (unsigned)p.in[1], (unsigned)p.in[2] }, (unsigned)p.cut[0], (unsigned)p.cut[1],
				p.centred ? 1u : 0u, Light{ rows }, Light{ first } };

			if (compose::Pass::SIDE == p.kind) {

				const auto ops = many(AnySide{ { side[0], side[1], m.P[1], m.P[2], scale, 0 } }, AnySide{ { other[0], other[1], m.P[1], m.P[2], scale, 0 } }, beside);

				return cube_rows(m.W, [&](auto w) {

					return p.forward ? launch_any_side<decltype(w)::value, true>(m, ops, s) : launch_any_side<decltype(w)::value, false>(m, ops, s);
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
		if (compose::Pass::PICK == p.kind) {

			const compose::Table& t = p.table;
			compose::Triple grid = p.grid, samples = p.samples, rest = p.in;

			for (int d = 0; d < 3; d++) {

				if ((t.begin <= d) && (d < t.end))
					rest[d] = 1;
				else
					grid[d] = samples[d] = 1;
			}

			const auto places = [](const compose::Triple& n) { return Places{ Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) }; };
			const AnyPick op{ side[0], side[1], t.place, t.reached, t.start, t.entries, places(grid), places(samples), places(rest),
				Divisor((unsigned)(rest[0] * rest[1] * rest[2])), p.forward ? 1u : 0u, scale };

			if (!p.forward && (0 == side[1].adds)) {

				const size_t n[3] = { (size_t)p.out[0], (size_t)p.out[1], (size_t)p.out[2] };

				zero(AnyZero{ side[1], Divisor((unsigned)n[1]), Divisor((unsigned)n[2]) }, n);
			}

			return pick(op, (size_t)(p.forward ? samples[0] * samples[1] * samples[2] : t.many));
		}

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

			if (!length_of((unsigned)p.length, &l))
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

	bool run(const compose::Group& group, const cplx* src, cplx* dst, bool adds, cplx* work) const
	{
		const size_t passes = plan.parts[(size_t)group.first].passes.size();

		for (size_t which = 0; which < passes; which++)
			if (!run(which, group, src, dst, adds, work))
				return false;

		return true;
	}

	size_t written(void) const { return (size_t)(plan.outputs * plan.output[0] * plan.output[1] * plan.output[2]); }

#ifdef MRLANG_LINES_LIBRARY
	/* Whether two parts write to one image. */
	bool meets(void) const
	{
		std::vector<int64_t> by((size_t)plan.outputs, -1);

		for (size_t k = 0; k < plan.parts.size(); k++)
			for (const compose::Pass& p : plan.parts[k].passes)
				for (int64_t c = 0; (compose::Place::OUTPUT == p.store.array) && (c < ((1 == p.matrices.size()) ? p.rows : p.count)); c++) {

					int64_t& was = by[(size_t)(p.store.image + c * p.store.step)];

					if ((was >= 0) && (was != (int64_t)k))
						return true;

					was = (int64_t)k;
				}

		return false;
	}
#endif

	/* `keep`: the answer is added to what the output holds. */
	int run(const cplx* src, cplx* dst, bool keep) const
	{
		bool ok = true;

#ifdef MRLANG_LINES_LIBRARY
		const size_t parts = plan.parts.size();

		/* Small images: a thread takes a part from the first pass to the last. */
		if ((parts > 1) && side_by_side(parts, (size_t)plan.work, 1, true)) {

			const bool sums = meets();

			if (!keep && (sums || plan.clears))
				memset((void*)dst, 0, sizeof(cplx) * written());

			ok = planes_apart(parts, (size_t)plan.work, dst, written(), sums, [&](size_t k, cplx* to, cplx* work) {

				return run(compose::Group{ (int64_t)k, 1 }, src, to, keep || sums, work);
			});

			return ran(ok);
		}
#endif
		cplx* const work = (cplx*)scratch(0, sizeof(cplx) * (size_t)std::max(held(), (int64_t)1));

		if (nullptr == work)
			return 2;

		if (!keep && plan.clears && (cudaSuccess != cudaMemsetAsync(dst, 0, sizeof(cplx) * written(), stream())))
			return 3;

		for (const compose::Group& group : groups)
			ok = ok && run(group, src, dst, keep, work);

		return ran(ok);
	}
};

static bool takes_length(int64_t P, int axis)
{
	Length l;

	return (P < (1 << 15)) && length_of((unsigned)P, &l) && ((2 == axis) ? (0 != row_tile_of((unsigned)P)) : (0 != tile_of((unsigned)P)));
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

/* The passes of a product of `count` factors (compose.h), or null: `found` says how many
 * parts, passes, entries of working memory, launches on a card and bytes read and written;
 * `why` why there are none. */
extern "C" void* mrlang_lines_any(const compose::Factor* factors, int64_t count, int64_t* found, const char** why)
{
	std::unique_ptr<Any> any(new (std::nothrow) Any{ { factors, factors + count }, {}, {} });

	if (!any)
		return nullptr;

	any->plan = compose::plan(factors, count, { MRLANG_ANY_MOST, MRLANG_LISTED, takes_length, takes_group, cut });
	*why = any->plan.why;

	if (!any->plan.good)
		return nullptr;

	found[0] = (int64_t)any->plan.parts.size();
	found[1] = 0;

#ifdef MRLANG_LINES_LIBRARY
	const int64_t together = 1;
#else
	/* As many as fill a launch, as for a stack of flat images. */
	const int64_t together = std::max((int64_t)1, (int64_t)(MRLANG_LINES_TOGETHER / (size_t)std::max(any->plan.work, (int64_t)1)));
#endif
	any->groups = compose::groups(any->plan, std::min(together, (int64_t)(1 << 15)));
	found[2] = any->held();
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

extern "C" void mrlang_lines_any_drop(void* any) { delete static_cast<Any*>(any); }

#endif
