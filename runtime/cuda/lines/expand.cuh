/* Weights that are made where they are used (`compose::Kernel`): a few complex numbers times a
 * matrix along each of the three axes, such as a coil's map from the centre of its spectrum,
 * 24 samples a side in place of 256.
 *
 * A processor makes the box of them that a pass reads, the places of a strip that a thread holds
 * in its cache, and then they are weights like any others: the pass and what it is made with know
 * nothing of each other, and the way in and the way out of a coil share a box.  Taken an axis at a
 * time, the last one the longest, as `kernels_to_maps` (src/mrlang/_coils.py, after bartorch's
 * ops/sense.c) does for a whole coil.
 *
 * Both halves of a transform's symmetry are used, for each matrix that has them:
 *
 *	columns c + j and c - j are conjugates, so the two take the sum and the difference of
 *	their numbers times a real and an imaginary part;
 *	rows c + p and c - p are too, so the parts of the one are those of the other, and only
 *	how they are put together differs.
 *
 * That leaves a quarter of the products: 24 real ones a place for 24 samples. */
#ifndef MRLANG_LINES_EXPAND_CUH
#define MRLANG_LINES_EXPAND_CUH

#include "any.cuh"

#ifdef MRLANG_LINES_LIBRARY

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace mrlang_lines MRLANG_LOCAL {

/* The rows of a matrix for the places from `from` on, a term for each pair of columns or
 * column alone: re(row, t) s_t + i im(row, t) d_t, with s and d the sum and the difference of
 * two numbers, or both the one. */
struct Terms {

	size_t n = 0, m = 0, pairs = 0, count = 0;
	std::vector<float> re, im;	/* (n, count) */
	std::vector<ptrdiff_t> mirror;	/* the row that is the conjugate of this, or -1 */

	Terms(const cplx* by, size_t from, size_t n_, size_t m_) : n(n_), m(m_)
	{
		const cplx one = { 1.f, 0.f };
		const size_t c = m / 2;
		const auto at = [&](size_t row, size_t k) { return (nullptr == by) ? one : by[(from + row) * m + k]; };
		float most = 0.f;

		for (size_t i = 0; i < n; i++)
			for (size_t k = 0; k < m; k++)
				most = std::max(most, std::fabs(at(i, k).x) + std::fabs(at(i, k).y));

		const float close = 1e-6f * most;
		const auto conjugates = [&](cplx a, cplx b) { return (std::fabs(a.x - b.x) <= close) && (std::fabs(a.y + b.y) <= close); };

		for (pairs = (m - 1) / 2; pairs > 0; pairs--) {

			bool all = true;

			for (size_t i = 0; all && (i < n); i++)
				for (size_t j = 1; all && (j <= pairs); j++)
					all = conjugates(at(i, c + j), at(i, c - j));

			if (all)
				break;
		}

		count = m - pairs;
		re.resize(n * count);
		im.resize(n * count);

		for (size_t i = 0; i < n; i++)
			for (size_t t = 0; t < count; t++) {

				const cplx v = at(i, column(t));

				re[i * count + t] = v.x;
				im[i * count + t] = v.y;
			}

		mirror.assign(n, -1);

		if (nullptr == by)
			return;

		/* The row where nothing turns, if it is one of these. */
		size_t centre = n;

		for (size_t i = 0; (n == centre) && (i < n); i++) {

			bool still = true;

			for (size_t k = 0; still && (k < m); k++)
				still = std::fabs(at(i, k).y) <= close;

			if (still && ((m < 2) || (at(i, c).x * at(i, c - 1).x >= 0.f)))
				centre = i;
		}

		for (size_t p = 1; (centre < n) && (p <= centre) && (centre + p < n); p++) {

			bool all = true;

			for (size_t k = 0; all && (k < m); k++)
				all = conjugates(at(centre + p, k), at(centre - p, k));

			if (all) {

				mirror[centre + p] = (ptrdiff_t)(centre - p);
				mirror[centre - p] = (ptrdiff_t)(centre + p);
			}
		}
	}

	/* The column of term t, the later one of a pair. */
	size_t column(size_t t) const { return (t <= pairs) ? m / 2 + t : (t < m - m / 2) ? m / 2 + t : t - (m - m / 2); }
	bool pair(size_t t) const { return (t > 0) && (t <= pairs); }

	/* `W` numbers of every column, the first of column k at `from(k)`, as the terms take them:
	 * all sums, then i times all differences. */
	template <class From>
	void take(const From& from, size_t W, float* s, float* d) const
	{
		for (size_t t = 0; t < count; t++, s += 2 * W, d += 2 * W) {

			const float* const __restrict a = (const float*)from(column(t));
			float* const __restrict to = s;
			float* const __restrict turned = d;

			if (!pair(t)) {

				MRLANG_LANES
				for (size_t w = 0; w < W; w++) {

					to[2 * w] = a[2 * w];
					to[2 * w + 1] = a[2 * w + 1];
					turned[2 * w] = -a[2 * w + 1];
					turned[2 * w + 1] = a[2 * w];
				}

				continue;
			}

			const float* const __restrict b = (const float*)from(m / 2 - t);

			MRLANG_LANES
			for (size_t w = 0; w < W; w++) {

				to[2 * w] = a[2 * w] + b[2 * w];
				to[2 * w + 1] = a[2 * w + 1] + b[2 * w + 1];
				turned[2 * w] = b[2 * w + 1] - a[2 * w + 1];
				turned[2 * w + 1] = a[2 * w] - b[2 * w];
			}
		}
	}

	/* The `W` numbers of row i of the product at `to(i)`, for all rows. */
	template <class To>
	void put(const float* s, const float* d, size_t W, const To& to) const
	{
		for (size_t i = 0; i < n; i++) {

			const ptrdiff_t j = mirror[i];

			if ((j >= 0) && ((size_t)j < i))	/* came with its mirror */
				continue;

			row(re.data() + i * count, im.data() + i * count, s, d, W, (float*)to(i), (j < 0) ? nullptr : (float*)to((size_t)j));
		}
	}

	/* As wide as a register: two for one are held in memory between the sums. */
#if defined(__AVX512F__)
	enum { LANES = 16 };
#elif defined(__AVX__)
	enum { LANES = 8 };
#else
	enum { LANES = 4 };
#endif
	enum { HELD = 4 };	/* registers for each of the two sums */
	typedef float Lane __attribute__((vector_size(4 * LANES)));

	static Lane of(const float* p)
	{
		Lane v;

		memcpy(&v, p, sizeof(v));
		return v;
	}

	void row(const float* a, const float* b, const float* s, const float* d, size_t W, float* to, float* other) const
	{
		const size_t all = 2 * W;
		size_t w = 0;

		for (; w + HELD * LANES <= all; w += HELD * LANES) {

			Lane p[HELD] = {}, q[HELD] = {};

			for (size_t t = 0; t < count; t++) {

				const float* const x = s + t * all + w;
				const float* const y = d + t * all + w;

				for (size_t h = 0; h < HELD; h++) {

					p[h] += a[t] * of(x + h * LANES);
					q[h] += b[t] * of(y + h * LANES);
				}
			}

			for (size_t h = 0; h < HELD; h++) {

				const Lane sum = p[h] + q[h], less = p[h] - q[h];

				memcpy(to + w + h * LANES, &sum, sizeof(sum));

				if (nullptr != other)
					memcpy(other + w + h * LANES, &less, sizeof(less));
			}
		}

		for (; w < all; w++) {

			float p = 0.f, q = 0.f;

			for (size_t t = 0; t < count; t++) {

				p += a[t] * s[t * all + w];
				q += b[t] * d[t * all + w];
			}

			to[w] = p + q;

			if (nullptr != other)
				other[w] = p - q;
		}
	}
};

/* Weights of one image for the places `n` from `kernel.from` on, one along an axis they do not
 * change along. */
struct Boxed {

	const char* data = nullptr;
	compose::Kernel kernel;
	compose::Triple n{};

	bool operator==(const Boxed& o) const { return (data == o.data) && (kernel == o.kernel) && (n == o.n); }
	size_t size(void) const { return (size_t)(n[0] * n[1] * n[2]); }
};

/* What a thread has made: the boxes of the pass it is at, and of the ones before as long as there
 * is room.  The numbers along the last axis are kept too, which all strips of a coil share. */
class Expanding {

	struct Box { Boxed what; std::vector<cplx> to; bool used; };

	std::vector<std::unique_ptr<Box>> boxes;
	Boxed lines_of;
	uint64_t run = 0;
	std::vector<cplx> lines, planes;
	std::vector<float> s, d, sums, differences;
	int termed = -1;	/* the outer axis whose terms the last two are */
	size_t pairs = 0;
	enum { PIECE = 128 };	/* of a row, whose terms lie in the first cache */

	/* (m0, m1, n2) from (m0, m1, m2). */
	void along_rows(const Boxed& b)
	{
		Boxed mine = b;

		mine.n[0] = mine.n[1] = 0;
		mine.kernel.from[0] = mine.kernel.from[1] = 0;

		if (mine == lines_of)
			return;

		const size_t W = (size_t)(b.kernel.m[0] * b.kernel.m[1]), n = (size_t)b.n[2], m = (size_t)b.kernel.m[2];
		const Terms t(( const cplx*)b.kernel.by[2], (size_t)b.kernel.from[2], n, m);
		const cplx* const core = (const cplx*)b.data;
		std::vector<cplx> turned(m * W), out(n * W);

		for (size_t w = 0; w < W; w++)
			for (size_t k = 0; k < m; k++)
				turned[k * W + w] = core[w * m + k];

		room(t.count * W);
		t.take([&](size_t k) { return turned.data() + k * W; }, W, s.data(), d.data());
		t.put(s.data(), d.data(), W, [&](size_t x) { return out.data() + x * W; });
		lines.resize(n * W);

		for (size_t x = 0; x < n; x++)
			for (size_t w = 0; w < W; w++)
				lines[w * n + x] = out[x * W + w];

		lines_of = mine;
		termed = -1;
	}

	void room(size_t many)
	{
		if (s.size() < 2 * many) {

			s.resize(2 * many);
			d.resize(2 * many);
		}
	}

	/* `lines` as the terms of outer axis `axis` take them, in pieces of a row, for all strips. */
	void along_terms(const Terms& t, int axis, const Boxed& b)
	{
		const size_t X = (size_t)b.n[2], m1 = (size_t)b.kernel.m[1], others = (size_t)b.kernel.m[1 - axis];

		if ((axis == termed) && (pairs == t.pairs))
			return;

		sums.resize(2 * others * t.count * X);
		differences.resize(sums.size());

		for (size_t o = 0; o < others; o++)
			for (size_t x = 0; x < X; x += PIECE) {

				const size_t at = 2 * t.count * (o * X + x);

				t.take([&](size_t k) { return lines.data() + ((0 == axis) ? k * m1 + o : o * m1 + k) * X + x; },
						std::min((size_t)PIECE, X - x), sums.data() + at, differences.data() + at);
			}

		termed = axis;
		pairs = t.pairs;
	}

	void make(const Boxed& b, cplx* out)
	{
		const size_t n[2] = { (size_t)b.n[0], (size_t)b.n[1] }, m[2] = { (size_t)b.kernel.m[0], (size_t)b.kernel.m[1] }, X = (size_t)b.n[2];
		const Terms by[2] = { { (const cplx*)b.kernel.by[0], (size_t)b.kernel.from[0], n[0], m[0] },
			{ (const cplx*)b.kernel.by[1], (size_t)b.kernel.from[1], n[1], m[1] } };
		/* The outer axis whose places take fewer products when it goes first. */
		const int first = (m[0] * n[1] * m[1] + n[0] * n[1] * m[0] < m[1] * n[0] * m[0] + n[0] * n[1] * m[1]) ? 1 : 0, last = 1 - first;

		along_rows(b);
		along_terms(by[first], first, b);
		planes.resize(m[last] * n[first] * X);
		room(by[last].count * PIECE);

		for (size_t k = 0; k < m[last]; k++)
			for (size_t x = 0; x < X; x += PIECE) {

				const size_t at = 2 * by[first].count * (k * X + x);

				by[first].put(sums.data() + at, differences.data() + at, std::min((size_t)PIECE, X - x),
						[&](size_t i) { return planes.data() + (i * m[last] + k) * X + x; });
			}

		for (size_t i = 0; i < n[first]; i++)
			for (size_t x = 0; x < X; x += PIECE) {

				const size_t W = std::min((size_t)PIECE, X - x);

				by[last].take([&](size_t k) { return planes.data() + (i * m[last] + k) * X + x; }, W, s.data(), d.data());
				by[last].put(s.data(), d.data(), W, [&](size_t j) { return out + ((0 == first) ? i * n[1] + j : j * n[1] + i) * X + x; });
			}
	}

public:
	/* Which run of a product this is: the numbers of the next one may be others, at the same
	 * place. */
	static std::atomic<uint64_t>& runs(void)
	{
		static std::atomic<uint64_t> now{ 1 };
		return now;
	}

	/* A thread goes on with other passes: none of what it has made is being read. */
	void begin(void)
	{
		if (const uint64_t now = runs(); now != run) {

			for (auto& box : boxes)
				box->what = Boxed{};

			lines_of = Boxed{};
			run = now;
		}

		for (auto& box : boxes)
			box->used = false;
	}

	/* `images` of them, `step` bytes apart as they are given, one behind the other. */
	const cplx* get(const Boxed& b, size_t images, ptrdiff_t step)
	{
		Boxed all = b;

		all.n[0] *= (int64_t)images;	/* what the box is told from: with its images */

		for (auto& box : boxes)
			if (box->what == all) {

				box->used = true;
				return box->to.data();
			}

		auto free = std::find_if(boxes.begin(), boxes.end(), [](const auto& box) { return !box->used; });

		if ((boxes.size() < 2) || (boxes.end() == free)) {

			boxes.emplace_back(new Box{});
			free = boxes.end() - 1;
		}

		Box& to = **free;

		std::rotate(free, free + 1, boxes.end());	/* the one that was asked for longest ago comes first */
		to.used = true;
		to.what = Boxed{};
		to.to.resize(all.size());

		for (size_t i = 0; i < images; i++) {

			Boxed one = b;

			one.data += (ptrdiff_t)i * step;
			make(one, to.to.data() + i * b.size());
		}

		to.what = all;
		return to.to.data();
	}

	static Expanding& mine(void)
	{
		static thread_local Expanding all;
		return all;
	}
};

/* The weights `w` for the box `n` that a pass reads, made: complex ones like any others. */
inline Listed expanded(const compose::Weight& w, const compose::Triple& n, size_t images)
{
	Boxed b{ w.data, w.kernel, n };

	for (int d = 0; d < 3; d++)
		if (0 == w.s[(size_t)d])
			b.n[(size_t)d] = 1;

	const size_t many = (0 != w.step) ? images : 1;
	const cplx* const made = Expanding::mine().get(b, many, (ptrdiff_t)w.step);

	return Listed{ (const char*)made, (many > 1) ? (ptrdiff_t)(sizeof(cplx) * b.size()) : 0, (0 != w.s[0]) ? (unsigned)(b.n[1] * b.n[2]) : 0u,
		(0 != w.s[1]) ? (unsigned)b.n[2] : 0u, (0 != w.s[2]) ? 1u : 0u, compose::COMPLEX + (w.number & 1u) };
}

} // namespace mrlang_lines

#endif

#endif /* MRLANG_LINES_EXPAND_CUH */
