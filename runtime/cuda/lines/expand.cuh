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
#include <mutex>
#include <vector>

namespace mrlang_lines MRLANG_LOCAL {

/* The rows of a matrix for the places from `from` on, a term for each pair of columns or
 * column alone: re(row, t) s_t + i im(row, t) d_t, with s and d the sum and the difference of
 * two numbers, or both the one. */
struct Terms {

	size_t n = 0, m = 0, pairs = 0, count = 0;
	std::vector<float> re, im;	/* (n, count) */
	std::vector<ptrdiff_t> mirror;	/* the row that is the conjugate of this, or -1 */

	/* `only`: which rows, from `from` on, or null for the first `n_`. */
	Terms(const cplx* by, size_t from, size_t n_, size_t m_, size_t rows, const std::vector<unsigned>* only = nullptr) : n(n_), m(m_)
	{
		const cplx one = { 1.f, 0.f };
		const size_t c = m / 2;
		const auto which = [&](size_t row) { return (nullptr == only) ? row : (size_t)(*only)[row]; };
		const auto at = [&](size_t row, size_t k) { return (nullptr == by) ? one : by[(from + which(row)) * m + k]; };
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

		/* Rows as far before the middle one, where nothing turns, as behind it.  They go up. */
		for (size_t i = 0, j = n; i < n; i++) {

			const size_t a = from + which(i);

			if (a >= rows / 2)
				break;

			const size_t b = 2 * (rows / 2) - a;

			while ((j > 0) && (from + which(j - 1) > b))
				j--;

			if ((0 == j) || (from + which(j - 1) != b))
				continue;

			bool all = true;

			for (size_t k = 0; all && (k < m); k++)
				all = conjugates(at(i, k), at(j - 1, k));

			if (all) {

				mirror[i] = (ptrdiff_t)(j - 1);
				mirror[j - 1] = (ptrdiff_t)i;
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
	uint64_t only = 0;	/* some places alone (`Expanding::only`), which ones */

	bool operator==(const Boxed& o) const { return (data == o.data) && (kernel == o.kernel) && (n == o.n) && (only == o.only); }
	size_t size(void) const { return (size_t)(n[0] * n[1] * n[2]); }
};

/* The numbers of one image along the last axis, as the terms of outer axis `first` take them, in
 * pieces of a row whose terms lie in the first cache.  All boxes of an image need them, whatever
 * thread makes them, and they are few: 1 MiB for 24^3 numbers and rows of 256. */
struct Lines {

	enum { PIECE = 128 };

	Boxed what;
	int first;
	size_t pairs;
	uint64_t run;	/* of which run: a thread that has no work holds those of an earlier one */
	std::once_flag once;
	std::vector<float> sums, differences;

	Lines(const Boxed& b, int first_, size_t pairs_, uint64_t run_) : what(b), first(first_), pairs(pairs_), run(run_) {}

	bool is(const Boxed& b, int axis, size_t with, uint64_t now) const { return (what == b) && (first == axis) && (pairs == with) && (run == now); }

	void make(const Terms& t)
	{
		const size_t m1 = (size_t)what.kernel.m[1], others = (size_t)what.kernel.m[1 - first], X = (size_t)what.n[2];
		const size_t W = (size_t)what.kernel.m[0] * m1, m = (size_t)what.kernel.m[2];
		const Terms by((const cplx*)what.kernel.by[2], (size_t)what.kernel.from[2], X, m, (size_t)what.kernel.of[2]);
		const cplx* const core = (const cplx*)what.data;
		std::vector<cplx> turned(std::max(m, X) * W), rows(X * W);
		std::vector<float> s(2 * by.count * W), d(2 * by.count * W);

		for (size_t w = 0; w < W; w++)
			for (size_t k = 0; k < m; k++)
				turned[k * W + w] = core[w * m + k];

		by.take([&](size_t k) { return turned.data() + k * W; }, W, s.data(), d.data());
		by.put(s.data(), d.data(), W, [&](size_t x) { return turned.data() + x * W; });

		for (size_t x = 0; x < X; x++)
			for (size_t w = 0; w < W; w++)
				rows[w * X + x] = turned[x * W + w];

		sums.resize(2 * others * t.count * X);
		differences.resize(sums.size());

		for (size_t o = 0; o < others; o++)
			for (size_t x = 0; x < X; x += PIECE) {

				const size_t at = 2 * t.count * (o * X + x);

				t.take([&](size_t k) { return rows.data() + ((0 == first) ? k * m1 + o : o * m1 + k) * X + x; },
						std::min((size_t)PIECE, X - x), sums.data() + at, differences.data() + at);
			}
	}
};

/* What a thread has made: the boxes of the pass it is at, and of the ones before as long as there
 * is room. */
class Expanding {

	/* Those of `images` images, whose numbers lie `step` bytes apart. */
	struct Box { Boxed what; size_t images; ptrdiff_t step; std::vector<cplx> to; bool used; };

	std::vector<std::unique_ptr<Box>> boxes;
	std::vector<std::shared_ptr<Lines>> lines;	/* of the images it was at last */
	size_t items = 1;	/* so many */
	uint64_t run = 0;
	bool asked = false;	/* only what there would be: nothing is made */
	std::vector<cplx> planes;
	std::vector<float> s, d;

	/* Some places alone: which ones, going up, and which of them each place is. */
	std::vector<unsigned> some[2], place[2];
	uint64_t which = 0;	/* a number of their own; 0: all places */

	/* Those of a box, which other threads may have made. */
	const Lines& along_rows(const Boxed& b, const Terms& t, int first)
	{
		Boxed mine = b;

		mine.n[0] = mine.n[1] = 0;
		mine.kernel.from[0] = mine.kernel.from[1] = 0;
		mine.only = 0;

		const auto same = [&](const std::shared_ptr<Lines>& l) { return l && l->is(mine, first, t.pairs, run); };
		const auto own = std::find_if(lines.begin(), lines.end(), same);

		if (lines.end() != own)
			return **own;

		static std::mutex lock;
		static std::vector<std::weak_ptr<Lines>> all;
		std::shared_ptr<Lines> found;

		while (lines.size() >= items)
			lines.erase(lines.begin());

		{
			const std::lock_guard<std::mutex> held(lock);

			for (size_t k = 0; k < all.size();) {

				const std::shared_ptr<Lines> l = all[k].lock();

				if (!l) {

					all[k] = all.back();
					all.pop_back();
					continue;
				}

				if (same(l))
					found = l;

				k++;
			}

			if (!found)
				all.push_back(found = std::make_shared<Lines>(mine, first, t.pairs, run));
		}

		std::call_once(found->once, [&] { found->make(t); });
		lines.push_back(found);
		return *found;
	}

	void room(size_t many)
	{
		if (s.size() < 2 * many) {

			s.resize(2 * many);
			d.resize(2 * many);
		}
	}

	void make(const Boxed& b, cplx* out)
	{
		const size_t n[2] = { (size_t)b.n[0], (size_t)b.n[1] }, m[2] = { (size_t)b.kernel.m[0], (size_t)b.kernel.m[1] }, X = (size_t)b.n[2];
		const Terms by[2] = { { (const cplx*)b.kernel.by[0], (size_t)b.kernel.from[0], n[0], m[0], (size_t)b.kernel.of[0], (0 != b.only) && !some[0].empty() ? &some[0] : nullptr },
			{ (const cplx*)b.kernel.by[1], (size_t)b.kernel.from[1], n[1], m[1], (size_t)b.kernel.of[1], (0 != b.only) && !some[1].empty() ? &some[1] : nullptr } };
		constexpr size_t PIECE = Lines::PIECE;
		/* The outer axis whose places take fewer products when it goes first. */
		const int first = (m[0] * n[1] * m[1] + n[0] * n[1] * m[0] < m[1] * n[0] * m[0] + n[0] * n[1] * m[1]) ? 1 : 0, last = 1 - first;

		const Lines& rows = along_rows(b, by[first], first);

		planes.resize(m[last] * n[first] * X);
		room(by[last].count * PIECE);

		for (size_t k = 0; k < m[last]; k++)
			for (size_t x = 0; x < X; x += PIECE) {

				const size_t at = 2 * by[first].count * (k * X + x);

				by[first].put(rows.sums.data() + at, rows.differences.data() + at, std::min(PIECE, X - x),
						[&](size_t i) { return planes.data() + (i * m[last] + k) * X + x; });
			}

		for (size_t i = 0; i < n[first]; i++)
			for (size_t x = 0; x < X; x += PIECE) {

				const size_t W = std::min(PIECE, X - x);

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
	void begin(bool only = false)
	{
		asked = only;

		if (const uint64_t now = runs(); now != run) {

			for (auto& box : boxes)
				box->what = Boxed{};

			lines.clear();
			run = now;
		}

		for (auto& box : boxes)
			box->used = false;
	}

	/* So many images are taken in turns. */
	void turns(size_t images)
	{
		items = std::max(images, (size_t)1);

		while (lines.size() > items)
			lines.erase(lines.begin());
	}

	/* From now on only some places of axes `begin` up to `end`, within the first two, of `n` each:
	 * those whose numbers `each` gives to what it is handed. */
	template <class Each>
	void only(const compose::Triple& n, int begin, int end, const Each& each)
	{
		static std::atomic<uint64_t> number{ 0 };
		const auto within = [&](int d) { return (begin <= d) && (d < end); };

		for (int d = 0; d < 2; d++)
			place[d].assign((size_t)n[(size_t)d], within(d) ? 0 : 1);

		each([&](size_t a, size_t b) {

			if (within(0))
				place[0][a] = 1;

			if (within(1))
				place[1][b] = 1;
		});

		for (size_t d = 0; d < 2; d++) {

			some[d].clear();

			for (size_t i = 0; i < place[d].size(); i++)
				if (0 != place[d][i]) {

					place[d][i] = (unsigned)some[d].size();
					some[d].push_back((unsigned)i);
				}
		}

		which = ++number;
	}
	void all(void) { which = 0; }

	/* The box of places `n`: of those that are asked for along the axes with a matrix. */
	Boxed box(const compose::Weight& w, const compose::Triple& n) const
	{
		Boxed b{ w.data, w.kernel, n, which };

		for (size_t d = 0; d < 3; d++)
			if (0 == w.s[d])
				b.n[d] = 1;
			else if ((0 != which) && (d < 2))
				b.n[d] = (int64_t)some[d].size();

		return b;
	}
	const unsigned* places(const compose::Weight& w, size_t d) const { return ((0 != which) && (0 != w.s[d])) ? place[d].data() : nullptr; }

	/* `images` of them, `step` bytes apart as they are given, one behind the other. */
	const cplx* get(const Boxed& b, size_t images, ptrdiff_t step)
	{
		if (asked)
			return nullptr;

		for (auto& box : boxes) {

			const ptrdiff_t on = b.data - box->what.data;
			const ptrdiff_t at = (0 != box->step) ? on / box->step : 0;

			if (!(box->what.kernel == b.kernel) || (box->what.n != b.n) || (box->what.only != b.only) || (nullptr == box->what.data) || (at * box->step != on))
				continue;

			if ((at < 0) || ((size_t)at + images > box->images) || ((images > 1) && (step != box->step)))
				continue;

			box->used = true;
			return box->to.data() + (size_t)at * b.size();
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
		to.to.resize(images * b.size());
		to.images = images;
		to.step = (images > 1) ? step : 0;

		for (size_t i = 0; i < images; i++) {

			Boxed one = b;

			one.data += (ptrdiff_t)i * step;
			make(one, to.to.data() + i * b.size());
		}

		to.what = b;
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
	Expanding& mine = Expanding::mine();
	const Boxed b = mine.box(w, n);
	const size_t many = (0 != w.step) ? images : 1;
	const cplx* const made = mine.get(b, many, (ptrdiff_t)w.step);

	return Listed{ (const char*)made, (many > 1) ? (ptrdiff_t)(sizeof(cplx) * b.size()) : 0, (0 != w.s[0]) ? (unsigned)(b.n[1] * b.n[2]) : 0u,
		(0 != w.s[1]) ? (unsigned)b.n[2] : 0u, (0 != w.s[2]) ? 1u : 0u, compose::COMPLEX + (w.number & 1u), { mine.places(w, 0), mine.places(w, 1) } };
}

} // namespace mrlang_lines

#endif

#endif /* MRLANG_LINES_EXPAND_CUH */
