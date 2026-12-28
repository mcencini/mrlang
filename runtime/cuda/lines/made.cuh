/* Weights that are made where they are used: a small array taken onto the grid
 * by a matrix along each of its last three axes (`mri.expand`).  Coil maps kept as
 * k-space kernels are that, as `kernels_to_maps` (src/mrlang/_coils.py, after
 * bartorch's ops/sense.c) makes them, there for a whole coil at a time.
 *
 * A processor makes a piece of one coil's, a few places of the innermost axis
 * wide: along that axis first, which leaves few numbers, along the longest last.
 */
#ifndef MRLANG_MADE_CUH
#define MRLANG_MADE_CUH

#include "fold.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mrlang_lines MRLANG_LOCAL {

/* Bytes of a piece of the image, which a thread holds four times. */
#ifndef MRLANG_MADE_CACHE
#define MRLANG_MADE_CACHE (1024 * 1024)
#endif

/* Coils whose maps are made in full at a time for a convolution along the readout. */
#ifndef MRLANG_MADE_ALONG
#define MRLANG_MADE_ALONG 4
#endif

/* How `fold_normal` goes: 0 as its products say, or for the tests always the one way
 * where it can: 1 maps in full, 2 folded before the coils, 3 the coils at the samples. */
#ifndef MRLANG_MADE_WAY
#define MRLANG_MADE_WAY 0
#endif

/* The arrays as the kernel is handed them: matrix a is (n[a], m[a]). */
struct Made {

	const cplx* core;	/* (coils, m[0], m[1], m[2]) */
	const cplx* by[3];
	size_t m[3];
	const float* scale;	/* a real image that all maps are multiplied by, or none */
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* A matrix with its real and its imaginary parts apart.  Where row c + p is the
 * conjugate of row c - p, as the transform's are about the centre, the two come
 * out of one pass over the input: their real parts' sum plus and minus i times
 * that of their imaginary ones. */
struct Matrix {

	size_t n = 0, m = 0, centre = 0;
	std::vector<float> re, im;
	bool mirrored = true;

	Matrix(const cplx* from, size_t n_, size_t m_) : n(n_), m(m_), centre(n_ / 2), re(n_ * m_), im(n_ * m_)
	{
		for (size_t i = 0; i < n * m; i++) {

			re[i] = from[i].x;
			im[i] = from[i].y;
		}

		const float close = 1e-5f * scale_of();

		for (size_t i = 0; mirrored && (i < n); i++) {

			const size_t other = 2 * centre - i;

			for (size_t j = 0; (i <= 2 * centre) && (other < n) && (j < m); j++)
				if ((close < std::fabs(re[i * m + j] - re[other * m + j])) || (close < std::fabs(im[i * m + j] + im[other * m + j])))
					mirrored = false;
		}
	}

	/* Every entry of a transform is as large as its first. */
	float scale_of(void) const { return re.empty() ? 0.f : std::sqrt(re[0] * re[0] + im[0] * im[0]); }
};

/* W numbers in registers.  Sums over a run-time number of arrays: with a loop over the
 * lanes instead GCC checks at run time whether they overlap, and takes them one by
 * one, which was four times slower. */
template <size_t W>
struct Lanes {

	typedef float all __attribute__((vector_size(4 * W)));

	static all of(const float* p)
	{
		all v;

		memcpy(&v, p, sizeof(v));
		return v;
	}

	static void to(float* p, all v) { memcpy(p, &v, sizeof(v)); }
};

/* out (n, W) = matrix * in (m, W), W neighbours side by side, V of them in
 * registers at a time; both with real and imaginary parts apart. */
template <size_t V>
void across(const Matrix& a, const float* __restrict re, const float* __restrict im, float* __restrict to_re, float* __restrict to_im, size_t W)
{
	for (size_t w = 0; w < W; w += V)
		for (size_t i = 0; i < a.n; i++) {

			const size_t other = 2 * a.centre - i;
			const bool both = a.mirrored && (i < a.centre) && (other < a.n);

			if (a.mirrored && (i > a.centre) && (i <= 2 * a.centre))	/* came with its mirror */
				continue;

			const float* const ar = a.re.data() + i * a.m;
			const float* const ai = a.im.data() + i * a.m;
			typename Lanes<V>::all rr = {}, ri = {}, ir = {}, ii = {};

			for (size_t j = 0; j < a.m; j++) {

				const float x = ar[j], y = ai[j];
				const auto p = Lanes<V>::of(re + j * W + w), q = Lanes<V>::of(im + j * W + w);

				rr += x * p;
				ri += x * q;
				ir += y * p;
				ii += y * q;
			}

			Lanes<V>::to(to_re + i * W + w, rr - ii);
			Lanes<V>::to(to_im + i * W + w, ri + ir);

			if (both) {

				Lanes<V>::to(to_re + other * W + w, rr + ii);
				Lanes<V>::to(to_im + other * W + w, ri - ir);
			}
		}
}

/* What a thread needs to make pieces T places wide (a multiple of 8). */
struct Maker {

	const Made& from;
	const Matrix &z, &y, &x;
	size_t T, wide;			/* the places along x, to a whole piece */
	Working<float> a, b, c, along;	/* the last matrix with its places side by side */

	Maker(const Made& f, const Matrix* by, size_t T_) : from(f), z(by[0]), y(by[1]), x(by[2]), T(T_), wide((x.n + T_ - 1) / T_ * T_),
		a(2 * z.m * y.m * T_), b(2 * z.n * y.m * T_), c(2 * y.n * T_), along(2 * wide * x.m)
	{
		for (size_t i = 0; i < x.n; i++)
			for (size_t j = 0; j < x.m; j++) {

				along[2 * j * wide + i] = x.re[i * x.m + j];
				along[(2 * j + 1) * wide + i] = x.im[i * x.m + j];
			}
	}

	void apply(const Matrix& by, Working<float>& in, size_t at, size_t in_half, Working<float>& out, size_t W) const
	{
		const float* const re = in.data() + at;
		float* const to = out.data();

		if (0 == W % 16)
			across<16>(by, re, re + in_half, to, to + by.n * W, W);
		else
			across<8>(by, re, re + in_half, to, to + by.n * W, W);
	}

	/* The coil's array along the innermost axis at the T places from `x0` on, in
	 * `a`: (m[0], m[1], T); zero beyond the last place. */
	void along_x(size_t coil, size_t x0)
	{
		if (0 == T % 16)
			onto_x<16>(coil, x0);
		else
			onto_x<8>(coil, x0);
	}

	template <size_t V>
	void onto_x(size_t coil, size_t x0)
	{
		const size_t lines = z.m * y.m;
		const cplx* const core = from.core + coil * lines * x.m;

		for (size_t l = 0; l < lines; l++)
			line_onto_x<V>(core + l * x.m, x0, a.data() + l * T, a.data() + (lines + l) * T);
	}

	/* m[2] entries of the small array onto the T places from `x0` on. */
	template <size_t V>
	void line_onto_x(const cplx* core, size_t x0, float* re, float* im) const
	{
		for (size_t w = 0; w < T; w += V) {

			typename Lanes<V>::all rr = {}, ri = {}, ir = {}, ii = {};

			for (size_t j = 0; j < x.m; j++) {

				const float* const at = along.data() + j * 2 * wide + x0 + w;
				const auto p = Lanes<V>::of(at), q = Lanes<V>::of(at + wide);

				rr += core[j].x * p;
				ri += core[j].x * q;
				ir += core[j].y * p;
				ii += core[j].y * q;
			}

			Lanes<V>::to(re + w, rr - ii);
			Lanes<V>::to(im + w, ri + ir);
		}
	}

	/* The coil's piece at the T places from `x0` on: (n[0], n[1], T). */
	void make(size_t coil, size_t x0, cplx* out)
	{
		along_x(coil, x0);
		apply(z, a, 0, z.m * y.m * T, b, y.m * T);

		for (size_t row = 0; row < z.n; row++) {

			apply(y, b, row * y.m * T, z.n * y.m * T, c, T);

			float* const __restrict to = (float*)(out + row * y.n * T);
			const float* const __restrict re = c.data();
			const float* const __restrict im = re + y.n * T;

			MRLANG_LANES
			for (size_t i = 0; i < y.n * T; i++) {

				to[2 * i] = re[i];
				to[2 * i + 1] = im[i];
			}
		}
	}
};

/* Coil maps as their arrays, with the matrices once for all threads. */
struct MadeOf {

	Made from;
	Matrix by[3];

	MadeOf(const Made& m, const size_t* n) : from(m), by{ Matrix(m.by[0], n[0], m.m[0]), Matrix(m.by[1], n[1], m.m[1]), Matrix(m.by[2], n[2], m.m[2]) } {}
};

/* Folding before the coils.  A map is a sum over the entries of its small array along
 * an axis,
 *
 *   map_c(z, y, x) = sum_k by(y, k) half_c(z, k, x),
 *
 * and `by` is the same for all coils.  So what falls from one line of that axis onto
 * one place of the short grid is added up once for all coils, with the phases of each
 * k, and a coil adds up m of these sums where it went through the whole axis before.
 * The small arrays are taken along the other outer axis once for a row.
 * The way back is the adjoint of each step.  It is the distributive law, and what
 * runtime/cpu/shots.cpp does with the image's spectrum, for any fold.
 */
struct Gathered {

	struct Member { size_t g, at; cplx phase; };	/* place of the image, along the axis */
	struct Group { size_t t, other, first, many, seen; };	/* short place, place across the axis */

	unsigned axis;
	std::vector<Member> members;
	std::vector<Group> groups;
	std::vector<size_t> of;		/* the groups of a row: of[row] .. of[row + 1] */
	std::vector<size_t> others;	/* places across the axis, a row's one after the other */
	std::vector<size_t> others_of;	/* and where a row's begin */
	size_t most = 0, widest = 0;	/* groups of a row, and places across */

	Gathered(const Folded& f, unsigned axis_) : axis(axis_), of(1, 0), others_of(1, 0)
	{
		const size_t B = f.second.many, M = f.first.many;
		std::vector<size_t> found(f.N[1 - axis]);

		members.reserve(f.N[0] * f.N[1]);

		for (unsigned row = 0; row < f.rows; row++) {

			const size_t seen = members.size();

			for (size_t b = 0; b < B; b++)
				for (unsigned j = 0; j < f.P; j++) {

					const size_t begin = groups.size();
					Member mine[2];

					/* The few lines that reach this place, then who comes from each. */
					for (size_t m = 0; m < M; m++) {

						const size_t other = split(f, fallen(f, (unsigned)b, (unsigned)m, row, j, &mine[0].phase), mine[0]);
						size_t i = begin;

						while ((i < groups.size()) && (groups[i].other != other))
							i++;

						if (i == groups.size())
							groups.push_back(Group{ b * f.P + j, other, 0, 0, 0 });

						groups[i].many++;
					}

					for (size_t i = begin; i < groups.size(); i++) {

						groups[i].first = members.size();
						members.resize(members.size() + groups[i].many);
						found[groups[i].other] = groups[i].first;
					}

					for (size_t m = 0; m < M; m++) {

						const size_t other = split(f, fallen(f, (unsigned)b, (unsigned)m, row, j, &mine[1].phase), mine[1]);
						members[found[other]++] = mine[1];
					}
				}

			/* Those that read the same of a coil one after the other. */
			std::stable_sort(groups.begin() + (std::ptrdiff_t)of.back(), groups.end(), [](const Group& p, const Group& q) { return p.other < q.other; });

			const std::vector<Member> before(members.begin() + (std::ptrdiff_t)seen, members.end());
			size_t at = seen;

			for (size_t i = of.back(); i < groups.size(); i++) {

				std::copy_n(before.begin() + (std::ptrdiff_t)(groups[i].first - seen), groups[i].many, members.begin() + (std::ptrdiff_t)at);
				groups[i].first = at;
				at += groups[i].many;

				if ((others.size() == others_of.back()) || (others.back() != groups[i].other))
					others.push_back(groups[i].other);

				groups[i].seen = others.size() - 1 - others_of.back();
			}

			widest = std::max(widest, others.size() - others_of.back());
			others_of.push_back(others.size());
			most = std::max(most, groups.size() - of.back());
			of.push_back(groups.size());
		}
	}

	/* The place along the axis into `v`, that across it as the answer. */
	size_t split(const Folded& f, size_t g, Member& v) const
	{
		const size_t z = g / f.N[1], y = g % f.N[1];

		v.g = g;
		v.at = axis ? y : z;
		return axis ? z : y;
	}

	/* Products of a place of the readout, for this and for maps made in full. */
	double cost(const Folded& f, const Made& m) const
	{
		const double N = (double)f.N[0] * f.N[1], k = (double)m.m[axis];

		return N * k + (double)f.coils * k * (2. * (double)groups.size() + (double)others.size() * (double)m.m[2]);
	}

	static double cost_in_full(const Folded& f, const Made& m)
	{
		const double N = (double)f.N[0] * f.N[1], k = (double)m.m[1];

		return (double)f.coils * (N * (.5 * k + 2.) + k * (double)m.m[0] * ((double)m.m[2] + .5 * (double)f.N[0]));
	}

	/* Entries of the arrays of a row taken along the other axis, for all
	 * coils: (its places across, coils, m[axis], m[2]). */
	size_t taken(const Folded& f, const Made& m) const { return widest * f.coils * m.m[axis] * m.m[2]; }

	void take(const Folded& f, const Made& m, unsigned row, cplx* to) const
	{
		const size_t K = m.m[axis], X = m.m[2], from = m.m[1 - axis];

		for (size_t o = others_of[row]; o < others_of[row + 1]; o++)
			for (size_t c = 0; c < f.coils; c++) {

				const cplx* const core = m.core + c * m.m[0] * m.m[1] * X;

				for (size_t k = 0; k < K; k++, to += X) {

					std::fill(to, to + X, czero());

					for (size_t i = 0; i < from; i++) {

						const cplx* const __restrict line = core + (axis ? i * K + k : k * from + i) * X;
						const cplx by = m.by[1 - axis][others[o] * from + i];

						MRLANG_APART
						for (size_t x = 0; x < X; x++)
							put(to, x, cadd(at(to, x), cmul(at(line, x), by)));
					}
				}
			}
	}
};

/* `by` along the gathered axis.  Column c + j is the conjugate of c - j where the
 * array is a kernel about the centre of k-space: then the two come out of the same
 * products. */
struct Columns {

	const Matrix& by;
	size_t centre, pairs;	/* columns 1 .. pairs on either side of the centre */

	explicit Columns(const Matrix& m) : by(m), centre(m.m / 2), pairs(m.m ? (m.m - 1) / 2 : 0)
	{
		const float close = 1e-5f * m.scale_of();

		for (size_t i = 0; pairs && (i < m.n); i++)
			for (size_t j = 1; j <= (m.m - 1) / 2; j++) {

				const size_t p = i * m.m + centre + j, q = i * m.m + centre - j;

				if ((close < std::fabs(m.re[p] - m.re[q])) || (close < std::fabs(m.im[p] + m.im[q])))
					pairs = 0;
			}
	}

	bool paired(size_t k) const { return (k != centre) && (((k < centre) ? centre - k : k - centre) <= pairs); }
};

/* One row of short lines, T places of the readout at a time.  Numbers with their real
 * and imaginary parts apart: T of the one, T of the other. */
template <size_t T>
struct GatheredRow {

	using V = Lanes<T>;
	using All = typename V::all;

	const Folded& f;
	const Gathered& all;
	const Columns& columns;
	const float* image_scale;
	size_t m;
	float *in, *out;	/* (groups, m, 2, T) */
	float* lines;		/* (members of a group, 2, T) */

	/* The places of the image follow no order a processor could guess, and every one
	 * is on a page of its own: asked for this many ahead. */
	__attribute__((always_inline)) void ahead(const cplx* image, size_t member, size_t x0) const
	{
		const size_t next = member + 32;

		if (next < all.members.size())
			ask_for(image + all.members[next].g * f.nx + x0, T * sizeof(cplx));
	}

	static void set(float* v) { memset(v, 0, sizeof(float) * 2 * T); }

	void take(const Gathered::Group& g, float* to, size_t x0, size_t n) const
	{
		for (size_t i = 0; i < g.many; i++) {

			const Gathered::Member& v = all.members[g.first + i];
			const cplx* const __restrict from = f.src + v.g * f.nx + x0;
			const float* const __restrict s = image_scale ? image_scale + v.g * f.nx + x0 : nullptr;
			float* const __restrict line = lines + i * 2 * T;

			ahead(f.src, g.first + i, x0);

			if (n < T)
				set(line);

			MRLANG_LANES
			for (size_t x = 0; x < n; x++) {

				line[x] = from[x].x * v.phase.x - from[x].y * v.phase.y;
				line[T + x] = from[x].x * v.phase.y + from[x].y * v.phase.x;
			}

			if (s)
				MRLANG_LANES
				for (size_t x = 0; x < n; x++) {

					line[x] *= s[x];
					line[T + x] *= s[x];
				}
		}

		for (size_t k = 0; k < m; k++) {

			const bool both = columns.paired(k);

			if (both && (k < columns.centre))	/* came with its mirror */
				continue;

			All rr = {}, ri = {}, ir = {}, ii = {};

			for (size_t i = 0; i < g.many; i++) {

				const size_t at = all.members[g.first + i].at * m + k;
				const float x = columns.by.re[at], y = columns.by.im[at];
				const All p = V::of(lines + i * 2 * T), q = V::of(lines + (i * 2 + 1) * T);

				rr += x * p;
				ri += x * q;
				ir += y * p;
				ii += y * q;
			}

			V::to(to + k * 2 * T, rr - ii);
			V::to(to + (k * 2 + 1) * T, ri + ir);

			if (both) {

				const size_t other = 2 * columns.centre - k;

				V::to(to + other * 2 * T, rr + ii);
				V::to(to + (other * 2 + 1) * T, ri - ir);
			}
		}
	}

	/* `from` is written over. */
	void put_down(const Gathered::Group& g, float* from, size_t x0, size_t n) const
	{
		for (size_t j = 1; j <= columns.pairs; j++) {

			float* const __restrict one = from + (columns.centre + j) * 2 * T;
			float* const __restrict other = from + (columns.centre - j) * 2 * T;

			MRLANG_LANES
			for (size_t v = 0; v < 2 * T; v++) {

				const float p = one[v], q = other[v];

				one[v] = p + q;
				other[v] = p - q;
			}
		}

		for (size_t i = 0; i < g.many; i++) {

			const Gathered::Member& to = all.members[g.first + i];
			const float* const re = columns.by.re.data() + to.at * m;
			const float* const im = columns.by.im.data() + to.at * m;
			All rr = {}, ri = {}, ir = {}, ii = {};

			for (size_t k = 0; k < m; k++) {

				const bool both = columns.paired(k);

				if (both && (k < columns.centre))
					continue;

				const float x = re[k], y = im[k];
				const float* const p = from + k * 2 * T;
				const float* const q = both ? from + (2 * columns.centre - k) * 2 * T : p;

				rr += x * V::of(p);
				ri += x * V::of(p + T);
				ir += y * V::of(q);
				ii += y * V::of(q + T);
			}

			float sr[T], si[T];

			V::to(sr, rr + ii);
			V::to(si, ri - ir);

			cplx* const __restrict dst = f.dst + to.g * f.nx + x0;
			const float* const s = image_scale ? image_scale + to.g * f.nx + x0 : nullptr;
			const cplx by = to.phase;

			ahead(f.dst, g.first + i, x0);

			for (size_t x = 0; x < n; x++) {

				const float w = s ? s[x] * f.scale : f.scale;
				const cplx v = { w * (sr[x] * by.x + si[x] * by.y), w * (si[x] * by.x - sr[x] * by.y) };

				put(dst, x, f.adds ? cadd(v, at(dst, x)) : v);
			}
		}
	}

	/* All coils there and back.  `halves` is (the row's places across, coils, m, 2, T): what a
	 * group reads of them lies in one stretch, and its sums stay in the nearest cache
	 * while the coils pass. */
	void coils(const FoldedPiece& piece, unsigned row, const float* halves, cplx* room) const
	{
		const size_t places = (size_t)f.second.many * f.P, begin = all.of[row], end = all.of[row + 1];

		memset((void*)room, 0, sizeof(cplx) * f.coils * places * T);

		for (size_t i = begin; i < end; i++) {

			const Gathered::Group& g = all.groups[i];
			const float* const from = in + (i - begin) * m * 2 * T;

			for (size_t c = 0; c < f.coils; c++) {

				const float* const half = halves + (g.seen * f.coils + c) * m * 2 * T;
				All rr = {}, ri = {}, ir = {}, ii = {};

				for (size_t k = 0; k < m; k++) {

					const All a = V::of(half + k * 2 * T), b = V::of(half + (k * 2 + 1) * T);
					const All p = V::of(from + k * 2 * T), q = V::of(from + (k * 2 + 1) * T);

					rr += a * p;
					ri += a * q;
					ir += b * p;
					ii += b * q;
				}

				float sr[T], si[T];
				float* const __restrict to = (float*)(room + (c * places + g.t) * T);

				V::to(sr, rr - ii);
				V::to(si, ri + ir);

				MRLANG_LANES
				for (size_t v = 0; v < T; v++) {

					to[2 * v] += sr[v];
					to[2 * v + 1] += si[v];
				}
			}
		}

		piece.short_lines(room, f.coils);

		for (size_t i = begin; i < end; i++) {

			const Gathered::Group& g = all.groups[i];
			float* const to = out + (i - begin) * m * 2 * T;

			for (size_t c = 0; c < f.coils; c++) {

				const float* const half = halves + (g.seen * f.coils + c) * m * 2 * T;
				const float* const __restrict from = (const float*)(room + (c * places + g.t) * T);
				float sr[T], si[T];

				MRLANG_LANES
				for (size_t v = 0; v < T; v++) {

					sr[v] = from[2 * v];
					si[v] = from[2 * v + 1];
				}

				const All vr = V::of(sr), vi = V::of(si);

				for (size_t k = 0; k < m; k++) {

					const All a = V::of(half + k * 2 * T), b = V::of(half + (k * 2 + 1) * T);
					float* const p = to + k * 2 * T;

					V::to(p, V::of(p) + a * vr + b * vi);
					V::to(p + T, V::of(p + T) + a * vi - b * vr);
				}
			}
		}
	}
};

/* A row of short lines takes its places of the image and gives them back, and no
 * other row has them: nothing is copied, and the image may be written over.  A thread
 * goes along the readout before it goes to the next row. */
template <size_t T>
int gathered_normal(const Folded& f, const Made& m, const MadeOf& maps, const Gathered& all)
{
	const unsigned axis = all.axis;
	const size_t k = m.m[axis], lines = f.coils * k, tile = (f.coils * f.second.many * f.P + 1) * T;
	const size_t pieces = (f.nx + T - 1) / T;
	const Columns columns(maps.by[axis]);
	size_t many = 0;

	for (const Gathered::Group& g : all.groups)
		many = std::max(many, g.many);

	over_threads(pieces * f.rows, [&](size_t begin, size_t end) {

		const size_t held = all.most * k * 2 * T, halves = all.widest * lines * 2 * T;
		Working<float> sums(2 * held + many * 2 * T + halves);
		Working<cplx> room(tile), taken(all.taken(f, m));
		const Maker maker(maps.from, maps.by, T);
		Folded part = f;
		size_t row = f.rows;

		part.nx = T;

		const GatheredRow<T> mine{ f, all, columns, m.scale, k, sums.data(), sums.data() + held, sums.data() + 2 * held };
		float* const half = mine.lines + many * 2 * T;

		for (size_t t = begin; t < end; t++) {

			const size_t x0 = t % pieces * T, wide = (f.nx - x0 < T) ? f.nx - x0 : T;

			if (row != t / pieces) {

				row = t / pieces;
				all.take(f, m, (unsigned)row, taken.data());
			}

			const FoldedPiece piece{ part, (unsigned)row, 0, T, nullptr, nullptr, nullptr, nullptr, wide };
			const size_t first = all.of[row], last = all.of[row + 1];

			part.weights = f.weights ? f.weights + x0 * f.apart[2] : nullptr;

			for (size_t l = 0; l < (all.others_of[row + 1] - all.others_of[row]) * lines; l++)
				maker.template line_onto_x<T>(taken.data() + l * m.m[2], x0, half + l * 2 * T, half + (l * 2 + 1) * T);

			for (size_t i = first; i < last; i++)
				mine.take(all.groups[i], mine.in + (i - first) * k * 2 * T, x0, wide);

			memset(mine.out, 0, sizeof(float) * held);
			mine.coils(piece, (unsigned)row, half, room.data());

			for (size_t i = first; i < last; i++)
				mine.put_down(all.groups[i], mine.out + (i - first) * k * 2 * T, x0, wide);
		}
	});

	return 0;
}

/* The coils at the samples alone.  Where an array of the maps is a transform, its
 * column k being exp(2 pi i g[k] y / N), and so is the fold with the short transform behind
 * it, exp(-2 pi i q y / N) for a sample q, then what a coil measures there is
 *
 *	sum over k of half_c(k) S(q - g[k]),	S the transform of the image's line,
 *
 * and S is made once for all coils.  A lattice may hold many places without a sample (a shot
 * has a few of its lines): no coil sees these, and none has an image or a transform.
 * runtime/cpu/shots.cpp (`meet`, `part`) does this by hand. */
struct Meeting {

	bool holds = false;
	std::vector<unsigned> samples;	/* places of the short lines with a weight, a row's one after the other */
	std::vector<size_t> of;		/* where a row's begin */
	std::vector<size_t> begins;	/* and its tables, in pairs (sample, place across) */
	std::vector<unsigned> from;	/* places of S: (sample, place across, m) */
	std::vector<cplx> by;		/* the fold's constant: (sample, place across) */
	std::vector<cplx> factor;	/* of column k */
	size_t most = 0;		/* samples of a row */

	/* v[i] = first exp(2 pi i turns i / n) for a whole number `turns`, or -1. */
	template <class At>
	static int64_t turns_of(size_t n, float size, const std::vector<cplx>& circle, const At& v)
	{
		const cplx first = v(0), second = v(1 % n), step = cmulc(second, first);

		if (!(0.f < size) || (std::fabs(first.x) + std::fabs(first.y) < .1f * size))
			return -1;

		const double angle = std::atan2((double)step.y, (double)step.x) / (2. * M_PI) * (double)n;
		const size_t turns = (size_t)(std::llround(angle) + (long long)n) % n;

		for (size_t i = 0, k = 0; i < n; i++, k = (k + turns < n) ? k + turns : k + turns - n) {

			const cplx a = v(i), b = cmul(first, circle[k]);

			if (std::fabs(a.x - b.x) + std::fabs(a.y - b.y) > 1e-4f * size)
				return -1;
		}

		return (int64_t)turns;
	}

	Meeting(const Folded& f, const Made& m, const Gathered& all) : of(1, 0), begins(1, 0)
	{
		const size_t N = f.N[all.axis], K = m.m[all.axis], P = f.P, L = f.along;

		if (!f.transformed || (all.axis != f.along) || (0 == P) || (0 != N % P))
			return;

		std::vector<cplx> circle(N);

		for (size_t i = 0; i < N; i++) {

			const double a = 2. * M_PI * (double)i / (double)N;

			circle[i].x = (float)std::cos(a);
			circle[i].y = (float)std::sin(a);
		}

		std::vector<size_t> turns(K);
		factor.resize(K);

		for (size_t k = 0; k < K; k++) {

			const auto column = [&](size_t i) { return m.by[all.axis][i * K + k]; };
			const cplx first = factor[k] = column(0);
			const int64_t found = turns_of(N, std::fabs(first.x) + std::fabs(first.y), circle, column);

			if (found < 0)
				return;

			turns[k] = (size_t)found;
		}

		std::vector<cplx> phase(N);
		std::vector<size_t> t(N);

		for (size_t row = 0; row < f.rows; row++) {

			const size_t seen = samples.size(), across = all.others_of[row + 1] - all.others_of[row];

			for (size_t e = 0; e < P; e++) {

				const float* const w = f.weights ? f.weights + (L ? row : e) * f.apart[0] + (L ? e : row) * f.apart[1] : nullptr;
				bool any = nullptr == w;

				for (size_t x = 0; !any && (x < (f.apart[2] ? f.nx : 1)); x++)
					any = 0.f != w[x * f.apart[2]];

				if (any)
					samples.push_back((unsigned)e);
			}

			const size_t here = samples.size() - seen, pairs = by.size();

			by.resize(pairs + here * across);
			from.resize(by.size() * K);

			for (size_t i = all.of[row], o = 0; o < across; o++) {

				/* The image's line, and where each of its places falls. */
				size_t many = 0;
				const size_t b = all.groups[i].t / P;

				for (; (i < all.of[row + 1]) && (all.groups[i].seen == o); i++) {

					const Gathered::Group& g = all.groups[i];

					if ((g.t / P != b) || (many + g.many > N))
						return;

					for (size_t j = 0; j < g.many; j++, many++) {

						const Gathered::Member& v = all.members[g.first + j];

						phase[v.at] = v.phase;
						t[v.at] = g.t % P;
					}
				}

				if (many != N)
					return;

				const size_t step = (t[1 % N] + P - t[0]) % P;

				for (size_t y = 0; y < N; y++)
					if (t[y] != (t[0] + y * step) % P)
						return;

				const int64_t found = turns_of(N, std::fabs(phase[0].x) + std::fabs(phase[0].y), circle, [&](size_t y) { return phase[y]; });

				if (found < 0)
					return;

				for (size_t j = 0; j < here; j++) {

					const size_t e = samples[seen + j], at = pairs + j * across + o;
					const size_t other = all.others[all.others_of[row] + o];
					const size_t q = (N - (size_t)found + e * step % P * (N / P)) % N;

					/* exp(-2 pi i e t / P) of the short transform, at the line's first place. */
					by[at] = cmulc(phase[0], circle[e * t[0] % P * (N / P)]);

					if (f.second.many > 1)
						by[at] = cmul(by[at], f.second.phases[L ? other * P + e : e * f.N[1] + other]);

					for (size_t k = 0; k < K; k++)
						from[at * K + k] = (unsigned)((q + N - turns[k]) % N);
				}
			}

			most = std::max(most, here);
			of.push_back(samples.size());
			begins.push_back(by.size());
		}

		holds = true;
	}

	/* Products of a place of the readout, as `Gathered::cost`. */
	double cost(const Folded& f, const Made& m, const Gathered& all) const
	{
		const double N = (double)f.N[0] * f.N[1], k = (double)m.m[all.axis];

		return N * 2. * std::log2((double)f.N[all.axis]) + (double)f.coils * k * (2. * (double)by.size() + (double)all.others.size() * (double)m.m[2]);
	}
};

/* v[i] = sum over k of half[k] line[from[i][k]] for S samples: enough sums at a time for
 * a processor to begin a product in every cycle. */
template <size_t T, size_t S>
void met(const float* half, const float* line, const unsigned* const* from, size_t m, float* const* v)
{
	using V = Lanes<T>;
	typename V::all rr[S] = {}, ri[S] = {}, ir[S] = {}, ii[S] = {};

	for (size_t k = 0; k < m; k++) {

		const typename V::all a = V::of(half + k * 2 * T), b = V::of(half + (k * 2 + 1) * T);

		MRLANG_UNROLL
		for (size_t i = 0; i < S; i++) {

			const float* const s = line + (size_t)from[i][k] * 2 * T;
			const typename V::all p = V::of(s), q = V::of(s + T);

			rr[i] += a * p;
			ri[i] += a * q;
			ir[i] += b * p;
			ii[i] += b * q;
		}
	}

	for (size_t i = 0; i < S; i++) {

		V::to(v[i], rr[i] - ii[i]);
		V::to(v[i] + T, ri[i] + ir[i]);
	}
}

/* Its adjoint, one sample, added. */
template <size_t T>
void part(const float* half, float* line, const unsigned* from, size_t m, typename Lanes<T>::all vr, typename Lanes<T>::all vi)
{
	using V = Lanes<T>;

	for (size_t k = 0; k < m; k++) {

		const typename V::all a = V::of(half + k * 2 * T), b = V::of(half + (k * 2 + 1) * T);
		float* const s = line + (size_t)from[k] * 2 * T;

		V::to(s, V::of(s) + a * vr + b * vi);
		V::to(s + T, V::of(s + T) + a * vi - b * vr);
	}
}

/* Places of the image as `gathered_normal`: a thread goes along the readout first. */
template <size_t T>
int met_normal(const Folded& f, const Made& m, const MadeOf& maps, const Gathered& all, const Meeting& meeting)
{
	using V = Lanes<T>;
	using All = typename V::all;

	const size_t N = f.N[all.axis], K = m.m[all.axis], X = m.m[2], pieces = (f.nx + T - 1) / T;
	const size_t stride = (all.axis ? 1 : f.N[1]) * f.nx, beside = (all.axis ? f.N[1] : 1) * f.nx;

	over_threads(pieces * f.rows, [&](size_t begin, size_t end) {

		const size_t held = all.widest * N * 2 * T, met_at = all.widest * meeting.most * 2 * T;
		Working<float> sums(2 * held + all.widest * f.coils * K * 2 * T + met_at);
		Working<cplx> room(all.widest * N * T), taken(all.taken(f, m));
		const Maker maker(maps.from, maps.by, T);
		float *const in = sums.data(), *const out = in + held, *const samples = out + held, *const half = samples + met_at;
		size_t row = f.rows;

		for (size_t t = begin; t < end; t++) {

			const size_t x0 = t % pieces * T, n = (f.nx - x0 < T) ? f.nx - x0 : T;

			if (row != t / pieces) {

				row = t / pieces;
				all.take(f, m, (unsigned)row, taken.data());

				for (size_t l = 0; l < taken.size(); l += X)
					for (size_t x = 0; x < X; x++)
						taken[l + x] = cmul(taken[l + x], meeting.factor[l / X % K]);
			}

			const size_t* const others = all.others.data() + all.others_of[row];
			const size_t across = all.others_of[row + 1] - all.others_of[row], many = meeting.of[row + 1] - meeting.of[row];
			const unsigned* const from = meeting.from.data() + meeting.begins[row] * K;
			const cplx* const by = meeting.by.data() + meeting.begins[row];

			for (size_t l = 0; l < across * f.coils * K; l++)
				maker.template line_onto_x<T>(taken.data() + l * X, x0, half + l * 2 * T, half + (l * 2 + 1) * T);

			for (size_t o = 0; o < across; o++)
				for (size_t y = 0; y < N; y++) {

					const size_t g = others[o] * beside + y * stride + x0;
					cplx* const to = room.data() + (o * N + y) * T;

					if (n < T)
						memset((void*)to, 0, sizeof(cplx) * T);

					ask_for(f.src + g + 8 * stride, T * sizeof(cplx));
					memcpy((void*)to, f.src + g, sizeof(cplx) * n);

					if (m.scale)
						weighted(to, m.scale + g, 1, n);
				}

			along_lines(room.data(), across, N, T, true);

			for (size_t i = 0; i < across * N; i++) {

				const float* const __restrict v = (const float*)(room.data() + i * T);
				float* const __restrict to = in + i * 2 * T;

				MRLANG_LANES
				for (size_t x = 0; x < T; x++) {

					to[x] = v[2 * x];
					to[T + x] = v[2 * x + 1];
				}
			}

			memset(out, 0, sizeof(float) * held);

			for (size_t c = 0; c < f.coils; c++) {

				for (size_t o = 0; o < across; o++) {

					const float* const made = half + (o * f.coils + c) * K * 2 * T;
					const auto some = [&](auto S, size_t j) {

						constexpr size_t together = decltype(S)::value;
						const unsigned* at[together];
						float* to[together];

						for (size_t i = 0; i < together; i++) {

							at[i] = from + ((j + i) * across + o) * K;
							to[i] = samples + ((j + i) * across + o) * 2 * T;
						}

						met<T, together>(made, in + o * N * 2 * T, at, K, to);
					};
					size_t j = 0;

					for (; j + 4 <= many; j += 4)
						some(std::integral_constant<size_t, 4>{}, j);

					for (; j < many; j++)
						some(std::integral_constant<size_t, 1>{}, j);
				}

				for (size_t j = 0; j < many; j++) {

					const size_t e = meeting.samples[meeting.of[row] + j], L = f.along;
					All re = {}, im = {};

					for (size_t o = 0; o < across; o++) {

						const cplx w = by[j * across + o];
						const float* const v = samples + (j * across + o) * 2 * T;

						re += w.x * V::of(v) - w.y * V::of(v + T);
						im += w.x * V::of(v + T) + w.y * V::of(v);
					}

					if (f.weights) {

						const float* const w = f.weights + (L ? row : e) * f.apart[0] + (L ? e : row) * f.apart[1] + x0 * f.apart[2];
						float each[T] = {};

						for (size_t x = 0; x < n; x++)
							each[x] = w[x * f.apart[2]];

						re *= V::of(each);
						im *= V::of(each);
					}

					for (size_t o = 0; o < across; o++) {

						const cplx w = by[j * across + o];

						part<T>(half + (o * f.coils + c) * K * 2 * T, out + o * N * 2 * T, from + (j * across + o) * K, K,
								w.x * re + w.y * im, w.x * im - w.y * re);
					}
				}
			}

			for (size_t i = 0; i < across * N; i++) {

				float* const __restrict v = (float*)(room.data() + i * T);
				const float* const __restrict to = out + i * 2 * T;

				MRLANG_LANES
				for (size_t x = 0; x < T; x++) {

					v[2 * x] = to[x];
					v[2 * x + 1] = to[T + x];
				}
			}

			along_lines(room.data(), across, N, T, false);

			for (size_t o = 0; o < across; o++)
				for (size_t y = 0; y < N; y++) {

					const size_t g = others[o] * beside + y * stride + x0;
					cplx* const v = room.data() + (o * N + y) * T;
					cplx* const __restrict to = f.dst + g;

					ask_for(f.dst + g + 8 * stride, T * sizeof(cplx));

					if (m.scale)
						weighted(v, m.scale + g, 1, n);

					MRLANG_APART
					for (size_t x = 0; x < n; x++) {

						const cplx a = cscale(at(v, x), f.scale);
						put(to, x, f.adds ? cadd(a, at(to, x)) : a);
					}
				}
		}
	});

	return 0;
}

/* A regular pattern with a convolution along the readout (`Folded::along_x`), which needs
 * whole lines of it: the maps of a few coils at a time are made in full. */
inline int made_along_normal(const Folded& given, const Made& m, const MadeOf& maps)
{
	const size_t rows = given.N[0] * given.N[1], nx = given.nx, V = rows * nx, T = 16;
	const size_t coils = (given.coils < MRLANG_MADE_ALONG) ? given.coils : MRLANG_MADE_ALONG;
	cplx* const full = (cplx*)mrlang_take(sizeof(cplx) * coils * V);
	int code = 0;

	if (nullptr == full)
		return 1;

	Folded f = given;

	for (size_t from = 0; (0 == code) && (from < given.coils); from += coils) {

		const size_t some = (given.coils - from < coils) ? given.coils - from : coils;

		over_threads(some * ((nx + T - 1) / T), [&](size_t begin, size_t end) {

			Working<cplx> made(rows * T);
			Maker maker(maps.from, maps.by, T);

			for (size_t t = begin; t < end; t++) {

				const size_t c = t % some, x0 = t / some * T, wide = (nx - x0 < T) ? nx - x0 : T;

				maker.make(from + c, x0, made.data());

				for (size_t r = 0; r < rows; r++) {

					cplx* const to = full + (c * rows + r) * nx + x0;

					memcpy((void*)to, made.data() + r * T, sizeof(cplx) * wide);

					if (m.scale)
						weighted(to, m.scale + r * nx + x0, 1, wide);
				}
			}
		});

		f.coils = some;
		code = folded_along_host(f, Maps{ full, V });
		f.adds = true;
	}

	mrlang_give(full);
	return code;
}

/* A regular pattern (fold.cuh) a few places of the readout at a time: these of
 * the image are taken out, every coil's maps of them are made and all short lines
 * go through these, and what they add up to is put back. */
inline int fold_normal(const Folded& f, const Made& m)
{
	const size_t n[3] = { f.N[0], f.N[1], f.nx }, rows = n[0] * n[1];
	const size_t places = (size_t)f.second.many * f.first.many * f.P;
	const size_t threads = (size_t)mrlang_max_threads();
	size_t T = 32;

	if ((0 == m.m[0]) || (0 == m.m[1]) || (0 == m.m[2]))
		return 1;

	const MadeOf maps(m, n);

	if (nullptr != f.along_x)
		return made_along_normal(f, m, maps);

	const int way = MRLANG_MADE_WAY;
	const double full = Gathered::cost_in_full(f, m);
	const Gathered lined(f, f.along);

	{
		const Meeting meeting(f, m, lined);

		/* Along the other axis the same sums would be left to every coil. */
		if (meeting.holds && ((3 == way) || ((0 == way) && (meeting.cost(f, m, lined) < std::min(lined.cost(f, m), full)))))
			return met_normal<16>(f, m, maps, lined, meeting);
	}

	if (1 != way) {

		const Gathered other(f, 1 - f.along);
		const Gathered& best = (lined.cost(f, m) <= other.cost(f, m)) ? lined : other;

		if ((0 != way) || (best.cost(f, m) < full))
			return gathered_normal<16>(f, m, maps, best);
	}

	while ((T > 8) && ((T * rows * sizeof(cplx) > MRLANG_MADE_CACHE) || (4 * threads * T > f.nx)))
		T /= 2;

	over_threads((f.nx + T - 1) / T, [&](size_t begin, size_t end) {

		const size_t held = places * T;
		Working<cplx> room(4 * rows * T + T * ((size_t)f.second.many * f.P + 1)), phases(f.rows * places);
		std::vector<size_t> place(f.rows * places);
		cplx *const in = room.data(), *const out = in + rows * T, *const image = out + rows * T, *const made = image + rows * T;
		Maker maker(maps.from, maps.by, T);
		Folded part = f;

		part.src = image;
		part.dst = image;
		part.nx = T;
		part.coils = 1;
		part.adds = false;

		const auto piece = [&](unsigned row, size_t wide) {

			return FoldedPiece{ part, row, 0, wide, place.data() + row * places, phases.data() + row * places, in + row * held, out + row * held };
		};

		for (size_t at_x = begin; at_x < end; at_x++) {

			const size_t x0 = at_x * T, wide = (f.nx - x0 < T) ? f.nx - x0 : T;

			part.weights = f.weights ? f.weights + x0 * f.apart[2] : nullptr;

			for (size_t r = 0; r < rows; r++) {

				memcpy((void*)(image + r * T), f.src + r * f.nx + x0, sizeof(cplx) * wide);

				if (m.scale)
					weighted(image + r * T, m.scale + r * f.nx + x0, 1, wide);
			}

			for (unsigned row = 0; row < f.rows; row++)
				piece(row, wide).take();

			for (size_t coil = 0; coil < f.coils; coil++) {

				maker.make(coil, x0, made);

				for (unsigned row = 0; row < f.rows; row++)
					piece(row, wide).coil(Maps{ made, 0 }, 0, made + rows * T);
			}

			for (unsigned row = 0; row < f.rows; row++)
				piece(row, wide).put_down();

			for (size_t r = 0; r < rows; r++) {

				cplx* const __restrict to = f.dst + r * f.nx + x0;
				cplx* const __restrict from = image + r * T;

				if (m.scale)
					weighted(from, m.scale + r * f.nx + x0, 1, wide);

				for (size_t x = 0; x < wide; x++)
					put(to, x, f.adds ? cadd(at(to, x), at(from, x)) : at(from, x));
			}
		}
	});

	return 0;
}

#endif

} // namespace mrlang_lines

#endif
