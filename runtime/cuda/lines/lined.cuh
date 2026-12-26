/* The lines that were acquired of a volume's k-space, and the way back from them: what
 * `mri-emit-lines` writes for maps, a transform along the two outer axes, or a matrix
 * across the first and a transform along the second, and `mri.lines`
 * (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitLined`).  Along the readout nothing is
 * transformed here, so a few places of it go through all coils and no coil's image or
 * k-space is an array.
 *
 * A port of what runtime/cpu/shots.cpp did for the lines of a shot, which is bartorch's
 * src/csrc/ops/rows.cu: maps kept as k-space kernels are not made along y.  A coil's row
 * is a sum over its kernel's few frequencies of the image's own spectrum, which is
 * transformed once for all coils.
 */
#ifndef MRLANG_LINED_CUH
#define MRLANG_LINED_CUH

#include "columns.cuh"

namespace mrlang_lines MRLANG_LOCAL {

struct Lined {

	size_t n[3], coils, count;
	cplx* image;
	cplx* lines;		/* (coils, count, n[2]), */
	size_t between[2];	/* from a coil's to the next, and from line to line */
	const int32_t* at;	/* the row of a line, partition * n[1] + phase encode, or -1 */
	const cplx* weights;	/* (count) */
	const cplx* across;	/* (partitions, n[0]), or none: the transform */
	size_t partitions;
	const float* scale;	/* a real image that all maps are multiplied by, or none */
	bool adds;		/* to the image, on the way back */
	const cplx* from;	/* the image that is read, there and back: `image` is written */
};

enum LinedWay { LINED_THERE, LINED_BACK, LINED_BOTH };

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Places of the readout at a time, side by side in registers. */
static const size_t LINED = 16;
using LinedLanes = Lanes<LINED>;

/* The lines in the order of their phase encodes, and what both ways share. */
struct Phases {

	struct Line { size_t line, partition; };

	std::vector<Line> lines;
	std::vector<size_t> row, first;		/* phase encodes that have lines, and where theirs begin */
	std::vector<float> re, im;		/* across the partitions */
	size_t most = 0;
	float norm;

	explicit Phases(const Lined& f) : first(1, 0), re((f.across ? f.partitions : f.n[0]) * f.n[0]), im(re.size()),
		norm((float)(1. / std::sqrt((double)(f.across ? f.n[1] : f.n[0] * f.n[1]))))
	{
		std::vector<size_t> many(f.n[1] + 1, 0);

		for (size_t l = 0; l < f.count; l++)
			if (0 <= f.at[l])
				many[(size_t)f.at[l] % f.n[1] + 1]++;

		for (size_t y = 0; y < f.n[1]; y++) {

			if (0 < many[y + 1]) {

				row.push_back(y);
				first.push_back(first.back() + many[y + 1]);
				most = std::max(most, many[y + 1]);
			}

			many[y + 1] += many[y];
		}

		lines.resize(first.back());

		for (size_t l = 0; l < f.count; l++)
			if (0 <= f.at[l])
				lines[many[(size_t)f.at[l] % f.n[1]]++] = Line{ l, (size_t)f.at[l] / f.n[1] };

		for (size_t i = 0; i < re.size(); i++) {

			const size_t p = i / f.n[0], z = i % f.n[0];
			const double turn = -2. * M_PI * (double)((p * z) % f.n[0]) / (double)f.n[0];

			re[i] = f.across ? f.across[i].x : (float)std::cos(turn);
			im[i] = f.across ? f.across[i].y : (float)std::sin(turn);
		}
	}

	/* Whether the partitions of phase encode `u` are transformed, and not summed up for
	 * each of its lines. */
	bool transformed(const Lined& f, size_t u) const
	{
		return !f.across && ((double)(first[u + 1] - first[u]) > 1.5 * std::log2((double)f.n[0]));
	}
};

/* A matrix along y that is a transform's: column k is by[k] exp(2 pi i y shift[k] / n).
 * Then a product with it along y is one with the spectrum, `shift[k]` places on. */
struct Shifts {

	std::vector<size_t> shift;
	std::vector<cplx> by;
	bool all = true;

	explicit Shifts(const Matrix& m) : shift(m.m), by(m.m)
	{
		const float close = 1e-5f * m.scale_of();
		std::vector<cplx> turns(m.n);

		for (size_t y = 0; y < m.n; y++) {

			const double at = 2. * M_PI * (double)y / (double)m.n;
			turns[y] = cplx{ (float)std::cos(at), (float)std::sin(at) };
		}

		for (size_t k = 0; all && (k < m.m); k++) {

			const double turn = (1 < m.n) ? std::atan2(m.im[m.m + k], m.re[m.m + k]) - std::atan2(m.im[k], m.re[k]) : 0.;
			const long s = std::lround(turn * (double)m.n / (2. * M_PI)), n = (long)m.n;

			by[k] = cplx{ m.re[k], m.im[k] };
			shift[k] = (size_t)(((s % n) + n) % n);

			for (size_t y = 0; all && (y < m.n); y++) {

				const cplx t = turns[(y * shift[k]) % m.n];
				const float c = t.x, d = t.y;

				all = (std::fabs(by[k].x * c - by[k].y * d - m.re[y * m.m + k]) <= close)
				   && (std::fabs(by[k].x * d + by[k].y * c - m.im[y * m.m + k]) <= close);
			}
		}
	}
};

/* A transform along y of which few places are read.  With `y = t + s m` and a place
 * `r + g q`, `g m = n`, it is
 *
 *   sum_t exp(-2 pi i q t / m) exp(-2 pi i r t / n) sum_s exp(-2 pi i r s / g) x(t + s m):
 *
 * the pieces of a line added up once for every residue `r`, and transforms `g` times
 * as short.  Regular lines have one residue.  bartorch's rows.cu and shots.cpp fold so
 * as well, with a matrix for the short transform. */
struct Folding {

	size_t g = 1, m;
	std::vector<size_t> residue;
	std::vector<size_t> place;		/* of a phase encode with lines: residue's number * m + q */
	std::vector<cplx> pieces, turns;	/* (residues, g), (residues, m) */

	static double transform(double n) { return 7.5 * n * std::log2(std::max(n, 2.)); }

	explicit Folding(const Phases& all, size_t n) : m(n)
	{
		double least = transform((double)n);
		std::vector<size_t> seen(n, 0), found;

		residue.push_back(0);

		for (size_t h = 2; h <= n; h++) {

			if (0 != n % h)
				continue;

			found.clear();

			for (size_t y : all.row)
				if (seen[y % h] != h) {

					seen[y % h] = h;
					found.push_back(y % h);
				}

			const double cost = (double)found.size() * (8. * (double)n + transform((double)(n / h)));

			if (cost < least) {

				least = cost;
				g = h;
				residue = found;
			}
		}

		m = n / g;

		for (size_t y : all.row)
			place.push_back((size_t)(std::find(residue.begin(), residue.end(), y % g) - residue.begin()) * m + y / g);

		for (size_t r : residue)
			for (size_t s = 0; s < g; s++)
				pieces.push_back(turn(r * s, g));

		for (size_t r : residue)
			for (size_t t = 0; t < m; t++)
				turns.push_back(turn(r * t, n));
	}

	static cplx turn(size_t k, size_t n)
	{
		const double at = -2. * M_PI * (double)(k % n) / (double)n;
		return cplx{ (float)std::cos(at), (float)std::sin(at) };
	}
};

/* LINED complex numbers with their real and imaginary parts apart, and side by side.  In
 * registers as wide as the processor's: GCC writes the loop over all of them with
 * narrower ones. */
#if defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define MRLANG_SHUFFLES
#endif
#endif

#if defined(MRLANG_SHUFFLES) && defined(__AVX512F__)

typedef Lanes<16> Register;

inline Register::all evens(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
}

inline Register::all odds(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
}

inline Register::all first_pairs(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}

inline Register::all last_pairs(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}

#elif defined(MRLANG_SHUFFLES)

typedef Lanes<8> Register;

inline Register::all evens(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 0, 2, 4, 6, 8, 10, 12, 14); }
inline Register::all odds(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 1, 3, 5, 7, 9, 11, 13, 15); }
inline Register::all first_pairs(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 0, 8, 1, 9, 2, 10, 3, 11); }
inline Register::all last_pairs(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 4, 12, 5, 13, 6, 14, 7, 15); }

#endif

inline void apart(const cplx* __restrict from, float* __restrict to)
{
	const float* const __restrict v = (const float*)from;

#ifdef MRLANG_SHUFFLES
	const size_t W = sizeof(Register::all) / sizeof(float);

	for (size_t x = 0; x < LINED; x += W) {

		const auto a = Register::of(v + 2 * x), b = Register::of(v + 2 * x + W);

		Register::to(to + x, evens(a, b));
		Register::to(to + LINED + x, odds(a, b));
	}
#else
	MRLANG_LANES
	for (size_t x = 0; x < LINED; x++) {

		to[x] = v[2 * x];
		to[LINED + x] = v[2 * x + 1];
	}
#endif
}

inline void together(const float* __restrict from, cplx* __restrict to)
{
	float* const __restrict v = (float*)to;

#ifdef MRLANG_SHUFFLES
	const size_t W = sizeof(Register::all) / sizeof(float);

	for (size_t x = 0; x < LINED; x += W) {

		const auto a = Register::of(from + x), b = Register::of(from + LINED + x);

		Register::to(v + 2 * x, first_pairs(a, b));
		Register::to(v + 2 * x + W, last_pairs(a, b));
	}
#else
	MRLANG_LANES
	for (size_t x = 0; x < LINED; x++) {

		v[2 * x] = from[x];
		v[2 * x + 1] = from[LINED + x];
	}
#endif
}

/* A coil's phase encode `u` at a few places of the readout, `h` (partitions, 2, LINED), onto
 * its lines, or from them. */
struct Column {

	const Lined& f;
	const Phases& all;
	const size_t x0, n;
	cplx* const room;	/* (partitions, LINED) */

	void transform(bool forward) const
	{
		const int64_t shape[2] = { (int64_t)f.n[0], (int64_t)LINED }, strides[2] = { (int64_t)LINED, 1 };

		mrlang_cpu_fft_strided_f32(room, 2, shape, strides, 1, forward, 1., 1);
	}

	/* The lines lie pages apart as well. */
	__attribute__((always_inline)) void ahead(const cplx* lines, size_t i) const
	{
		if (i + MRLANG_FOLD_AHEAD < all.lines.size())
			ask_for(lines + all.lines[i + MRLANG_FOLD_AHEAD].line * f.between[1] + x0, n * sizeof(cplx));
	}

	cplx weight(size_t line) const { return cscale(f.weights[line], all.norm); }

	/* Partition `p` of the k-space of `h`, and what goes back from it, added to `h`. */
	void summed(const float* h, size_t p, float* v) const
	{
		const size_t nz = f.n[0];
		const float* const re = all.re.data() + p * nz;
		const float* const im = all.im.data() + p * nz;
		LinedLanes::all rr = {}, ri = {}, ir = {}, ii = {};

		for (size_t z = 0; z < nz; z++) {

			const auto a = LinedLanes::of(h + z * 2 * LINED), b = LinedLanes::of(h + (2 * z + 1) * LINED);

			rr += re[z] * a;
			ri += re[z] * b;
			ir += im[z] * a;
			ii += im[z] * b;
		}

		LinedLanes::to(v, rr - ii);
		LinedLanes::to(v + LINED, ri + ir);
	}

	void spread(const float* v, size_t p, float* h) const
	{
		const size_t nz = f.n[0];
		const float* const re = all.re.data() + p * nz;
		const float* const im = all.im.data() + p * nz;
		const auto a = LinedLanes::of(v), b = LinedLanes::of(v + LINED);

		for (size_t z = 0; z < nz; z++) {

			float* const to = h + z * 2 * LINED;

			LinedLanes::to(to, LinedLanes::of(to) + re[z] * a + im[z] * b);
			LinedLanes::to(to + LINED, LinedLanes::of(to + LINED) + re[z] * b - im[z] * a);
		}
	}

	/* Onto the lines and back from them, which are kept nowhere. */
	void both(float* h, size_t u) const
	{
		const size_t nz = f.n[0];
		const bool whole = all.transformed(f, u);
		float* const sum = (float*)room;

		if (whole) {

			for (size_t z = 0; z < nz; z++)
				together(h + z * 2 * LINED, room + z * LINED);

			transform(true);
		}

		if (whole)
			memset(h, 0, sizeof(float) * nz);	/* what a partition's lines weigh */
		else
			memset(sum, 0, sizeof(float) * nz * 2 * LINED);

		for (size_t i = all.first[u]; i < all.first[u + 1]; i++) {

			const Phases::Line& l = all.lines[i];
			const cplx w = weight(l.line);
			const float by = w.x * w.x + w.y * w.y;
			alignas(64) float v[2 * LINED];

			if (whole) {

				h[l.partition] += by;
				continue;
			}

			summed(h, l.partition, v);
			LinedLanes::to(v, by * LinedLanes::of(v));
			LinedLanes::to(v + LINED, by * LinedLanes::of(v + LINED));
			spread(v, l.partition, sum);
		}

		if (!whole) {

			memcpy(h, sum, sizeof(float) * nz * 2 * LINED);
			return;
		}

		for (size_t p = 0; p < nz; p++)
			weighted(room + p * LINED, h + p, 0, LINED);

		transform(false);

		for (size_t z = 0; z < nz; z++)
			apart(room + z * LINED, h + z * 2 * LINED);
	}

	void there(const float* h, size_t u, cplx* lines) const
	{
		const size_t nz = f.n[0];
		const bool whole = all.transformed(f, u);

		if (whole) {

			for (size_t z = 0; z < nz; z++)
				together(h + z * 2 * LINED, room + z * LINED);

			transform(true);
		}

		for (size_t i = all.first[u]; i < all.first[u + 1]; i++) {

			const Phases::Line& l = all.lines[i];
			const cplx w = weight(l.line);

			ahead(lines, i);
			alignas(64) float v[2 * LINED];

			if (whole) {

				apart(room + l.partition * LINED, v);

			} else {

				summed(h, l.partition, v);
			}

			float* const __restrict to = (float*)(lines + l.line * f.between[1] + x0);

			MRLANG_LANES
			for (size_t x = 0; x < n; x++) {

				to[2 * x] = v[x] * w.x - v[LINED + x] * w.y;
				to[2 * x + 1] = v[x] * w.y + v[LINED + x] * w.x;
			}
		}
	}

	void back(float* h, size_t u, const cplx* lines) const
	{
		const size_t nz = f.n[0];
		const bool whole = all.transformed(f, u);

		if (whole)
			memset((void*)room, 0, sizeof(cplx) * nz * LINED);
		else
			memset(h, 0, sizeof(float) * nz * 2 * LINED);

		for (size_t i = all.first[u]; i < all.first[u + 1]; i++) {

			const Phases::Line& l = all.lines[i];
			const cplx w = weight(l.line);

			ahead(lines, i);
			const float* const __restrict from = (const float*)(lines + l.line * f.between[1] + x0);
			alignas(64) float v[2 * LINED] = {};

			MRLANG_LANES
			for (size_t x = 0; x < n; x++) {

				v[x] = from[2 * x] * w.x + from[2 * x + 1] * w.y;
				v[LINED + x] = from[2 * x + 1] * w.x - from[2 * x] * w.y;
			}

			if (whole) {

				float* const __restrict to = (float*)(room + l.partition * LINED);

				MRLANG_LANES
				for (size_t x = 0; x < LINED; x++) {

					to[2 * x] += v[x];
					to[2 * x + 1] += v[LINED + x];
				}

				continue;
			}

			spread(v, l.partition, h);
		}

		if (whole) {

			transform(false);

			for (size_t z = 0; z < nz; z++)
				apart(room + z * LINED, h + z * 2 * LINED);
		}
	}
};

/* `n` entries of a map side by side, zeros behind them. */
template <class M>
void lined_up(const M map, size_t coil, size_t g, size_t n, cplx* __restrict to)
{
	for (size_t x = n; x < LINED; x++)
		to[x] = czero();

	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(to, x, at(map, coil, g + x));
}

inline void lined_up(const Maps map, size_t coil, size_t g, size_t n, cplx* to)
{
	if (LINED != n)
		memset((void*)to, 0, sizeof(cplx) * LINED);

	if (LINED == n)
		memcpy((void*)to, line_of(map, coil, g), sizeof(cplx) * LINED);
	else
		memcpy((void*)to, line_of(map, coil, g), sizeof(cplx) * n);
}

/* What a thread works in. */
struct LinedPiece {

	const Lined& f;
	const Phases& all;
	const size_t nz, ny, nx;
	Working<cplx> plane, column;
	size_t x0 = 0, n = 0;

	LinedPiece(const Lined& f_, const Phases& a) : f(f_), all(a), nz(f_.n[0]), ny(f_.n[1]), nx(f_.n[2]), plane(ny * LINED), column(nz * LINED) {}

	/* A partition's phase encodes, or `m` of them. */
	void transform(cplx* of, size_t m, bool forward) const
	{
		const int64_t shape[2] = { (int64_t)m, (int64_t)LINED }, strides[2] = { (int64_t)LINED, 1 };

		mrlang_cpu_fft_strided_f32(of, 2, shape, strides, 1, forward, 1., 1);
	}

	Column columns(void) { return Column{ f, all, x0, n, column.data() }; }
	cplx* lines(size_t coil) const { return f.lines + coil * f.between[0]; }

	/* A row of the image, and what is added up for it onto it. */
	__attribute__((always_inline)) void read(size_t g, cplx* __restrict to) const
	{
		const cplx* const __restrict from = f.from + g + x0;

		ask_for(from + MRLANG_FOLD_AHEAD * nx, n * sizeof(cplx));

		if (LINED == n) {

			memcpy((void*)to, from, sizeof(cplx) * LINED);

		} else {

			memset((void*)to, 0, sizeof(cplx) * LINED);
			memcpy((void*)to, from, sizeof(cplx) * n);
		}

		if (f.scale)
			weighted(to, f.scale + g + x0, 1, n);
	}

	__attribute__((always_inline)) void write(size_t g, cplx* __restrict from) const
	{
		cplx* const __restrict to = f.image + g + x0;

		ask_for(to + MRLANG_FOLD_AHEAD * nx, n * sizeof(cplx));

		if (f.scale)
			weighted(from, f.scale + g + x0, 1, n);

		if (!f.adds)
			memcpy((void*)to, from, sizeof(cplx) * n);
		else
			MRLANG_APART
			for (size_t x = 0; x < n; x++)
				put(to, x, cadd(at(to, x), at(from, x)));
	}
};

/* Maps as they lie, or made into a piece: a coil's partition times its map, transformed along
 * its phase encodes, of which those with lines are kept. */
template <class Map>
struct LinedMaps : LinedPiece {

	const Folding& fold;
	PieceMaps<Map>& maps;
	Working<float> image, sums;	/* read and written: (partitions, phase encodes, 2, LINED) */
	Working<float> pieces;	/* a partition's lines folded: (phase encodes, 2, LINED) */
	Working<float> kept;	/* (phase encodes with lines, partitions, 2, LINED) */

	LinedMaps(const Lined& f_, const Phases& a, const Folding& d, PieceMaps<Map>& m, LinedWay way) : LinedPiece(f_, a), fold(d), maps(m),
		image((LINED_BACK == way) ? 0 : nz * ny * 2 * LINED), sums((LINED_THERE == way) ? 0 : nz * ny * 2 * LINED), pieces(ny * 2 * LINED), kept(a.row.size() * nz * 2 * LINED) {}

	float* of(size_t u, size_t z) { return kept.data() + (u * nz + z) * 2 * LINED; }
	float* folded(size_t i, size_t t) { return pieces.data() + (i * fold.m + t) * 2 * LINED; }

	/* All phase encodes as places `t` of the pieces they lie in. */
	template <class F>
	void each(F f) const
	{
		for (size_t s = 0; s < fold.g; s++)
			for (size_t t = 0; t < fold.m; t++)
				f(s * fold.m + t, s, t);
	}

	/* A coil's map at row `r`. */
	__attribute__((always_inline)) void map(size_t coil, size_t r, float* to) const
	{
		alignas(64) cplx v[LINED];

		maps.ahead(coil, r, nz * ny, f.coils, n);
		lined_up(maps.maps(), coil, maps.row(r), n, v);
		apart(v, to);
	}

	void take(size_t coil) { maps.take(coil, x0, n); }

	void load(void)
	{
		for (size_t r = 0; r < nz * ny; r++) {

			alignas(64) cplx v[LINED];

			read(r * nx, v);
			apart(v, image.data() + r * 2 * LINED);
		}
	}

	void there(size_t coil)
	{
		for (size_t z = 0; z < nz; z++) {

			if (1 < fold.g)
				memset(pieces.data(), 0, sizeof(float) * pieces.size());

			each([&](size_t y, size_t s, size_t t) {

				const float* const in = image.data() + (z * ny + y) * 2 * LINED;
				alignas(64) float w[2 * LINED], v[2 * LINED];

				map(coil, z * ny + y, w);

				const auto a = LinedLanes::of(w), b = LinedLanes::of(w + LINED), p = LinedLanes::of(in), q = LinedLanes::of(in + LINED);
				const auto re = a * p - b * q, im = a * q + b * p;

				if (1 == fold.g) {

					LinedLanes::to(v, re);
					LinedLanes::to(v + LINED, im);
					together(v, plane.data() + y * LINED);
				}

				for (size_t i = 0; (1 < fold.g) && (i < fold.residue.size()); i++) {

					float* const to = folded(i, t);
					const cplx by = fold.pieces[i * fold.g + s];

					LinedLanes::to(to, LinedLanes::of(to) + by.x * re - by.y * im);
					LinedLanes::to(to + LINED, LinedLanes::of(to + LINED) + by.x * im + by.y * re);
				}
			});

			for (size_t i = 0; i < fold.residue.size(); i++) {

				cplx* const line = plane.data() + i * fold.m * LINED;

				for (size_t t = 0; (1 < fold.g) && (t < fold.m); t++)
					together(turned_by(folded(i, t), fold.turns[i * fold.m + t]), line + t * LINED);

				transform(line, fold.m, true);
			}

			for (size_t u = 0; u < all.row.size(); u++)
				apart(plane.data() + fold.place[u] * LINED, of(u, z));
		}
	}

	static const float* turned_by(float* v, cplx by)
	{
		const auto p = LinedLanes::of(v), q = LinedLanes::of(v + LINED);

		LinedLanes::to(v, by.x * p - by.y * q);
		LinedLanes::to(v + LINED, by.x * q + by.y * p);
		return v;
	}

	void clear(void) { memset(sums.data(), 0, sizeof(float) * sums.size()); }

	void back(size_t coil)
	{
		for (size_t z = 0; z < nz; z++) {

			memset((void*)plane.data(), 0, sizeof(cplx) * fold.residue.size() * fold.m * LINED);

			for (size_t u = 0; u < all.row.size(); u++)
				together(of(u, z), plane.data() + fold.place[u] * LINED);

			for (size_t i = 0; i < fold.residue.size(); i++) {

				cplx* const line = plane.data() + i * fold.m * LINED;

				transform(line, fold.m, false);

				for (size_t t = 0; t < fold.m; t++) {

					apart(line + t * LINED, folded(i, t));
					turned_by(folded(i, t), other_half(fold.turns[i * fold.m + t]));
				}
			}

			each([&](size_t y, size_t s, size_t t) {

				float* const to = sums.data() + (z * ny + y) * 2 * LINED;
				alignas(64) float w[2 * LINED];
				LinedLanes::all re = {}, im = {};

				map(coil, z * ny + y, w);

				for (size_t i = 0; i < fold.residue.size(); i++) {

					const auto p = LinedLanes::of(folded(i, t)), q = LinedLanes::of(folded(i, t) + LINED);
					const cplx by = fold.pieces[i * fold.g + s];

					re += by.x * p + by.y * q;
					im += by.x * q - by.y * p;
				}

				const auto a = LinedLanes::of(w), b = LinedLanes::of(w + LINED);

				LinedLanes::to(to, LinedLanes::of(to) + a * re + b * im);
				LinedLanes::to(to + LINED, LinedLanes::of(to + LINED) + a * im - b * re);
			});
		}
	}

	void store(void)
	{
		for (size_t r = 0; r < nz * ny; r++) {

			alignas(64) cplx v[LINED];

			together(sums.data() + r * 2 * LINED, v);
			write(r * nx, v);
		}
	}
};

/* The kernels of all coils on the partitions, (coils, partitions, m[1], m[2]), with the phases
 * of `shifts`: once for all places of the readout. */
inline std::vector<cplx> on_partitions(const MadeOf& made, const Shifts& shifts, size_t coils)
{
	const Matrix& z = made.by[0];
	const size_t m = made.by[1].m, mx = made.by[2].m;
	std::vector<cplx> out(coils * z.n * m * mx);

	over_threads(coils * z.n, [&](size_t begin, size_t end) {

		for (size_t i = begin; i < end; i++) {

			const cplx* const core = made.from.core + i / z.n * z.m * m * mx;
			cplx* const to = out.data() + i * m * mx;

			for (size_t k = 0; k < z.m; k++) {

				const size_t e = i % z.n * z.m + k;
				const cplx by = { z.re[e], z.im[e] };

				MRLANG_APART
				for (size_t j = 0; j < m * mx; j++)
					put(to, j, cadd(at(to, j), cmul(by, at(core, k * m * mx + j))));
			}

			for (size_t j = 0; j < m * mx; j++)
				to[j] = cmul(shifts.by[j / mx], to[j]);
		}
	});

	return out;
}

/* Maps as k-space kernels: of the image a spectrum along the phase encodes, which all coils
 * read; of a coil its kernel, taken onto the places of the readout. */
struct LinedKernels : LinedPiece {

	const std::vector<cplx>& core;		/* `on_partitions` */
	const std::vector<size_t>& meet;	/* (phase encodes with lines, m[1]): places of the spectrum */
	Maker& maker;
	Working<float> spectrum, sums;	/* read and written: (partitions, phase encodes, 2, LINED) */
	Working<float> kept;	/* (phase encodes with lines, partitions, 2, LINED) */

	LinedKernels(const Lined& f_, const Phases& a, const std::vector<cplx>& c, const std::vector<size_t>& at, Maker& m, LinedWay way) : LinedPiece(f_, a), core(c), meet(at),
		maker(m), spectrum((LINED_BACK == way) ? 0 : nz * ny * 2 * LINED), sums((LINED_THERE == way) ? 0 : nz * ny * 2 * LINED), kept(a.row.size() * nz * 2 * LINED) {}

	/* In `maker.b`: (partitions, m[1], LINED), the imaginary parts behind all real ones. */
	void take(size_t coil)
	{
		const size_t rows = nz * maker.y.m, mx = maker.x.m;
		const cplx* const from = core.data() + coil * rows * mx;
		float* const re = maker.b.data();
		size_t i = 0;

		for (; i + ROWS <= rows; i += ROWS)
			onto_x<ROWS>(from + i * mx, re + i * LINED, re + (rows + i) * LINED);

		for (; i < rows; i++)
			onto_x<1>(from + i * mx, re + i * LINED, re + (rows + i) * LINED);
	}

	/* As many rows at a time as there are registers for, which do not wait for one another. */
#ifdef __AVX512F__
	static const size_t ROWS = 4;
#else
	static const size_t ROWS = 1;
#endif

	template <size_t R>
	void onto_x(const cplx* from, float* re, float* im) const
	{
		const size_t mx = maker.x.m;
		LinedLanes::all rr[R] = {}, ri[R] = {}, ir[R] = {}, ii[R] = {};

		for (size_t j = 0; j < mx; j++) {

			const float* const by = maker.along.data() + j * 2 * maker.wide + x0;
			const auto p = LinedLanes::of(by), q = LinedLanes::of(by + maker.wide);

			for (size_t i = 0; i < R; i++) {

				const cplx v = from[i * mx + j];

				rr[i] += v.x * p;
				ri[i] += v.x * q;
				ir[i] += v.y * p;
				ii[i] += v.y * q;
			}
		}

		for (size_t i = 0; i < R; i++) {

			LinedLanes::to(re + i * LINED, rr[i] - ii[i]);
			LinedLanes::to(im + i * LINED, ri[i] + ir[i]);
		}
	}

	float* of(size_t u, size_t z) { return kept.data() + (u * nz + z) * 2 * LINED; }

	/* `R` phase encodes of a partition, from `u` on: a coil's kernel times the spectrum
	 * around each.  Several at once read the kernel once, and it stays in the nearest
	 * cache, as the partition's spectrum does in the next. */
	template <size_t R>
	void meets(size_t u, size_t z)
	{
		const size_t m = maker.y.m;
		const size_t* const at = meet.data() + u * m;
		const float* const re = maker.b.data() + z * m * LINED;
		const float* const im = re + nz * m * LINED;
		const float* const from = spectrum.data() + z * ny * 2 * LINED;
		LinedLanes::all sr[R] = {}, si[R] = {};

		for (size_t k = 0; k < m; k++) {

			const auto a = LinedLanes::of(re + k * LINED), b = LinedLanes::of(im + k * LINED);

			for (size_t i = 0; i < R; i++) {

				const float* const v = from + at[i * m + k] * 2 * LINED;
				const auto p = LinedLanes::of(v), q = LinedLanes::of(v + LINED);

				sr[i] = sr[i] + a * p - b * q;
				si[i] = si[i] + a * q + b * p;
			}
		}

		for (size_t i = 0; i < R; i++) {

			LinedLanes::to(of(u + i, z), sr[i]);
			LinedLanes::to(of(u + i, z) + LINED, si[i]);
		}
	}

	/* The adjoint, added to the spectrum. */
	void parts(size_t u, size_t z)
	{
		const size_t m = maker.y.m;
		const size_t* const at = meet.data() + u * m;
		const float* const re = maker.b.data() + z * m * LINED;
		const float* const im = re + nz * m * LINED;
		float* const to = sums.data() + z * ny * 2 * LINED;
		const auto p = LinedLanes::of(of(u, z)), q = LinedLanes::of(of(u, z) + LINED);

		for (size_t k = 0; k < m; k++) {

			const auto a = LinedLanes::of(re + k * LINED), b = LinedLanes::of(im + k * LINED);
			float* const v = to + at[k] * 2 * LINED;

			LinedLanes::to(v, LinedLanes::of(v) + a * p + b * q);
			LinedLanes::to(v + LINED, LinedLanes::of(v + LINED) + a * q - b * p);
		}
	}

	void load(void)
	{
		for (size_t z = 0; z < nz; z++) {

			for (size_t y = 0; y < ny; y++)
				read((z * ny + y) * nx, plane.data() + y * LINED);

			transform(plane.data(), ny, true);

			for (size_t y = 0; y < ny; y++)
				apart(plane.data() + y * LINED, spectrum.data() + (z * ny + y) * 2 * LINED);
		}
	}

	void there(size_t)
	{
		for (size_t z = 0; z < nz; z++) {

			const size_t rows = all.row.size();
			size_t u = 0;

			for (; u + 4 <= rows; u += 4)
				meets<4>(u, z);

			for (; u < rows; u++)
				meets<1>(u, z);
		}
	}

	void clear(void) { memset(sums.data(), 0, sizeof(float) * sums.size()); }

	void back(size_t)
	{
		for (size_t z = 0; z < nz; z++)
			for (size_t u = 0; u < all.row.size(); u++)
				parts(u, z);
	}

	void store(void)
	{
		for (size_t z = 0; z < nz; z++) {

			for (size_t y = 0; y < ny; y++)
				together(sums.data() + (z * ny + y) * 2 * LINED, plane.data() + y * LINED);

			transform(plane.data(), ny, false);

			for (size_t y = 0; y < ny; y++)
				write((z * ny + y) * nx, plane.data() + y * LINED);
		}
	}
};

/* All coils of a few places before the next ones.  There and back the image may be
 * written over: a piece of it is read first. */
template <class Piece, class Next>
void lined_pieces(Piece& piece, LinedWay way, Next next)
{
	for (size_t tile; next(tile);) {

		piece.x0 = tile * LINED;
		piece.n = std::min(LINED, piece.nx - piece.x0);

		if (LINED_BACK != way)
			piece.load();

		if (LINED_THERE != way)
			piece.clear();

		for (size_t coil = 0; coil < piece.f.coils; coil++) {

			piece.take(coil);

			if (LINED_BACK != way)
				piece.there(coil);

			for (size_t u = 0; u < piece.all.row.size(); u++) {

				if (LINED_THERE == way)
					piece.columns().there(piece.of(u, 0), u, piece.lines(coil));
				else if (LINED_BACK == way)
					piece.columns().back(piece.of(u, 0), u, piece.lines(coil));
				else
					piece.columns().both(piece.of(u, 0), u);
			}

			if (LINED_THERE != way)
				piece.back(coil);
		}

		if (LINED_THERE != way)
			piece.store();
	}
}

/* Before the threads: a line that is only padding is zero. */
inline bool lined_starts(const Lined& f, LinedWay way)
{
	const size_t P = f.across ? f.partitions : f.n[0];

	for (size_t l = 0; l < f.count; l++) {

		if ((0 <= f.at[l]) && (P * f.n[1] <= (size_t)f.at[l]))
			return false;

		for (size_t c = 0; (LINED_THERE == way) && (0 > f.at[l]) && (c < f.coils); c++)
			memset((void*)(f.lines + c * f.between[0] + l * f.between[1]), 0, sizeof(cplx) * f.n[2]);
	}

	return true;
}

template <class Map>
int lined_with(const Lined& f, const Phases& all, const Map& map, LinedWay way)
{
	const Folding fold(all, f.n[1]);

	over_tiles((f.n[2] + LINED - 1) / LINED, [&](auto next) {

		Columned shape = {};

		std::copy(f.n, f.n + 3, shape.n);

		Working<cplx> room(PieceMaps<Map>::room(f.n[0] * f.n[1] * LINED));
		PieceMaps<Map> maps(shape, map, LINED, room.data());
		LinedMaps<Map> piece(f, all, fold, maps, way);

		lined_pieces(piece, way, next);
	});

	return 0;
}

template <class Map>
int lined(const Lined& f, const Map& map, LinedWay way)
{
	return lined_starts(f, way) ? lined_with(f, Phases(f), map, way) : 1;
}

inline int lined(const Lined& of, const Made& m, LinedWay way)
{
	if ((0 == m.m[0]) || (0 == m.m[1]) || (0 == m.m[2]) || !lined_starts(of, way))
		return 1;

	Lined f = of;

	f.scale = m.scale;

	const Phases all(f);
	const MadeOf made(m, f.n);
	const Shifts shifts(made.by[1]);

	/* Kernels that are not on the frequencies of the image's own grid need the maps in full. */
	if (!shifts.all)
		return lined_with(f, all, made, way);

	std::vector<size_t> meet;

	for (size_t y : all.row)
		for (size_t s : shifts.shift)
			meet.push_back((y + f.n[1] - s) % f.n[1]);

	const std::vector<cplx> core = on_partitions(made, shifts, f.coils);

	over_tiles((f.n[2] + LINED - 1) / LINED, [&](auto next) {

		Maker maker(made.from, made.by, LINED);
		LinedKernels piece(f, all, core, meet, maker, way);

		lined_pieces(piece, way, next);
	});

	return 0;
}

#else

/* On a card two passes, compiled once for all kernels (acquired.cu).  0: done; 1: not
 * for these, and nothing was written; 4: the card refused a launch. */
int lined(const Lined& f, const Maps& map, LinedWay way);
int lined(const Lined& f, const PairMaps& map, LinedWay way);
int lined(const Lined& f, const Made& map, LinedWay way);

#endif

} // namespace mrlang_lines

#endif
