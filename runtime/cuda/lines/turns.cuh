/* Passes of a volume whose lines are moved along one axis after another: a
 * transform, a phase that follows from the place, the transform back, and so on
 * along other axes.  What `mri-emit-lines` writes for a product of such legs
 * (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitTurns`; the rule is
 * `rules::Legs`).  A rotation is five of them.
 *
 * After bartorch's src/csrc/ops/rows.cu and src/bartorch/linop/_rigid.py.
 */
#ifndef MRLANG_TURNS_CUH
#define MRLANG_TURNS_CUH

#include <math.h>
#include <string.h>

#ifdef MRLANG_LINES_LIBRARY
#include <mutex>
#endif

#include "lines.cuh"

namespace mrlang_lines MRLANG_LOCAL {

enum { TURNS_ONE = 0, TURNS_CHANGE = 1, TURNS_GATHER = 2 };

/* How many volumes that is. */
template <unsigned Way>
struct turns_volumes {

	enum : unsigned { count = (TURNS_ONE == Way) ? 1 : 2 };
};

#ifndef MRLANG_LINES_LIBRARY

/* exp(i pi x) */
MRLANG_DEVICE cplx turn_of(float x)
{
	cplx v;
#ifdef __CUDA_ARCH__
	sincospif(x, &v.y, &v.x);
#else
	v.x = (float)cos(M_PI * (double)x);
	v.y = (float)sin(M_PI * (double)x);
#endif
	return v;
}

#endif

#ifdef MRLANG_LINES_LIBRARY

/* The legs of a product: the numbers of `mri.ramp`, those of several along one
 * axis added. */
struct Leg {

	unsigned axis;
	double lo, hi, moved;
	double* by;	/* of a `mri.dual_ramp`: what the numbers change by, or where the sums go */

	void add(const double* row, double sign)
	{
		lo += sign * row[0];
		hi += sign * row[1];
		moved += sign * row[2];
	}

	void change(double* row) { by = row; }

	/* The change as a leg of its own. */
	Leg rate(void) const { return Leg{ axis, by[0], by[1], by[2], nullptr }; }
};

#ifndef MRLANG_TURNS_TILE
#define MRLANG_TURNS_TILE 16
#endif

/* The phases of a leg: `step` is what they go on by from one frequency to the
 * next, in the line at (lo, hi). */
struct Ramp {

	Leg leg;
	size_t P;
	double lo0, hi0;

	Ramp(const Leg& _leg, const size_t* n)
		: leg(_leg), P(n[_leg.axis]), lo0((double)(n[(2 == _leg.axis) ? 1 : 2] / 2)), hi0((double)(n[(0 == _leg.axis) ? 1 : 0] / 2))
	{
	}

	double step(size_t lo, size_t hi) const
	{
		return -2. * M_PI * (leg.moved + leg.lo * ((double)lo - lo0) + leg.hi * ((double)hi - hi0)) / (double)P;
	}

	/* The sum over the frequencies of the line at (lo, hi), for each number. */
	void gathered(double* found, double sum, size_t lo, size_t hi) const
	{
		sum *= 2. * M_PI / ((double)P * (double)P);
		found[0] += sum * ((double)lo - lo0);
		found[1] += sum * ((double)hi - hi0);
		found[2] += sum;
	}

	/* Whether no line moves by more than rounding. */
	static bool still(const Leg& l, const size_t* n)
	{
		const double lo = (double)n[(2 == l.axis) ? 1 : 2], hi = (double)n[(0 == l.axis) ? 1 : 0];

		return fabs(l.lo) * lo + fabs(l.hi) * hi + fabs(l.moved) <= 1e-9;
	}
};

/* Frequencies between two phases that are worked out afresh. */
enum { TURNS_FRESH = 16 };

/* W lines side by side, `S` entries from one frequency to the next.  Of two volumes,
 * a and b, first what they have to do with each other at a frequency f, in the same
 * trip: b += i f rate a, or sum += f Re (conj(b) (-i a)); the phases do not change it. */
template <unsigned W, unsigned Way>
void ramped_columns(cplx* a, cplx* b, size_t P, size_t S, const double* step, const double* rate, double* sum)
{
	alignas(64) double at_re[W], at_im[W], by_re[W], by_im[W];
	alignas(64) float s_re[W], s_im[W], p_re[W], p_im[W], r[W], part[W];

	for (unsigned w = 0; w < W; w++) {

		r[w] = (TURNS_CHANGE == Way) ? (float)rate[w] : 0.f;
		s_re[w] = (float)cos(step[w]);
		s_im[w] = (float)sin(step[w]);
		by_re[w] = cos(step[w] * TURNS_FRESH);
		by_im[w] = sin(step[w] * TURNS_FRESH);
		at_re[w] = 1.;
		at_im[w] = 0.;
	}

	const auto turned = [&](float* __restrict v, float sign) {

		MRLANG_LANES
		for (unsigned w = 0; w < W; w++) {

			const float re = v[2 * w], im = v[2 * w + 1], pi = sign * p_im[w];

			v[2 * w] = re * p_re[w] - im * pi;
			v[2 * w + 1] = re * pi + im * p_re[w];
		}
	};

	/* Entry e, which is frequency f, at the phases or their conjugates. */
	const auto times = [&](size_t e, float f, float sign) {

		float* __restrict x = (float*)(a + e * S);
		float* __restrict y = (float*)((TURNS_ONE == Way) ? nullptr : b + e * S);

		if constexpr (TURNS_CHANGE == Way) {

			MRLANG_LANES
			for (unsigned w = 0; w < W; w++) {

				const float c = f * r[w], re = x[2 * w], im = x[2 * w + 1];

				y[2 * w] -= c * im;
				y[2 * w + 1] += c * re;
			}
		}

		if constexpr (TURNS_GATHER == Way) {

			MRLANG_LANES
			for (unsigned w = 0; w < W; w++)
				part[w] += f * (y[2 * w] * x[2 * w + 1] - y[2 * w + 1] * x[2 * w]);
		}

		turned(x, sign);

		if constexpr (TURNS_ONE != Way)
			turned(y, sign);
	};

	for (size_t from = 0; from <= P / 2; from += TURNS_FRESH) {

		MRLANG_LANES
		for (unsigned w = 0; w < W; w++) {

			const double re = at_re[w] * by_re[w] - at_im[w] * by_im[w];

			p_re[w] = (float)at_re[w];
			p_im[w] = (float)at_im[w];
			at_im[w] = at_re[w] * by_im[w] + at_im[w] * by_re[w];
			at_re[w] = re;
			part[w] = 0.f;
		}

		for (size_t k = from; (k < from + TURNS_FRESH) && (k <= P / 2); k++) {

			if (k < (P + 1) / 2)
				times(k, (float)k, 1.f);

			if (0 != k)
				times(P - k, -(float)k, -1.f);

			MRLANG_LANES
			for (unsigned w = 0; w < W; w++) {

				const float re = p_re[w] * s_re[w] - p_im[w] * s_im[w];

				p_im[w] = p_re[w] * s_im[w] + p_im[w] * s_re[w];
				p_re[w] = re;
			}
		}

		for (unsigned w = 0; (TURNS_GATHER == Way) && (w < W); w++)
			sum[w] += (double)part[w];
	}
}

/* The same for one line whose frequencies are neighbours; gives the sum. */
template <unsigned Way>
double ramped_row(cplx* a, cplx* b, size_t P, double step, double rate)
{
	double sum = 0.;
	alignas(64) float b_re[TURNS_FRESH], b_im[TURNS_FRESH];
	const double one_re = cos(step), one_im = sin(step);
	double re = 1., im = 0.;

	const auto on = [](double& x, double& y, double by_x, double by_y) {

		const double t = x * by_x - y * by_y;

		y = x * by_y + y * by_x;
		x = t;
	};

	for (unsigned i = 0; i < TURNS_FRESH; i++) {

		b_re[i] = (float)re;
		b_im[i] = (float)im;
		on(re, im, one_re, one_im);
	}

	const double far_re = re, far_im = im;
	const size_t half = (P + 1) / 2;

	for (unsigned side = 0; side < 2; side++) {

		const size_t begin = side ? half : 0, end = side ? P : half;
		const double at = step * ((double)begin - (side ? (double)P : 0.));

		re = cos(at);
		im = sin(at);

		for (size_t from = begin; from < end; from += TURNS_FRESH) {

			const float c = (float)re, s = (float)im;
			const unsigned many = (end - from < TURNS_FRESH) ? (unsigned)(end - from) : TURNS_FRESH;
			const float f0 = (float)from - (side ? (float)P : 0.f), r = (float)rate;
			float* __restrict v = (float*)(a + from);
			float* __restrict u = (float*)((TURNS_ONE == Way) ? nullptr : b + from);

			if constexpr (TURNS_GATHER == Way) {

				float part = 0.f;

				_Pragma("omp simd reduction(+ : part)")
				for (unsigned i = 0; i < many; i++)
					part += (f0 + (float)(int)i) * (u[2 * i] * v[2 * i + 1] - u[2 * i + 1] * v[2 * i]);

				sum += (double)part;
			}

			MRLANG_LANES
			for (unsigned i = 0; i < many; i++) {

				const float p = c * b_re[i] - s * b_im[i], q = c * b_im[i] + s * b_re[i];
				const float x = v[2 * i], y = v[2 * i + 1];

				if constexpr (TURNS_ONE != Way) {

					const float d = (TURNS_CHANGE == Way) ? r * (f0 + (float)(int)i) : 0.f;
					const float z = u[2 * i] - d * y, t = u[2 * i + 1] + d * x;

					u[2 * i] = z * p - t * q;
					u[2 * i + 1] = z * q + t * p;
				}

				v[2 * i] = x * p - y * q;
				v[2 * i + 1] = x * q + y * p;
			}

			on(re, im, far_re, far_im);
		}
	}

	return sum;
}

/* `many` neighbours from place g on, by the kernel's load and store: summed
 * over the coils on the way in, given to each on the way out. */
template <bool Coils, class Op>
void turns_in(const Op op, size_t g, size_t many, cplx* __restrict v)
{
	MRLANG_APART
	for (size_t i = 0; i < many; i++)
		v[i] = op.load(0, g + i);

	for (size_t c = 1; Coils && (c < op.coils); c++) {

		MRLANG_APART
		for (size_t i = 0; i < many; i++)
			v[i] = cadd(v[i], op.load(c, g + i));
	}

	MRLANG_APART
	for (size_t i = 0; i < (Op::Taken ? many : 0); i++)
		v[i] = op.taken(g + i, v[i]);
}

/* `v` may be the first coil's place in the output.  What all coils are given is worked
 * out once for them, a few entries at a time. */
template <bool Coils, class Op>
void turns_out(const Op op, size_t g, size_t many, const cplx* v)
{
	enum { FEW = 256 };
	cplx held[FEW];

	for (size_t from = 0; from < many; from += FEW) {

		const size_t few = (many - from < FEW) ? (many - from) : FEW, at = g + from;

		MRLANG_APART
		for (size_t i = 0; i < few; i++)
			held[i] = op.given(at + i, v[from + i]);

		for (size_t c = 0; c < (Coils ? op.coils : 1); c++) {

			MRLANG_APART
			for (size_t i = 0; i < few; i++)
				op.store(c, at + i, held[i]);
		}
	}
}

/* Entries of a volume from one place to another, mostly a tile's width of them: said to
 * the compiler, that is a few moves and no call (2 of 25 ms for a volume, against 5). */
inline void turns_copy(cplx* to, const cplx* from, size_t many)
{
	if (to == from)
		return;

	if (MRLANG_TURNS_TILE == many)
		memcpy((void*)to, from, sizeof(cplx) * MRLANG_TURNS_TILE);
	else
		memcpy((void*)to, from, sizeof(cplx) * many);
}

/* The legs over one volume, or over two.  Between trips a volume lies in the output
 * (in the first coil's, where there are several).  Where the answer is added to what
 * the output holds, or there is none, in the input, if nobody needs that any more, or
 * in memory of its own.  Of two, the input may lack the second, which is zero then,
 * and the output the first, which nobody wants. */
template <bool In, bool Out, unsigned Way, class Op>
int turn_volumes(const Op* op, const Leg* legs, unsigned count)
{
	constexpr unsigned N = turns_volumes<Way>::count;
	constexpr bool Gathers = (TURNS_GATHER == Way), Changes = (TURNS_CHANGE == Way);
	std::vector<Ramp> kept;

	for (unsigned l = 0; l < count; l++)
		if (Gathers || !Ramp::still(legs[l], op[0].n) || (Changes && !Ramp::still(legs[l].rate(), op[0].n)))
			kept.push_back(Ramp(legs[l], op[0].n));

	const size_t nz = op[0].n[0], ny = op[0].n[1], nx = op[0].n[2];
	std::vector<size_t> cuts(1, 0);

	for (size_t l = 1; l < kept.size(); l++)
		if ((2 == kept[l].leg.axis) || (2 == kept[l - 1].leg.axis))
			cuts.push_back(l);

	cuts.push_back(kept.size());

	const size_t trips = cuts.size() - 1;
	std::vector<cplx> own[N];
	cplx* work[N];
	bool there[N], stays[N];	/* what the last trip leaves is the answer */

	for (unsigned v = 0; v < N; v++) {

		there[v] = (nullptr != op[v].dst);
		stays[v] = there[v] && Op::Plain && !op[v].adds;
		work[v] = op[v].dst;

		if (there[v] && (!op[v].adds || (1 == trips)))
			continue;

		if (!In && op[v].spends && (nullptr != op[v].src)) {

			work[v] = const_cast<cplx*>(op[v].src);

		} else {

			own[v].resize(op[v].V);
			work[v] = own[v].data();
		}
	}

	std::vector<double> sums(Gathers ? 3 * kept.size() : 0, 0.);
	std::mutex adding;

	/* What a thread found, of the legs from..to. */
	const auto found = [&](const double* mine, size_t from, size_t to) {

		if (!Gathers)
			return;

		const std::lock_guard<std::mutex> lock(adding);

		for (size_t i = 3 * from; i < 3 * to; i++)
			sums[i] += mine[i - 3 * from];
	};

	for (size_t t = 0; t < trips; t++) {

		const size_t from = cuts[t], to = cuts[t + 1];
		const bool first = (0 == t), last = (t + 1 == trips);

		const auto fetch = [&](unsigned v, size_t g, size_t many, cplx* to) {

			if (!first)
				turns_copy(to, work[v] + g, many);
			else if (nullptr != op[v].src)
				(In || Op::Taken) ? turns_in<In>(op[v], g, many, to) : turns_copy(to, op[v].src + g, many);
			else
				memset((void*)to, 0, sizeof(cplx) * many);
		};

		const auto put = [&](unsigned v, size_t g, size_t many, const cplx* from) {

			if (!last || stays[v])
				turns_copy(work[v] + g, from, many);
			else if (there[v])
				turns_out<Out>(op[v], g, many, from);
		};

		/* Volumes that a transform has nothing to do for: zero still, or not wanted. */
		const auto idle = [&](unsigned v, size_t l, bool forward) {

			return forward ? (first && (from == l) && (nullptr == op[v].src)) : (last && (l + 1 == to) && !there[v]);
		};

		if ((from == to) || (2 == kept[from].leg.axis)) {

			/* Along the innermost axis a few rows at a time, where they lie
			 * if they have a place. */
			const size_t rows = nz * ny, T = 8;
			const int64_t strides[2] = { (int64_t)nx, 1 };

			over_threads((rows + T - 1) / T, [&](size_t begin, size_t end) {

				std::vector<cplx> room[N];
				std::vector<double> mine(Gathers ? 3 * (to - from) : 0, 0.);
				bool here[N];

				for (unsigned v = 0; v < N; v++) {

					here[v] = !last || !there[v] || !op[v].adds;
					room[v].resize(here[v] ? 0 : T * nx);
				}

				for (size_t u = begin; u < end; u++) {

					const size_t r0 = u * T, high = (rows - r0 < T) ? (rows - r0) : T;
					const int64_t shape[2] = { (int64_t)high, (int64_t)nx };
					cplx* x[N];

					for (unsigned v = 0; v < N; v++) {

						x[v] = here[v] ? work[v] + r0 * nx : room[v].data();

						if (first || !here[v])
							fetch(v, r0 * nx, high * nx, x[v]);
					}

					for (size_t l = from; l < to; l++) {

						for (unsigned v = 0; v < N; v++)
							if (!idle(v, l, true))
								mrlang_cpu_fft_strided_f32(x[v], 2, shape, strides, 2, 1, 1.0, 1);

						for (size_t r = 0; r < high; r++) {

							const size_t lo = (r0 + r) % ny, hi = (r0 + r) / ny;

							const double rate = Changes ? Ramp(kept[l].leg.rate(), op[0].n).step(lo, hi) : 0.;
							const double sum = ramped_row<Way>(x[0] + r * nx, (1 < N) ? x[N - 1] + r * nx : nullptr, nx, kept[l].step(lo, hi), rate);

							if (Gathers)
								kept[l].gathered(&mine[3 * (l - from)], sum, lo, hi);
						}

						for (unsigned v = 0; v < N; v++)
							if (!idle(v, l, false))
								mrlang_cpu_fft_strided_f32(x[v], 2, shape, strides, 2, 0, 1.0 / (double)nx, 1);
					}

					for (unsigned v = 0; v < N; v++)
						if (last && there[v] && !stays[v])
							turns_out<Out>(op[v], r0 * nx, high * nx, x[v]);
				}

				found(mine.data(), from, to);
			});

			continue;
		}

		/* The others on a few columns, all legs up to the next one along x. */
		const size_t T = MRLANG_TURNS_TILE;

		over_threads((nx + T - 1) / T, [&](size_t begin, size_t end) {

			std::vector<cplx> room[N];
			std::vector<double> mine(Gathers ? 3 * (to - from) : 0, 0.);

			for (unsigned v = 0; v < N; v++)
				room[v].resize(nz * ny * T);

			for (size_t u = begin; u < end; u++) {

				const size_t x0 = u * T, wide = (nx - x0 < T) ? (nx - x0) : T;

				for (unsigned v = 0; v < N; v++) {

					for (size_t r = 0; r < nz * ny; r++) {

						fetch(v, r * nx + x0, wide, room[v].data() + r * T);

						for (size_t w = wide; w < T; w++)
							room[v][r * T + w] = czero();
					}
				}

				for (size_t l = from; l < to; l++) {

					const Ramp& ramp = kept[l];
					const Ramp rate(Changes ? ramp.leg.rate() : ramp.leg, op[0].n);
					const bool y = (1 == ramp.leg.axis);
					const int64_t along[2][3] = { { (int64_t)nz, (int64_t)(ny * T), 0 }, { (int64_t)nz, (int64_t)ny, (int64_t)T } };
					const int64_t apart[2][3] = { { (int64_t)(ny * T), 1, 0 }, { (int64_t)(ny * T), (int64_t)T, 1 } };
					const auto transform = [&](int64_t forward, double scale) {

						for (unsigned v = 0; v < N; v++)
							if (!idle(v, l, 0 != forward))
								mrlang_cpu_fft_strided_f32(room[v].data(), y ? 3 : 2, along[y], apart[y], y ? 2 : 1, forward, scale, 1);
					};

					transform(1, 1.);

					for (size_t o = 0; o < (y ? nz : ny); o++) {

						const size_t at = o * (y ? ny * T : T), S = y ? T : ny * T;
						double step[MRLANG_TURNS_TILE], by[MRLANG_TURNS_TILE], sum[MRLANG_TURNS_TILE] = {};

						for (size_t w = 0; w < T; w++)
							step[w] = ramp.step(x0 + w, o);

						for (size_t w = 0; Changes && (w < T); w++)
							by[w] = rate.step(x0 + w, o);

						ramped_columns<MRLANG_TURNS_TILE, Way>(room[0].data() + at, (1 < N) ? room[N - 1].data() + at : nullptr, ramp.P, S, step, by, sum);

						for (size_t w = 0; Gathers && (w < wide); w++)
							ramp.gathered(&mine[3 * (l - from)], sum[w], x0 + w, o);
					}

					transform(0, 1. / (double)ramp.P);
				}

				for (unsigned v = 0; v < N; v++)
					for (size_t r = 0; r < nz * ny; r++)
						put(v, r * nx + x0, wide, room[v].data() + r * T);
			}

			found(mine.data(), from, to);
		});
	}

	for (size_t l = 0; Gathers && (l < kept.size()); l++)
		for (unsigned i = 0; i < 3; i++)
			kept[l].leg.by[i] += sums[3 * l + i];

	return 0;
}

#else

/* The same on a card, where the numbers lie: a block reads them itself, as to
 * ask for them would make the caller wait. */
struct Leg {

	unsigned axis;
	enum { MOST = 4 };
	const double* rows[MOST];
	float signs[MOST];
	unsigned many;
	double* by;	/* of a `mri.dual_ramp`: what the numbers change by, or where the sums go */

	void add(const double* row, double sign)
	{
		if (many < MOST) {

			rows[many] = row;
			signs[many] = (float)sign;
		}

		many++;
	}

	void change(double* row) { by = row; }
};

/* The volumes as the kernel takes them: how each is loaded and stored, and where it
 * lies between the passes. */
template <unsigned Way, class Op>
struct Volumes {

	Op op[turns_volumes<Way>::count];
	cplx* work[turns_volumes<Way>::count];
};

/* What a pass does at a frequency of a line that moves `by` places: `there_and_back`
 * asks for it at `line + frequency`, with the line's move found once for a run. */
struct MovedLine {

	struct At {

		float by;
		unsigned f;
		MRLANG_DEVICE At operator+(unsigned k) const { return At{ by, f + k }; }
	};

	unsigned P;

	MRLANG_DEVICE cplx mid(At at, cplx v) const
	{
		const int f = (at.f < (P + 1) / 2) ? (int)at.f : (int)at.f - (int)P;

		return cmul(v, turn_of(-2.f * ((float)f / (float)P) * at.by));
	}
};

/* What the numbers of a leg give for the line at (lo, hi), counted from the centre. */
struct Numbers {

	float lo, hi, moved;

	MRLANG_DEVICE float operator()(float at_lo, float at_hi) const { return moved + lo * at_lo + hi * at_hi; }
};

/* The two volumes of `mri.dual_ramp` at their frequencies, line c of the first and
 * line c + W of the second: `there_and_back` for both at once, since what is added to
 * the second, or summed, needs the first.  `At` as `Numbers`; the sums are the
 * thread's, still without their scale. */
struct Pair {

	Numbers by, rate;
	unsigned P;
	double lo, hi, sum;

	/* Frequency f of a line, whose sum is `part`. */
	template <bool Gathers>
	MRLANG_DEVICE void mid(float moves, float changes, unsigned f, cplx& a, cplx& b, float& part) const
	{
		const float k = (float)((f < (P + 1) / 2) ? (int)f : (int)f - (int)P), turns = -2.f * (k / (float)P);
		const cplx turn = turn_of(turns * moves);

		if (Gathers) {

			part += k * (b.x * a.y - b.y * a.x);

		} else {

			const float c = (float)M_PI * turns * changes;

			b = cplx{ b.x - c * a.y, b.y + c * a.x };
		}

		a = cmul(a, turn);
		b = cmul(b, turn);
	}

	MRLANG_DEVICE void add(float part, float at_lo, float at_hi)
	{
		const double p = (double)part;

		lo += p * (double)at_lo;
		hi += p * (double)at_hi;
		sum += p;
	}
};

/* `turned_round` for both. */
template <unsigned S, bool Gathers, class L, class Where>
MRLANG_DEVICE void paired_round(cplx* tile, Row Q, unsigned W, L l, unsigned live, unsigned tid, unsigned nthreads, const Where& where, Pair& pair)
{
	constexpr unsigned run = 1u << S;
	const unsigned items = (l.P >> S) * W, apart = l.P >> S;

	for (unsigned k = tid; k < items; k += nthreads) {

		unsigned c, m;
		split(k, W, &c, &m);

		if (c >= live)
			continue;

		const unsigned base = m << S;
		const auto p = spots_of<(S > 3)>(Q, base, 0, c);
		cplx* const at = tile + p.first;
		cplx a[run], b[run];

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++) {

			a[i] = at[p[i]];
			b[i] = at[p[i] + W];
		}

		butterfly<S>::forward(a);
		butterfly<S>::forward(b);

		float at_lo, at_hi, part = 0.f;
		where(c, at_lo, at_hi);

		const float moves = pair.by(at_lo, at_hi), changes = Gathers ? 0.f : pair.rate(at_lo, at_hi);
		const unsigned low = order(l, base);

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++)
			pair.template mid<Gathers>(moves, changes, low + reversed(i, S) * apart, a[i], b[i], part);

		if (Gathers)
			pair.add(part, at_lo, at_hi);

		butterfly<S>::inverse(a);
		butterfly<S>::inverse(b);

		const auto back = again(p);

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++) {

			at[back[i]] = a[i];
			at[back[i] + W] = b[i];
		}
	}
}

/* `zero`: the first volume alone is there, `alone`: the second alone is wanted. */
template <bool Gathers, class L, class W2, class Where>
MRLANG_DEVICE void there_and_back_paired(cplx* tile, Row Q, unsigned W, L l, W2 tw, unsigned live, bool zero, bool alone,
		unsigned tid, unsigned nthreads, const Where& where, Pair& pair)
{
	const Passes passes = passes_of(l.log2 - before(l, l.P));
	const unsigned last = passes.steps(passes.count - 1);
	const bool round = !l.bare && (last >= 3) && (l.P > (1u << last));

	forward(tile, Q, zero ? W : 2 * W, l, tw, l.P, tid, nthreads, round ? 1 : 0);

	if (!round) {

		for (unsigned k = tid; k < l.P * W; k += nthreads) {

			unsigned c, e;
			split(k, W, &c, &e);

			if (c >= live)
				continue;

			cplx* const at = tile + (size_t)e * Q + c;
			float at_lo, at_hi, part = 0.f;

			where(c, at_lo, at_hi);
			pair.template mid<Gathers>(pair.by(at_lo, at_hi), Gathers ? 0.f : pair.rate(at_lo, at_hi), order(l, e), at[0], at[W], part);

			if (Gathers)
				pair.add(part, at_lo, at_hi);
		}

	} else if (3 == last) {

		paired_round<3, Gathers>(tile, Q, W, l, live, tid, nthreads, where, pair);

	} else {

		paired_round<4, Gathers>(tile, Q, W, l, live, tid, nthreads, where, pair);
	}

	MRLANG_SYNC();
	inverse(alone ? tile + W : tile, Q, alone ? W : 2 * W, l, tw, l.P, tid, nthreads, round ? 1 : 0);
}

/* A block's sums to the leg's, over shared memory that is free by then. */
MRLANG_DEVICE void turns_total(double* found, const Pair& pair, double* room, unsigned tid, unsigned nthreads)
{
	const double scale = 2. * M_PI / ((double)pair.P * (double)pair.P);

	MRLANG_SYNC();
	room[3 * tid] = pair.lo * scale;
	room[3 * tid + 1] = pair.hi * scale;
	room[3 * tid + 2] = pair.sum * scale;

	for (unsigned n = nthreads; n > 1; n = (n + 1) / 2) {

		MRLANG_SYNC();

		for (unsigned i = 0; (tid < n / 2) && (i < 3); i++)
			room[3 * tid + i] += room[3 * (tid + (n + 1) / 2) + i];
	}

	MRLANG_SYNC();

	if (0 != tid)
		return;

	for (unsigned i = 0; i < 3; i++) {
#ifdef __CUDA_ARCH__
		atomicAdd(found + i, room[i]);
#else
		found[i] += room[i];
#endif
	}
}

/* A pass of one leg: a block has T lines side by side, of two volumes half of them
 * each, transforms them, turns every frequency, transforms them back and puts them
 * down (`shear_ramp` of bartorch's rows.cu).  The first pass takes what the kernel
 * loads, summed over the coils, and the last gives what it stores. */
template <bool In, bool Out, unsigned Way, class Op, class L>
MRLANG_DEVICE void turned_block(const Volumes<Way, Op>& all, const Leg& leg, bool first, bool last, L l, const cplx* table,
		unsigned T, cplx* smem, size_t block, unsigned tid, unsigned nthreads)
{
	constexpr unsigned N = turns_volumes<Way>::count;
	const Op& op = all.op[0];
	const unsigned P = l.P, W = T / N;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const unsigned nx = (unsigned)op.n[2], ny = (unsigned)op.n[1], nz = (unsigned)op.n[0];
	const bool inner = (2 == leg.axis);

	Numbers by = { 0.f, 0.f, 0.f };

	/* All of them named: an array indexed at run time is the card's memory. */
	MRLANG_UNROLL
	for (unsigned i = 0; i < Leg::MOST; i++) {

		if (i >= leg.many)
			continue;

		by.lo += leg.signs[i] * (float)leg.rows[i][0];
		by.hi += leg.signs[i] * (float)leg.rows[i][1];
		by.moved += leg.signs[i] * (float)leg.rows[i][2];
	}

	/* Line c starts at `start` + c `next` and goes on by `step`. */
	const unsigned tiles = (nx + W - 1) / W, b = (unsigned)block;
	const unsigned across = inner ? 0 : b % tiles * W, other = inner ? 0 : b / tiles;
	const size_t step = inner ? 1 : ((1 == leg.axis) ? nx : (size_t)ny * nx), next = inner ? nx : 1;
	const size_t start = inner ? block * W * nx : ((1 == leg.axis) ? (size_t)other * ny * nx : (size_t)other * nx) + across;
	const size_t lines = inner ? (size_t)ny * nz : nx, from = inner ? block * W : across;

	/* Neighbouring threads have neighbours in memory. */
	const auto place = [&](unsigned k, unsigned& j, unsigned& c) {

		if (inner) {

			c = k / P;
			j = k - c * P;

		} else {

			j = k / W;
			c = k - j * W;
		}
	};

	const auto fetched = [&](unsigned v, size_t g) {

		if (!first)
			return all.work[v][g];

		if ((0 < v) && (nullptr == all.op[v].src))
			return czero();

		cplx x = all.op[v].load(0, g);

		for (size_t i = 1; In && (i < op.coils); i++)
			x = cadd(x, all.op[v].load(i, g));

		return all.op[v].taken(g, x);
	};

	const auto given = [&](unsigned v, size_t g, cplx x) {

		if (!last) {

			all.work[v][g] = x;

		} else if ((TURNS_ONE == Way) || (nullptr != all.op[v].dst)) {

			x = all.op[v].given(g, x);

			for (size_t i = Out ? op.coils : 1; 0 < i--;)
				all.op[v].store(i, g, x);
		}
	};

	/* A leg that moves nothing, as two of a rotation's five about one axis: only
	 * what comes from elsewhere or goes there has to be touched. */
	if ((TURNS_ONE == Way) && (fabsf(by.lo) * (float)(inner ? ny : nx) + fabsf(by.hi) * (float)((0 == leg.axis) ? ny : nz) + fabsf(by.moved) <= 1.e-9f)) {

		if (!first && (!last || (!Out && Op::Plain && !op.adds)))
			return;

		for (unsigned k = tid; k < P * W; k += nthreads) {

			unsigned j, c;

			place(k, j, c);

			if (from + c < lines) {

				const size_t g = start + c * next + j * step;

				given(0, g, fetched(0, g));
			}
		}

		return;
	}

	cplx* tile = staged(smem, table, l, tid, nthreads);

	for (unsigned k = tid; k < P * W; k += nthreads) {

		unsigned j, c;

		place(k, j, c);

		MRLANG_UNROLL
		for (unsigned v = 0; v < N; v++) {

			cplx x = czero();

			if (from + c < lines)
				x = fetched(v, start + c * next + j * step);

			tile[(size_t)j * Q + v * W + c] = x;
		}
	}

	MRLANG_SYNC();

	const int mid_lo = (int)((inner ? ny : nx) / 2), mid_hi = (int)(((0 == leg.axis) ? ny : nz) / 2);
	const unsigned live = (from >= lines) ? 0 : ((lines - from < W) ? (unsigned)(lines - from) : W);

	const auto where = [&](unsigned c, float& at_lo, float& at_hi) {

		const unsigned row = inner ? b * W + c : 0;

		at_lo = (float)((inner ? (int)(row % ny) : (int)(across + c)) - mid_lo);
		at_hi = (float)((inner ? (int)(row / ny) : (int)other) - mid_hi);
	};

	const bool alone = (TURNS_ONE != Way) && last && (nullptr == op.dst);
	Pair pair = { by, { 0.f, 0.f, 0.f }, P, 0., 0., 0. };

	if constexpr (TURNS_ONE == Way) {

		there_and_back(tile, Q, T, l, turns, P, 0, live, tid, nthreads, [&](unsigned c) {

			float at_lo, at_hi;

			where(c, at_lo, at_hi);
			return MovedLine::At{ by(at_lo, at_hi), 0 };

		}, MovedLine{ P });

	} else {

		if (TURNS_CHANGE == Way)
			pair.rate = { (float)leg.by[0], (float)leg.by[1], (float)leg.by[2] };

		there_and_back_paired<TURNS_GATHER == Way>(tile, Q, W, l, turns, live, first && (nullptr == all.op[N - 1].src), alone, tid, nthreads, where, pair);
	}

	const float scale = 1.f / (float)P;

	for (unsigned k = tid; k < P * W; k += nthreads) {

		unsigned j, c;

		place(k, j, c);

		if (from + c >= lines)
			continue;

		MRLANG_UNROLL
		for (unsigned v = 0; v < N; v++)
			if ((0 < v) || !alone)
				given(v, start + c * next + j * step, cscale(tile[(size_t)j * Q + v * W + c], scale));
	}

	if (TURNS_GATHER == Way)
		turns_total(leg.by, pair, reinterpret_cast<double*>(smem), tid, nthreads);
}

/* The shared memory of a block, with room for `turns_total`. */
template <unsigned Way>
size_t turns_shared(unsigned P, unsigned T, unsigned threads)
{
	const size_t lines = shared_of(P, T);

	if (TURNS_GATHER != Way)
		return lines;

	const size_t sums = 3 * sizeof(double) * threads;

	return (lines < sums) ? sums : lines;
}

#ifdef __CUDACC__

/* Two runs of sixteen values at once are 64 registers themselves: with 64 in all some of
 * them were on the stack. */
template <bool In, bool Out, unsigned Way, class Op, class L, class As = typename std::conditional<TURNS_ONE == Way, L, Heavy>::type>
__global__ MRLANG_REGISTERS(As) void turned_kernel(Volumes<Way, Op> all, Leg leg, bool first, bool last, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	turned_block<In, Out, Way>(all, leg, first, last, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <bool In, bool Out, unsigned Way, class Op>
bool turned_pass(const Volumes<Way, Op>& all, const Leg& leg, bool first, bool last, Length l, const cplx* table, unsigned T, size_t blocks)
{
	return by_length(l, [&] (auto l) {

		using L = decltype(l);
		static const Room room = room_of(turned_kernel<In, Out, Way, Op, L>);
		unsigned threads = ((0 != tune().threads) || (0 == room.registers)) ? threads_for(l.P) : filling(room.registers, shared_of(l.P, T));

		threads = (threads > room.most) ? room.most / 32 * 32 : threads;
		turned_kernel<In, Out, Way, Op, L><<<(unsigned)blocks, threads, turns_shared<Way>(l.P, T, threads), stream()>>>(all, leg, first, last, l, table, T);
		return cudaSuccess == cudaGetLastError();
	});
}

#else

/* A block as one thread that has every place, or as many as a card has
 * (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <bool In, bool Out, unsigned Way, class Op>
bool turned_pass(const Volumes<Way, Op>& all, const Leg& leg, bool first, bool last, Length l, const cplx* table, unsigned T, size_t blocks)
{
	std::vector<cplx> smem(turns_shared<Way>(l.P, T, l.P * T) / sizeof(cplx));

	for (size_t b = 0; b < blocks; b++) {

		const auto run = [&](unsigned tid, unsigned nthreads) {

			turned_block<In, Out, Way>(all, leg, first, last, l, table, T, smem.data(), b, tid, nthreads);
		};

		MRLANG_FOLD_BLOCK(l.P * T, run);
	}

	return true;
}

#endif

/* The legs over one volume or two, which lie between them where they do on a
 * processor.  1: a length whose transform is not one of these, or more ramps to a
 * leg than one can have; nothing is written then. */
template <bool In, bool Out, unsigned Way, class Op>
int turn_volumes(const Op* op, const Leg* legs, unsigned count)
{
	constexpr unsigned N = turns_volumes<Way>::count;
	unsigned kept[8], many = 0;

	for (unsigned i = 0; i < count; i++) {

		const unsigned P = (unsigned)op[0].n[legs[i].axis];
		Length l;

		if (1 == P)	/* nothing moves along an axis of one place */
			continue;

		if ((8 == many) || (legs[i].many > Leg::MOST) || !length_of(P, &l) || (nullptr == twiddles(P))
				|| (N > ((2 == legs[i].axis) ? row_tile_of(P) : tile_of(P))))
			return 1;

		kept[many++] = i;
	}

	if (0 == many)
		return 1;

	if (queried())	/* every pass reads its lines before it writes them */
		return ABLE | IN_PLACE | ADDS;

	Volumes<Way, Op> all;

	for (unsigned v = 0; v < N; v++) {

		all.op[v] = op[v];
		all.work[v] = op[v].dst;

		if ((nullptr != op[v].dst) && (!op[v].adds || (1 == many)))
			continue;

		if (!In && op[v].spends && (nullptr != op[v].src))
			all.work[v] = const_cast<cplx*>(op[v].src);
		else
			all.work[v] = (cplx*)scratch(v, op[v].V * sizeof(cplx));

		if (nullptr == all.work[v])
			return 1;
	}

	for (unsigned i = 0; i < many; i++) {

		const Leg& leg = legs[kept[i]];
		const unsigned P = (unsigned)op[0].n[leg.axis];
		const bool inner = (2 == leg.axis);
		const unsigned T = inner ? row_tile_for(P, tune().inner) : tile_for(P, tune().strided), W = T / N;
		const size_t nx = op[0].n[2], lines = op[0].V / P;
		const size_t blocks = inner ? (lines + W - 1) / W : (nx + W - 1) / W * (lines / nx);
		Length l;

		length_of(P, &l);

		if (!turned_pass<In, Out, Way>(all, leg, 0 == i, i + 1 == many, l, twiddles(P), T, blocks))
			return 4;
	}

	return 0;
}

#endif

} // namespace mrlang_lines

#endif
