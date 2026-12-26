/* Passes of a volume whose lines are moved along one axis after another: a
 * transform, a phase that follows from the place, the transform back, and so on
 * along other axes.  What `mri-emit-lines` writes for a product of such legs
 * (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitTurns`; the rule is
 * `rules::Legs`).  A rotation is five of them.
 *
 * The tiles and the phases that go on from one frequency to the next are those
 * of runtime/cpu/rigid.cpp, itself after bartorch's src/csrc/ops/rows.cu and
 * src/bartorch/linop/_rigid.py.
 */
#ifndef MRLANG_TURNS_CUH
#define MRLANG_TURNS_CUH

#include <math.h>
#include <string.h>

#include "lines.cuh"

namespace mrlang_lines MRLANG_LOCAL {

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

	void add(const double* row, double sign)
	{
		lo += sign * row[0];
		hi += sign * row[1];
		moved += sign * row[2];
	}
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

	/* Whether no line moves by more than rounding. */
	static bool still(const Leg& l, const size_t* n)
	{
		const double lo = (double)n[(2 == l.axis) ? 1 : 2], hi = (double)n[(0 == l.axis) ? 1 : 0];

		return fabs(l.lo) * lo + fabs(l.hi) * hi + fabs(l.moved) <= 1e-9;
	}
};

/* Frequencies between two phases that are worked out afresh. */
enum { TURNS_FRESH = 16 };

/* W lines side by side, `S` entries from one frequency to the next. */
template <unsigned W>
void ramped_columns(cplx* a, size_t P, size_t S, const double* step)
{
	alignas(64) double at_re[W], at_im[W], by_re[W], by_im[W];
	alignas(64) float s_re[W], s_im[W], p_re[W], p_im[W];

	for (unsigned w = 0; w < W; w++) {

		s_re[w] = (float)cos(step[w]);
		s_im[w] = (float)sin(step[w]);
		by_re[w] = cos(step[w] * TURNS_FRESH);
		by_im[w] = sin(step[w] * TURNS_FRESH);
		at_re[w] = 1.;
		at_im[w] = 0.;
	}

	const auto times = [&](size_t f, float sign) {

		float* __restrict v = (float*)(a + f * S);

		MRLANG_LANES
		for (unsigned w = 0; w < W; w++) {

			const float re = v[2 * w], im = v[2 * w + 1], pi = sign * p_im[w];

			v[2 * w] = re * p_re[w] - im * pi;
			v[2 * w + 1] = re * pi + im * p_re[w];
		}
	};

	for (size_t from = 0; from <= P / 2; from += TURNS_FRESH) {

		MRLANG_LANES
		for (unsigned w = 0; w < W; w++) {

			const double re = at_re[w] * by_re[w] - at_im[w] * by_im[w];

			p_re[w] = (float)at_re[w];
			p_im[w] = (float)at_im[w];
			at_im[w] = at_re[w] * by_im[w] + at_im[w] * by_re[w];
			at_re[w] = re;
		}

		for (size_t k = from; (k < from + TURNS_FRESH) && (k <= P / 2); k++) {

			if (k < (P + 1) / 2)
				times(k, 1.f);

			if (0 != k)
				times(P - k, -1.f);

			MRLANG_LANES
			for (unsigned w = 0; w < W; w++) {

				const float re = p_re[w] * s_re[w] - p_im[w] * s_im[w];

				p_im[w] = p_re[w] * s_im[w] + p_im[w] * s_re[w];
				p_re[w] = re;
			}
		}
	}
}

/* One line whose frequencies are neighbours. */
inline void ramped_row(cplx* a, size_t P, double step)
{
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
			float* __restrict v = (float*)(a + from);

			MRLANG_LANES
			for (unsigned i = 0; i < many; i++) {

				const float p = c * b_re[i] - s * b_im[i], q = c * b_im[i] + s * b_re[i];
				const float x = v[2 * i], y = v[2 * i + 1];

				v[2 * i] = x * p - y * q;
				v[2 * i + 1] = x * q + y * p;
			}

			on(re, im, far_re, far_im);
		}
	}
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
}

/* `v` may be the first coil's place in the output, which is written last. */
template <bool Coils, class Op>
void turns_out(const Op op, size_t g, size_t many, const cplx* v)
{
	for (size_t c = Coils ? op.coils : 1; 0 < c--;) {

		MRLANG_APART
		for (size_t i = 0; i < many; i++)
			op.store(c, g + i, v[i]);
	}
}

/* The legs over one volume.  Between trips it lies in the output (in the first
 * coil's, where there are several).  Where the answer is added to what the output
 * holds, in the input, if nobody needs that any more, or in a volume of its own. */
template <bool In, bool Out, class Op>
int turn_volume(const Op& op, const Leg* legs, unsigned count)
{
	std::vector<Ramp> kept;

	for (unsigned l = 0; l < count; l++)
		if (!Ramp::still(legs[l], op.n))
			kept.push_back(Ramp(legs[l], op.n));

	const size_t nz = op.n[0], ny = op.n[1], nx = op.n[2];
	std::vector<size_t> cuts(1, 0);

	for (size_t l = 1; l < kept.size(); l++)
		if ((2 == kept[l].leg.axis) || (2 == kept[l - 1].leg.axis))
			cuts.push_back(l);

	cuts.push_back(kept.size());

	const size_t trips = cuts.size() - 1;
	const bool stays = Op::Plain && !op.adds; /* what the last trip leaves is the answer */
	std::vector<cplx> own;
	cplx* work = op.dst;

	if (op.adds && (1 < trips)) {

		if (!In && op.spends) {

			work = const_cast<cplx*>(op.src);

		} else {

			own.resize(op.V);
			work = own.data();
		}
	}

	for (size_t t = 0; t < trips; t++) {

		const size_t from = cuts[t], to = cuts[t + 1];
		const bool first = (0 == t), last = (t + 1 == trips);

		const auto fetch = [&](size_t g, size_t many, cplx* v) {

			if (first)
				turns_in<In>(op, g, many, v);
			else
				memcpy((void*)v, work + g, sizeof(cplx) * many);
		};

		const auto put = [&](size_t g, size_t many, const cplx* v) {

			if (last)
				turns_out<Out>(op, g, many, v);
			else
				memcpy((void*)(work + g), v, sizeof(cplx) * many);
		};

		if ((from == to) || (2 == kept[from].leg.axis)) {

			/* Along the innermost axis a few rows at a time, where they lie
			 * if they have a place. */
			const size_t rows = nz * ny, T = 8;
			const bool here = !op.adds || !last;
			const int64_t strides[2] = { (int64_t)nx, 1 };

			over_threads((rows + T - 1) / T, [&](size_t begin, size_t end) {

				std::vector<cplx> room(here ? 0 : T * nx);

				for (size_t u = begin; u < end; u++) {

					const size_t r0 = u * T, high = (rows - r0 < T) ? (rows - r0) : T;
					const int64_t shape[2] = { (int64_t)high, (int64_t)nx };
					cplx* const v = here ? work + r0 * nx : room.data();

					if (first || !here)
						fetch(r0 * nx, high * nx, v);

					for (size_t l = from; l < to; l++) {

						mrlang_cpu_fft_strided_f32(v, 2, shape, strides, 2, 1, 1.0, 1);

						for (size_t r = 0; r < high; r++)
							ramped_row(v + r * nx, nx, kept[l].step((r0 + r) % ny, (r0 + r) / ny));

						mrlang_cpu_fft_strided_f32(v, 2, shape, strides, 2, 0, 1.0 / (double)nx, 1);
					}

					if (last && !stays)
						turns_out<Out>(op, r0 * nx, high * nx, v);
				}
			});

			continue;
		}

		/* The others on a few columns, all legs up to the next one along x. */
		const size_t T = MRLANG_TURNS_TILE;

		over_threads((nx + T - 1) / T, [&](size_t begin, size_t end) {

			std::vector<cplx> room(nz * ny * T);

			for (size_t u = begin; u < end; u++) {

				const size_t x0 = u * T, wide = (nx - x0 < T) ? (nx - x0) : T;

				for (size_t r = 0; r < nz * ny; r++) {

					fetch(r * nx + x0, wide, room.data() + r * T);

					for (size_t w = wide; w < T; w++)
						room[r * T + w] = czero();
				}

				for (size_t l = from; l < to; l++) {

					const Ramp& ramp = kept[l];
					const bool y = (1 == ramp.leg.axis);
					const int64_t along[2][3] = { { (int64_t)nz, (int64_t)(ny * T), 0 }, { (int64_t)nz, (int64_t)ny, (int64_t)T } };
					const int64_t apart[2][3] = { { (int64_t)(ny * T), 1, 0 }, { (int64_t)(ny * T), (int64_t)T, 1 } };
					const auto transform = [&](int64_t forward, double scale) {

						mrlang_cpu_fft_strided_f32(room.data(), y ? 3 : 2, along[y], apart[y], y ? 2 : 1, forward, scale, 1);
					};

					transform(1, 1.);

					for (size_t o = 0; o < (y ? nz : ny); o++) {

						double step[MRLANG_TURNS_TILE];

						for (size_t w = 0; w < T; w++)
							step[w] = ramp.step(x0 + w, o);

						ramped_columns<MRLANG_TURNS_TILE>(room.data() + o * (y ? ny * T : T), ramp.P, y ? T : ny * T, step);
					}

					transform(0, 1. / (double)ramp.P);
				}

				for (size_t r = 0; r < nz * ny; r++)
					put(r * nx + x0, wide, room.data() + r * T);
			}
		});
	}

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

	void add(const double* row, double sign)
	{
		if (many < MOST) {

			rows[many] = row;
			signs[many] = (float)sign;
		}

		many++;
	}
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

/* A pass of one leg: a block has T lines side by side, transforms them, turns
 * every frequency, transforms them back and puts them down (`k_shear` in
 * runtime/cuda/rigid.cu).  The first pass takes what the kernel loads, summed over
 * the coils, and the last gives what it stores. */
template <bool In, bool Out, class Op, class L>
MRLANG_DEVICE void turned_block(const Op& op, const Leg& leg, cplx* work, bool first, bool last, L l, const cplx* table,
		unsigned T, cplx* smem, size_t block, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const unsigned nx = (unsigned)op.n[2], ny = (unsigned)op.n[1], nz = (unsigned)op.n[0];
	const bool inner = (2 == leg.axis);

	float lo = 0.f, hi = 0.f, moved = 0.f;

	/* All of them named: an array indexed at run time is the card's memory. */
	MRLANG_UNROLL
	for (unsigned i = 0; i < Leg::MOST; i++) {

		if (i >= leg.many)
			continue;

		lo += leg.signs[i] * (float)leg.rows[i][0];
		hi += leg.signs[i] * (float)leg.rows[i][1];
		moved += leg.signs[i] * (float)leg.rows[i][2];
	}

	/* Line c starts at `start` + c `next` and goes on by `step`. */
	const unsigned tiles = (nx + T - 1) / T, b = (unsigned)block;
	const unsigned across = inner ? 0 : b % tiles * T, other = inner ? 0 : b / tiles;
	const size_t step = inner ? 1 : ((1 == leg.axis) ? nx : (size_t)ny * nx), next = inner ? nx : 1;
	const size_t start = inner ? block * T * nx : ((1 == leg.axis) ? (size_t)other * ny * nx : (size_t)other * nx) + across;
	const size_t lines = inner ? (size_t)ny * nz : nx, from = inner ? block * T : across;

	/* Neighbouring threads have neighbours in memory. */
	const auto place = [&](unsigned k, unsigned& j, unsigned& c) {

		if (inner) {

			c = k / P;
			j = k - c * P;

		} else {

			j = k / T;
			c = k - j * T;
		}
	};

	const auto fetched = [&](size_t g) {

		cplx v = first ? op.load(0, g) : work[g];

		for (size_t i = 1; In && first && (i < op.coils); i++)
			v = cadd(v, op.load(i, g));

		return v;
	};

	const auto given = [&](size_t g, cplx v) {

		if (!last)
			work[g] = v;
		else
			for (size_t i = Out ? op.coils : 1; 0 < i--;)
				op.store(i, g, v);
	};

	/* A leg that moves nothing, as two of a rotation's five about one axis: only
	 * what comes from elsewhere or goes there has to be touched. */
	if (fabsf(lo) * (float)(inner ? ny : nx) + fabsf(hi) * (float)((0 == leg.axis) ? ny : nz) + fabsf(moved) <= 1.e-9f) {

		if (!first && (!last || (!Out && Op::Plain && !op.adds)))
			return;

		for (unsigned k = tid; k < P * T; k += nthreads) {

			unsigned j, c;

			place(k, j, c);

			if (from + c < lines) {

				const size_t g = start + c * next + j * step;

				given(g, fetched(g));
			}
		}

		return;
	}

	cplx* tile = staged(smem, table, l, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned j, c;

		place(k, j, c);

		cplx v = czero();

		if (from + c < lines)
			v = fetched(start + c * next + j * step);

		tile[(size_t)j * Q + c] = v;
	}

	MRLANG_SYNC();

	const int mid_lo = (int)((inner ? ny : nx) / 2), mid_hi = (int)(((0 == leg.axis) ? ny : nz) / 2);
	const unsigned live = (from >= lines) ? 0 : ((lines - from < T) ? (unsigned)(lines - from) : T);

	there_and_back(tile, Q, T, l, turns, P, 0, live, tid, nthreads, [&](unsigned c) {

		const unsigned row = inner ? b * T + c : 0;
		const int at_lo = inner ? (int)(row % ny) : (int)(across + c), at_hi = inner ? (int)(row / ny) : (int)other;

		return MovedLine::At{ moved + lo * (float)(at_lo - mid_lo) + hi * (float)(at_hi - mid_hi), 0 };

	}, MovedLine{ P });

	const float scale = 1.f / (float)P;

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned j, c;

		place(k, j, c);

		if (from + c >= lines)
			continue;

		given(start + c * next + j * step, cscale(tile[(size_t)j * Q + c], scale));
	}
}

#ifdef __CUDACC__

template <bool In, bool Out, class Op, class L>
__global__ MRLANG_REGISTERS(L) void turned_kernel(Op op, Leg leg, cplx* work, bool first, bool last, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	turned_block<In, Out>(op, leg, work, first, last, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <bool In, bool Out, class Op>
bool turned_pass(const Op& op, const Leg& leg, cplx* work, bool first, bool last, Length l, const cplx* table, unsigned T, size_t blocks)
{
	return by_length(l, [&] (auto l) {

		using L = decltype(l);
		static const Room room = room_of(turned_kernel<In, Out, Op, L>);
		const size_t shared = shared_of(l.P, T);
		unsigned threads = ((0 != tune().threads) || (0 == room.registers)) ? threads_for(l.P) : filling(room.registers, shared);

		threads = (threads > room.most) ? room.most / 32 * 32 : threads;
		turned_kernel<In, Out, Op, L><<<(unsigned)blocks, threads, shared, stream()>>>(op, leg, work, first, last, l, table, T);
		return cudaSuccess == cudaGetLastError();
	});
}

#else

/* A block as one thread that has every place, or as many as a card has
 * (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <bool In, bool Out, class Op>
bool turned_pass(const Op& op, const Leg& leg, cplx* work, bool first, bool last, Length l, const cplx* table, unsigned T, size_t blocks)
{
	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t b = 0; b < blocks; b++) {

		const auto run = [&](unsigned tid, unsigned nthreads) {

			turned_block<In, Out>(op, leg, work, first, last, l, table, T, smem.data(), b, tid, nthreads);
		};

		MRLANG_FOLD_BLOCK(l.P * T, run);
	}

	return true;
}

#endif

/* The legs over one volume, which lies between them where it does on a
 * processor.  1: a length whose transform is not one of these, or more ramps to a
 * leg than one can have; nothing is written then. */
template <bool In, bool Out, class Op>
int turn_volume(const Op& op, const Leg* legs, unsigned count)
{
	unsigned kept[8], many = 0;

	for (unsigned i = 0; i < count; i++) {

		const unsigned P = (unsigned)op.n[legs[i].axis];
		Length l;

		if (1 == P)	/* nothing moves along an axis of one place */
			continue;

		if ((8 == many) || (legs[i].many > Leg::MOST) || !length_of(P, &l) || (nullptr == twiddles(P))
				|| (0 == ((2 == legs[i].axis) ? row_tile_of(P) : tile_of(P))))
			return 1;

		kept[many++] = i;
	}

	if (0 == many)
		return 1;

	if (queried())	/* every pass reads its lines before it writes them */
		return ABLE | IN_PLACE | ADDS;

	cplx* work = op.dst;

	if (op.adds && (1 < many)) {

		work = (!In && op.spends) ? const_cast<cplx*>(op.src) : (cplx*)scratch(0, op.V * sizeof(cplx));

		if (nullptr == work)
			return 1;
	}

	for (unsigned i = 0; i < many; i++) {

		const Leg& leg = legs[kept[i]];
		const unsigned P = (unsigned)op.n[leg.axis];
		const bool inner = (2 == leg.axis);
		const unsigned T = inner ? row_tile_for(P, tune().inner) : tile_for(P, tune().strided);
		const size_t nx = op.n[2], lines = op.V / P;
		const size_t blocks = inner ? (lines + T - 1) / T : (nx + T - 1) / T * (lines / nx);
		Length l;

		length_of(P, &l);

		if (!turned_pass<In, Out>(op, leg, work, 0 == i, i + 1 == many, l, twiddles(P), T, blocks))
			return 4;
	}

	return 0;
}

#endif

} // namespace mrlang_lines

#endif
