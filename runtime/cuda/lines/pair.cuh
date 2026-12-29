/* A pair of images through a transform, a matrix of the two that follows from the place, and the
 * transform back (compose::Pass::ROUND with a matrix of PHASES), along any axis:
 *
 *	an image and how it changes with the numbers that move it: both are moved, and what the
 *	change of the numbers makes of the first is added to the second;
 *	two images whose real inner product is differentiated by the numbers: both are moved, and
 *	the sums over all frequencies are added up on the way.
 *
 * After the pair of turns.cuh. */
#ifndef MRLANG_LINES_PAIR_CUH
#define MRLANG_LINES_PAIR_CUH

#include "any.cuh"

#ifndef __CUDA_ARCH__
#include <mutex>
#endif

namespace mrlang_lines MRLANG_LOCAL {

struct Pairing {

	Moving moves, rate;	/* the second without GATHERS */
	double* found;		/* with them */
	int lo, hi;		/* places from the centre to the first one, along the two other axes */
	unsigned zero, alone;	/* the second image is not there, nobody asked for the first */
};

/* The sums over the lines of the part of a thread, without their scale. */
struct Sums {

	double lo, hi, all;

	MRLANG_BOTH_MEMBER void add(double part, double at_lo, double at_hi)
	{
		lo += part * at_lo;
		hi += part * at_hi;
		all += part;
	}
};

#ifdef MRLANG_LINES_LIBRARY

/* What the two have to do with each other at n neighbours from a place on, before they move. */
template <bool GATHERS>
void paired(const Pairing& op, unsigned a, unsigned b, unsigned c, const cplx* x, cplx* y, size_t n, Sums* sums)
{
	enum { RUN = 64 };

	const Moving& m = op.moves;
	const bool along = 2 == m.axis;	/* the frequency goes on along the run, else the line */
	const float* __restrict u = (const float*)x;
	float* __restrict v = (float*)y;

	for (size_t begin = 0, end; begin < n; begin = end) {

		const unsigned at = c + (unsigned)begin, half = (m.P + 1) / 2;

		end = std::min(n, begin + RUN);

		if (along && (at < half))
			end = std::min(end, (size_t)(half - c));

		const float f = (float)m.frequency(along ? at : (0 == m.axis) ? a : b), one = along ? 1.f : 0.f;

		if constexpr (GATHERS) {

			float part = 0.f, by = 0.f;

			_Pragma("omp simd reduction(+ : part, by)")
			for (size_t i = begin; i < end; i++) {

				const float w = (float)(int)(i - begin);
				const float q = (v[2 * i] * u[2 * i + 1] - v[2 * i + 1] * u[2 * i]) * (f + one * w);

				part += q;
				by += q * w;
			}

			sums->add((double)part, (double)(op.lo + (int)(along ? b : at)), (double)(op.hi + (int)((0 == m.axis) ? b : a)));

			if (!along)
				sums->lo += (double)by;

		} else {

			const float turns = -2.f * (float)M_PI, r = turns * op.rate.line(a, b, along ? 0 : at), k = along ? 0.f : turns * op.rate.k2;

			MRLANG_LANES
			for (size_t i = begin; i < end; i++) {

				const float w = (float)(int)(i - begin), h = (f + one * w) * (r + k * w);
				const float re = u[2 * i], im = u[2 * i + 1];

				v[2 * i] -= h * im;
				v[2 * i + 1] += h * re;
			}
		}
	}
}

#else

/* A line as the middle asks for it: how far it moves and by how much more, and where it is. */
struct PairLine { float moves, changes, lo, hi; };

/* Frequency f of a line of both, whose sum is `part`. */
template <bool GATHERS>
MRLANG_DEVICE void pair_mid(const Moving& m, const PairLine& line, unsigned f, cplx& a, cplx& b, float& part)
{
	const float k = (float)m.frequency(f);
	const cplx turn = Moving::turn(k * line.moves);

	if (GATHERS) {

		part += k * (b.x * a.y - b.y * a.x);

	} else {

		const float c = -2.f * (float)M_PI * k * line.changes;

		b = cplx{ b.x - c * a.y, b.y + c * a.x };
	}

	a = cmul(a, turn);
	b = cmul(b, turn);
}

/* The last butterflies there, the middle and the first ones back: line c of the first image and
 * line c + W of the second, since what is added to the second, or summed, needs the first. */
template <unsigned S, bool GATHERS, class L, class Where>
MRLANG_DEVICE void pair_middle(cplx* tile, Row Q, unsigned W, L l, unsigned live, unsigned tid, unsigned nthreads, const Moving& m, const Where& where, Sums& sums)
{
	constexpr unsigned run = 1u << S;
	const unsigned items = (l.P >> S) * W, apart = l.P >> S;

	for (unsigned k = tid; k < items; k += nthreads) {

		unsigned c, n;
		split(k, W, &c, &n);

		if (c >= live)
			continue;

		const unsigned base = n << S;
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

		const PairLine line = where(c);
		const unsigned low = order(l, base);
		float part = 0.f;

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++)
			pair_mid<GATHERS>(m, line, low + reversed(i, S) * apart, a[i], b[i], part);

		if (GATHERS)
			sums.add((double)part, (double)line.lo, (double)line.hi);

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

template <bool GATHERS, class L, class W2, class Where>
MRLANG_DEVICE void pair_there_and_back(cplx* tile, Row Q, unsigned W, L l, W2 tw, unsigned live, const Pairing& op, unsigned tid, unsigned nthreads, const Where& where, Sums& sums)
{
	const Passes passes = passes_of(l.log2 - before(l, l.P));
	const unsigned last = passes.steps(passes.count - 1);
	const bool round = !l.bare && (last >= 3) && (l.P > (1u << last));

	forward(tile, Q, op.zero ? W : 2 * W, l, tw, l.P, tid, nthreads, round ? 1 : 0);

	if (!round) {

		for (unsigned k = tid; k < l.P * W; k += nthreads) {

			unsigned c, e;
			split(k, W, &c, &e);

			if (c >= live)
				continue;

			cplx* const at = tile + (size_t)e * Q + c;
			const PairLine line = where(c);
			float part = 0.f;

			pair_mid<GATHERS>(op.moves, line, order(l, e), at[0], at[W], part);

			if (GATHERS)
				sums.add((double)part, (double)line.lo, (double)line.hi);
		}

	} else if (3 == last) {

		pair_middle<3, GATHERS>(tile, Q, W, l, live, tid, nthreads, op.moves, where, sums);

	} else {

		pair_middle<4, GATHERS>(tile, Q, W, l, live, tid, nthreads, op.moves, where, sums);
	}

	MRLANG_SYNC();
	inverse(op.alone ? tile + W : tile, Q, op.alone ? W : 2 * W, l, tw, l.P, tid, nthreads, round ? 1 : 0);
}

/* A block's sums to those of all, over shared memory that is free by then. */
MRLANG_DEVICE void pair_total(double* found, const Sums& sums, unsigned P, double* room, unsigned tid, unsigned nthreads)
{
	const double scale = 2. * M_PI / ((double)P * (double)P);

	MRLANG_SYNC();
	room[3 * tid] = sums.lo * scale;
	room[3 * tid + 1] = sums.hi * scale;
	room[3 * tid + 2] = sums.all * scale;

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
		static std::mutex adding;
		const std::lock_guard<std::mutex> lock(adding);

		found[i] += room[i];
#endif
	}
}

/* `line` loads and stores the first image, or the second as its item 1. */
template <int AX, bool GATHERS>
struct AnyPair {

	AnyLine<AX> line;
	Pairing mid;

	void beside(const AnyPair&) {}	/* the steps are those from one of the two to the other */
	MRLANG_DEVICE void go(const AnyPair& b, size_t i) { line.go(b.line, i); }
};

template <int AX> using AnyChanged = AnyPair<AX, false>;	/* without a comma, for MRLANG_KINDS */
template <int AX> using AnyGathered = AnyPair<AX, true>;

/* A block has W lines of either image side by side: columns x0 + c of `row`, or rows of a plane. */
template <int AX, bool GATHERS, class L>
MRLANG_WITHIN void any_pair_block(size_t across, size_t plane, L l, const cplx* table, const AnyPair<AX, GATHERS>& op, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P, W = T / 2;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const size_t first = bx * W;
	const unsigned live = (across - first < W) ? (unsigned)(across - first) : W, row = (unsigned)by;
	const Pairing& mid = op.mid;
	cplx* const tile = staged(smem, table, l, tid, nthreads);

	/* Neighbouring threads have neighbours in memory: the rows of a tile are its lines along the
	 * last axis, else the places of all its lines. */
	const unsigned many = (2 == AX) ? W : P, width = (2 == AX) ? P : W;
	const auto spot = [&](unsigned v, unsigned a, unsigned b) { return (2 == AX) ? (size_t)b * Q + v * W + a : (size_t)a * Q + v * W + b; };
	const RowsAt rows(first, (2 == AX) ? plane : 1);

	AnyRows<AX> one{ op.line };

	for (unsigned v = 0; v < 2; v++) {

		const bool none = (1 == v) && (0 != mid.zero);

		one.item = v;

		const auto filled = [&](const auto& line, const auto& get) {

			ahead<ahead_of<decltype(line)>>(many, width, tid, nthreads,
				[&](unsigned r, unsigned k) { return (none || (((2 == AX) ? r : k) >= live)) ? czero() : get(r, k); },
				[&](unsigned r, unsigned k, cplx x) { tile[spot(v, r, k)] = x; });
		};

		if constexpr (2 == AX)
			settled_rows<true>(one, rows, live, [&](const auto& line) { filled(line, [&](unsigned c, unsigned j) { return line.load(c, j); }); });
		else
			settled<true>(one, [&](const auto& line) { filled(line, [&](unsigned j, unsigned c) { return line.load(0, j, row, (unsigned)first + c); }); });
	}

	MRLANG_SYNC();

	Sums sums = { 0., 0., 0. };

	pair_there_and_back<GATHERS>(tile, Q, W, l, turns, live, mid, tid, nthreads, [&](unsigned c) {

		unsigned a = row, b = row, d = 0;

		if constexpr (2 == AX) {

			const RowAt at = rows(c);

			a = at.z;
			b = at.y;

		} else {

			d = (unsigned)first + c;
		}

		return PairLine{ mid.moves.line(a, b, d), GATHERS ? 0.f : mid.rate.line(a, b, d),
				(float)(mid.lo + (int)((2 == AX) ? b : d)), (float)(mid.hi + (int)((0 == AX) ? b : a)) };

	}, sums);

	for (unsigned v = (0 != mid.alone) ? 1 : 0; v < 2; v++) {

		one.item = v;

		const auto emptied = [&](const auto& put) {

			for (Walk w(width, tid, nthreads); w.row < many; w.next())
				if (((2 == AX) ? w.row : w.col) < live)
					put(w.row, w.col, tile[spot(v, w.row, w.col)]);
		};

		if constexpr (2 == AX)
			settled_rows<false>(one, rows, live, [&](const auto& line) { emptied([&](unsigned c, unsigned j, cplx x) { line.store(x, c, j); }); });
		else
			settled<false>(one, [&](const auto& line) { emptied([&](unsigned j, unsigned c, cplx x) { line.store(0, x, j, row, (unsigned)first + c); }); });
	}

	if (GATHERS)
		pair_total(mid.found, sums, P, reinterpret_cast<double*>(smem), tid, nthreads);
}

/* Two runs of sixteen values at once are 64 registers themselves: with 64 in all some of them
 * were on the stack. */
template <class Op, class L>
__global__ MRLANG_REGISTERS(Heavy) void any_pair_kernel(size_t across, size_t plane, L l, const cplx* table, Many<Op> ops, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	any_pair_block(across, plane, l, table, ops.item(mine.item), T, reinterpret_cast<cplx*>(smem), mine.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* `rows` times `across` lines. */
template <class Op, class L>
bool launch_any_pair(size_t across, size_t rows, size_t plane, L l, const Many<Op>& ops, cudaStream_t stream, bool strided)
{
	static const Room room = room_of(any_pair_kernel<Op, L>);
	const size_t many = rows * ops.items;
	const Launch b(MRLANG_WHO, { l.P, across, many }, strided ? PASS_STRIDED : PASS_INNER, l.P, 1, across * many, room, stream);
	const cplx* table = twiddles(l.P);
	const unsigned T = std::max(b.lines, 2u) / 2 * 2;

	if ((0 == b.lines) || (nullptr == table) || (shared_of(l.P, T) > MRLANG_LINES_SHARED))
		return false;

	l.bare = tune().bare;

	const dim3 grid((unsigned)((across + T / 2 - 1) / (T / 2)) * ops.items, (unsigned)rows);
	any_pair_kernel<Op, L><<<grid, b.threads, std::max((size_t)shared_of(l.P, T, b.threads), 3 * sizeof(double) * b.threads), stream>>>(across, plane, l, table, ops, T);
	return true;
}

#define MRLANG_KIND_any_pair(OP, L) template bool mrlang_lines::launch_any_pair<OP, mrlang_lines::L>(size_t, size_t, size_t, mrlang_lines::L, const mrlang_lines::Many<OP>&, cudaStream_t, bool);

#endif

} // namespace mrlang_lines

#endif
