/* A pass along an outer axis whose images meet weights that are made where they are used
 * (`compose::Kernel`), such as a coil's map from the centre of its spectrum: a card's way, expand.cuh
 * is a processor's.
 *
 *	w(z, y, x) = sum_k by_z(z, k) half(k, y, x),	half = by_y by_x kernel
 *
 * `half` is the kernel taken along the two other axes and still in k-space along the pass' own:
 * 24 samples in place of 256.  It lies in an array of the part (`compose::Weight::half`), made
 * before the first pass that needs it.  The sum is taken in the block that loads or stores the image,
 * for eight places n / 8 apart at once (`eighths`, half_made.cuh).
 *
 * These are kernels of their own: a weight more in `List` would take registers and a choice from
 * every other pass (see pair.cuh). */
#ifndef MRLANG_LINES_FINISHED_CUH
#define MRLANG_LINES_FINISHED_CUH

#include "any.cuh"
#include "half_made.cuh"

#ifndef MRLANG_LINES_LIBRARY

namespace mrlang_lines MRLANG_LOCAL {

/* A kernel, (m[0], m[1], m[2]), and the rows of its matrices for the places wanted, (n[d], m[d]);
 * no matrix: one sample, the same at all places. */
struct Expansion {

	const cplx* core;
	const cplx* by[3];
	unsigned m[3], n[3];

	MRLANG_DEVICE cplx entry(int d, size_t row, unsigned k) const
	{
		return (nullptr == by[d]) ? cplx{ 1.f, 0.f } : by[d][row * m[d] + k];
	}
	MRLANG_DEVICE bool shared(int d) const { return (nullptr != by[d]) && (m[d] > 1) && in_eighths(by[d], n[d], m[d]); }
};

/* A block has a row along x of `half`: sample or place `a` of the first axis, `b` of the second,
 * whichever is still in k-space.  The sum along the other comes first, it leaves m[2] numbers. */
template <int AX>
MRLANG_DEVICE void half_row(const Expansion& e, cplx* row, cplx* t, unsigned a, unsigned b, unsigned tid, unsigned nthreads)
{
	constexpr int D = (0 == AX) ? 1 : 0;	/* the axis that is summed over here */
	const unsigned place = (0 == AX) ? b : a, still = (0 == AX) ? a : b;

	for (unsigned l = tid; l < e.m[2]; l += nthreads) {

		cplx v = czero();

		for (unsigned k = 0; k < e.m[D]; k++) {

			const size_t at = (0 == AX) ? (size_t)still * e.m[1] + k : (size_t)k * e.m[1] + still;

			v = cadd(v, cmul(e.entry(D, place, k), e.core[at * e.m[2] + l]));
		}

		t[l] = v;
	}

	MRLANG_SYNC();

	const bool eight = e.shared(2);
	const unsigned s = eight ? e.n[2] / 8 : e.n[2];

	for (unsigned x = tid; x < s; x += nthreads) {

		if (eight) {

			cplx v[8];

			eighths(e.by[2] + (size_t)x * e.m[2], e.m[2], [&](unsigned l) { return t[l]; }, v);

			MRLANG_UNROLL
			for (unsigned j = 0; j < 8; j++)
				row[x + j * s] = v[j];

			continue;
		}

		cplx v = czero();

		for (unsigned l = 0; l < e.m[2]; l++)
			v = cadd(v, cmul(e.entry(2, x, l), t[l]));

		row[x] = v;
	}
}

template <int AX>
__global__ void half_row_kernel(Expansion e, cplx* half)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const unsigned rows = (0 == AX) ? e.n[1] : e.m[1];

	half_row<AX>(e, half + ((size_t)blockIdx.y * rows + blockIdx.x) * e.n[2], reinterpret_cast<cplx*>(smem), blockIdx.y, blockIdx.x, threadIdx.x, blockDim.x);
}

/* `half` for passes along AX, on its way. */
template <int AX>
bool lay_half(const Expansion& e, cplx* half, cudaStream_t stream)
{
	const size_t shared = sizeof(cplx) * e.m[2];

	if (shared > MRLANG_LINES_SHARED)
		return false;

	const dim3 grid((0 == AX) ? e.n[1] : e.m[1], (0 == AX) ? e.m[0] : e.n[0]);

	half_row_kernel<AX><<<grid, (0 != tune().threads) ? tune().threads : 256, shared, stream>>>(e, half);
	return true;
}

/* `half` as a pass along AX meets it. */
template <int AX>
struct Halved {

	const cplx* half;
	const cplx* by;		/* the matrix of the pass' axis: rows for the places of the image that it has */
	unsigned m, n;		/* samples and places along it */
	unsigned rows, columns;	/* places along the other outer axis, one if all are the same, and along x */
	unsigned conj;

	/* Row b of the other axis, column c, sample k. */
	MRLANG_DEVICE cplx operator()(unsigned b, unsigned c, unsigned k) const
	{
		const size_t row = (rows > 1) ? b : 0;

		return half[((0 == AX) ? k * rows + row : row * m + k) * columns + c];
	}
	MRLANG_DEVICE cplx way(cplx w) const { return { w.x, (0 != conj) ? -w.y : w.y }; }

	MRLANG_DEVICE bool shared(void) const { return (nullptr != by) && (m > 1) && in_eighths(by, n, m); }
	MRLANG_DEVICE void eight(unsigned z, unsigned b, unsigned c, cplx (&v)[8]) const
	{
		eighths(by + (size_t)z * m, m, [&](unsigned k) { return (*this)(b, c, k); }, v);
	}
	/* One place: a row of the matrix is a geometric series. */
	MRLANG_DEVICE cplx at(unsigned z, unsigned b, unsigned c) const
	{
		if (nullptr == by)
			return (*this)(b, c, 0);

		const cplx* const row = by + (size_t)z * m;

		if (m < 2)
			return cmul(row[0], (*this)(b, c, 0));

		const cplx back = row[m / 2 - 1];
		const float size = 1.f / row[m / 2].x;
		const cplx root = { back.x * size, -back.y * size };
		cplx v = (*this)(b, c, m - 1);

		for (unsigned k = m - 1; k-- > 0;)
			v = cadd(cmul(v, root), (*this)(b, c, k));

		return cmul(v, row[0]);
	}
};

/* `AnyLine` with such weights where it loads (LOADS) or stores the image. */
template <int AX, bool LOADS>
struct Finished {

	static constexpr bool loads = LOADS;

	AnyLine<AX> f;
	Halved<AX> w;
	ptrdiff_t next;	/* entries from the half of an item to that of the next */

	void beside(const Finished& b)
	{
		f.beside(b.f);
		next = b.w.half - w.half;
	}
	MRLANG_DEVICE void go(const Finished& b, size_t i)
	{
		f.go(b.f, i);
		w.half += (ptrdiff_t)i * next;
	}
	MRLANG_DEVICE void move(const Finished& b, size_t i)
	{
		f.move(b.f, i);
		w.half += (ptrdiff_t)i * (b.w.half - w.half);
	}
};

template <int AX> using AnyFinishing = Finished<AX, true>;
template <int AX> using AnyFinished = Finished<AX, false>;

/* Every place of the image in a tile of T lines, times its weight: `each(place, column, weight)`,
 * places counted from the first one of the image. */
template <int AX, class Each>
MRLANG_WITHIN void by_halves(const Halved<AX>& w, unsigned T, unsigned live, unsigned b, unsigned x0, unsigned tid, unsigned nthreads, const Each& each)
{
	if (w.shared()) {

		const unsigned s = w.n / 8;

		for (Walk k(T, tid, nthreads); k.row < s; k.next()) {

			if (k.col >= live)
				continue;

			cplx v[8];

			w.eight(k.row, b, x0 + k.col, v);

			MRLANG_UNROLL
			for (unsigned j = 0; j < 8; j++)
				each(k.row + j * s, k.col, w.way(v[j]));
		}

		return;
	}

	for (Walk k(T, tid, nthreads); k.row < w.n; k.next())
		if (k.col < live)
			each(k.row, k.col, w.way(w.at(k.row, b, x0 + k.col)));
}

/* `strided_block` (lines.cuh) of such a pass; `end`: whose stores end like that.  The image has its
 * places in their natural order, the frequencies are on the other side.
 *
 * The weights go to the tile, for the image to meet there: the eight places that share a sum would
 * each need a load or a store of their own, nine copies of what may be long. */
template <bool LOADS, int AX, class Op, class L>
MRLANG_WITHIN void finished_block(const Geom& m, L l, const cplx* table, const Op& op, const Side& image, const Halved<AX>& w, bool fwd, unsigned T, cplx* smem,
		unsigned bx, unsigned by, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const unsigned P = l.P, x0 = bx * T, live = (m.nx - x0 < T) ? (unsigned)(m.nx - x0) : T;
	const unsigned filled = (m.n_in < P) ? m.n_in : P;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	double sum = 0.;

	const auto there = [&](unsigned j, unsigned c) { return (j - image.from < image.n) && (c < live); };

	if constexpr (LOADS) {

		by_halves(w, T, live, by, x0, tid, nthreads, [&](unsigned z, unsigned c, cplx v) { tile[(size_t)(image.from + z) * Q + c] = v; });

		MRLANG_SYNC();

		settled<true>(op, [&](const auto& op) {

			ahead<ahead_of<decltype(op)>>(filled, T, tid, nthreads, [&](unsigned j, unsigned c) {

				return there(j, c) ? signed_at(op.load(0, j, by, x0 + c), j, m.centred) : czero();

			}, [&](unsigned j, unsigned c, cplx v) {

				cplx& at = tile[(size_t)j * Q + c];

				at = there(j, c) ? cmul(v, at) : czero();
			});
		});

		sum = strided_filled(m, l, op, fwd, T, tile, turns, bx, by, tid, nthreads);

	} else {

		settled<true>(op, [&](const auto& op) {

			ahead<ahead_of<decltype(op)>>(filled, T, tid, nthreads, [&](unsigned j, unsigned c) {

				const unsigned from = m.gather ? order(l, j) : j;

				return (c < live) ? signed_at(op.load(0, from, by, x0 + c), from, m.centred) : czero();

			}, [&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q + c] = v; });
		});

		MRLANG_SYNC();

		if (fwd) {

			forward(tile, Q, T, l, turns, filled, tid, nthreads);

		} else {

			for (Walk k(T, tid, nthreads); k.row < P - filled; k.next())
				tile[(size_t)(filled + k.row) * Q + k.col] = czero();

			MRLANG_SYNC();
			inverse(tile, Q, T, l, turns, m.n_out, tid, nthreads);
		}

		by_halves(w, T, live, by, x0, tid, nthreads, [&](unsigned z, unsigned c, cplx v) {

			cplx& at = tile[(size_t)(image.from + z) * Q + c];

			at = cmul(at, v);
		});

		MRLANG_SYNC();

		settled<false>(op, [&](const auto& op) {

			for (Walk k(T, tid, nthreads); k.row < m.n_out; k.next())
				if (there(k.row, k.col))
					sum += store_at(op, 0, signed_at(tile[(size_t)k.row * Q + k.col], k.row, m.centred), k.row, by, x0 + k.col, 0);
		});
	}

	total_at(op, sum, smem, bx + (size_t)by * ((m.nx + T - 1) / T), tid, nthreads, 0);
}

#ifdef __maxnreg__
#define MRLANG_FINISHED_REGISTERS(L) __maxnreg__((std::is_same<L, Heavy>::value ? 128 : 80))
#else
#define MRLANG_FINISHED_REGISTERS(L)
#endif

template <class Op, class L, class End>
__global__ MRLANG_FINISHED_REGISTERS(L) void finished_kernel(Geom m, L l, const cplx* table, Twice<Op> ops, int fwd, unsigned T, End end)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const Together mine(blockIdx.x, gridDim.x, ops);

	for (unsigned c = 0; c < ops.coils; c++) {

		if (c > 0)
			__syncthreads();

		const Op op = ops.item(mine.item, blockIdx.z + c);

		finished_block<Op::loads>(m, l, table, end.in(op.f, c, ops.coils), Op::loads ? op.f.in : op.f.out, op.w, 0 != fwd, T, reinterpret_cast<cplx*>(smem),
				mine.x, blockIdx.y, threadIdx.x, blockDim.x);
	}
}

template <class Op, class L>
bool launch_finished(const Geom& m, L l, const Twice<Op>& ops, cudaStream_t stream, size_t rows, bool fwd, const Answer& answer)
{
	static_assert(sizeof(Geom) + sizeof(L) + sizeof(ops) + sizeof(answer) + 32 <= 4096, "more than the arguments of a launch may be");

	return by_answer<decltype(ops.a.f)>(answer, [&](auto end) {

		using End = decltype(end);
		static const Room room = room_of(finished_kernel<Op, L, End>);
		const size_t many = rows * ops.items * ops.sets;
		const Launch b(MRLANG_WHO, { l.P, m.nx, many, m.S_in, m.n_in, m.n_out, fwd, ops.coils, std::is_same<End, Answer>::value }, PASS_STRIDED, l.P, 1, m.nx * many, room, stream);
		const unsigned T = b.lines;
		const cplx* table = twiddles(l.P);

		if ((0 == T) || (nullptr == table))
			return false;

		l.bare = tune().bare;

		const dim3 grid((unsigned)((m.nx + T - 1) / T) * ops.items, (unsigned)rows, ops.sets);
		finished_kernel<Op, L, End><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(m, l, table, ops, fwd ? 1 : 0, T, end);
		return true;
	});
}

} // namespace mrlang_lines

#define MRLANG_KIND_finished(OP, L) template bool mrlang_lines::launch_finished<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, const mrlang_lines::Twice<OP>&, cudaStream_t, size_t, bool, const mrlang_lines::Answer&);

#endif /* MRLANG_LINES_LIBRARY */

#endif /* MRLANG_LINES_FINISHED_CUH */
