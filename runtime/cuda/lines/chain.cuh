/* A chain of transforms that turns back in the middle, with weights between the last axis
 * and the two others, in three trips through the card's memory for five: wave encoding's
 * normal product, whose phase lies between the readout and the phase encodes.
 *
 * As in cube.cuh one axis has no trip of its own: W values of it go with whole rows, once
 * these have their transform and their weights, S values beside lines of the third axis.
 * There that is the last thing a block does before it stores, one thread a column and all W
 * of it in registers, and on the way back the first.  Which of the two axes is cut follows
 * from the lengths (`mrlang::planes::chain_cut_of`).
 *
 * `Sides`: load(g, z, y, x) and store(g, v, z, y, x) at places of the block, there(g, v, z, y, x)
 * and back(...), the weights at a frequency x of the row (z, y).  `Middle`: mid(g, v, z, y, x),
 * what lies between the transforms there and back.  Centred transforms there and back are
 * plain ones with the weights read half a period on (`period`, lines.cuh).
 *
 * A40, 8 coils, a readout of three times the image's, by five passes and by three, ms:
 * 64 x 256^2 15.7, 13.1; 128 x 192^2 18.2, 14.7; 192^3 28.6, 24.8; the memory is the same. */
#ifndef MRLANG_CHAIN_CUH
#define MRLANG_CHAIN_CUH

#include "cube.cuh"

#ifdef MRLANG_LINES_CUBE

namespace mrlang_lines MRLANG_LOCAL {

/* The block of values, and the axis that is cut in W and S; the other one is `P[1 - axis]`. */
struct Chain {

	unsigned P[3];
	unsigned W, S, axis;
	unsigned centred, along;	/* the two outer axes, and the rows */
	Light rows, other;

	/* The row at `o` of the axis that is whole and `q` of the one that is cut. */
	MRLANG_DEVICE size_t row(unsigned o, unsigned q) const { return axis ? (size_t)o * P[1] + q : (size_t)q * P[1] + o; }
	MRLANG_DEVICE unsigned z(unsigned o, unsigned q) const { return axis ? o : q; }
	MRLANG_DEVICE unsigned y(unsigned o, unsigned q) const { return axis ? q : o; }
};

template <unsigned W, bool FORWARD, class Op>
MRLANG_DEVICE void chain_side(const Chain& m, const cplx* table, const cplx* along, const Op& op, cplx* grid, cplx* smem,
		unsigned o, unsigned part, unsigned tid, unsigned nthreads)
{
	const Light l = m.rows;
	const unsigned P = l.P;
	const Row Q = row_along(P, W);
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	if constexpr (FORWARD) {

		ahead(W, P, tid, nthreads,
			[&](unsigned row, unsigned x) {

				const unsigned q = part + m.S * row;

				return op.load(m.row(o, q) * P + x, m.z(o, q), m.y(o, q), x);
			},
			[&](unsigned row, unsigned x, cplx v) { tile[(size_t)x * Q + row] = v; });

		MRLANG_SYNC();
		forward(tile, Q, W, l, turns, P, tid, nthreads);
	}

	for (unsigned e = tid; e < P; e += nthreads) {

		cplx* const at = tile + (size_t)spot(l, e) * Q;
		const unsigned x = period(P, e, m.along);
		cplx v[W];

		MRLANG_UNROLL
		for (unsigned j = 0; j < W; j++) {

			const unsigned q = part + m.S * j;

			v[j] = FORWARD ? op.there(m.row(o, q) * P + x, at[j], m.z(o, q), m.y(o, q), x)
				: cmulc(grid[m.row(o, j + W * part) * P + e], along[part * j]);
		}

		brief<(int)W, FORWARD ? -1 : 1>::run(v);

		MRLANG_UNROLL
		for (unsigned j = 0; j < W; j++) {

			const unsigned q = part + m.S * j;

			if (FORWARD)
				grid[m.row(o, j + W * part) * P + e] = cmul(v[j], along[part * j]);
			else
				at[j] = op.back(m.row(o, q) * P + x, v[j], m.z(o, q), m.y(o, q), x);
		}
	}

	if constexpr (!FORWARD) {

		MRLANG_SYNC();
		inverse(tile, Q, W, l, turns, P, tid, nthreads);
		MRLANG_SYNC();

		for (Walk w(P, tid, nthreads); w.row < W; w.next()) {

			const unsigned q = part + m.S * w.row;

			op.store(m.row(o, q) * P + w.col, tile[(size_t)w.col * Q + w.row], m.z(o, q), m.y(o, q), w.col);
		}
	}
}

/* Along the whole axis for T places of a row and S values of the cut one. */
template <unsigned S, unsigned T, class Op>
MRLANG_DEVICE void chain_turn(const Chain& m, const cplx* table, const Op& op, cplx* grid, cplx* smem,
		unsigned bx, unsigned part, unsigned tid, unsigned nthreads)
{
	constexpr unsigned all = S * T;
	const Light l = m.other;
	const unsigned P = l.P, nx = m.P[2], x0 = bx * T, N = m.axis ? m.P[1] : m.P[0];	/* (an index known only at run time would put `m` on the stack) */
	const Row Q = row_across(all);
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	for (Walk w(T, tid, nthreads); w.row < P; w.next()) {

		if (x0 + w.col >= nx)
			continue;

		cplx v[S];

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			v[r] = grid[m.row(w.row, part + m.W * r) * nx + x0 + w.col];

		brief<(int)S, -1>::run(v);

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			tile[(size_t)w.row * Q + r * T + w.col] = v[r];
	}

	MRLANG_SYNC();

	/* As in `cube_turn`. */
	const auto start = [&](unsigned c) {

		const unsigned x = (x0 + c % T < nx) ? x0 + c % T : nx - 1;

		return BesideAt{ 0, period(N, part + m.W * (c / T), m.centred), period(nx, x, m.along) };
	};

	const auto mid = [&](BesideAt a, cplx v) { return op.mid(m.row(a.f, a.q) * nx + a.x, v, m.z(a.f, a.q), m.y(a.f, a.q), a.x); };

	there_and_back(tile, Q, all, l, turns, P, m.centred, all, tid, nthreads, start, middle_of(mid));

	for (Walk w(T, tid, nthreads); w.row < P; w.next()) {

		if (x0 + w.col >= nx)
			continue;

		cplx v[S];

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			v[r] = tile[(size_t)w.row * Q + r * T + w.col];

		brief<(int)S, 1>::run(v);

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			grid[m.row(w.row, part + m.W * r) * nx + x0 + w.col] = v[r];
	}
}

template <unsigned W, bool FORWARD, class Op>
__global__ MRLANG_REGISTERS(Heavy) void chain_side_kernel(Chain m, const cplx* table, const cplx* along, Op op, cplx* grid)
{
	extern __shared__ __align__(16) unsigned char smem[];
	chain_side<W, FORWARD>(m, table, along, op, grid, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned S, unsigned T, class Op>
__global__ MRLANG_REGISTERS(Heavy) void chain_turn_kernel(Chain m, const cplx* table, Op op, cplx* grid)
{
	extern __shared__ __align__(16) unsigned char smem[];
	chain_turn<S, T>(m, table, op, grid, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* W = 0 where the chain goes by its passes: slabs asked for (`Tune`), or no such cut. */
inline Chain chain_of(const size_t* n, const Length* len, unsigned centred, unsigned along)
{
	Chain m = { { (unsigned)n[0], (unsigned)n[1], (unsigned)n[2] }, 0, 0, 1, centred, along, Light{ len[2] }, Light{ len[0] } };

	if ((0 != tune().slabs) || !is_light(len[2]))
		return m;

	const auto cut = mrlang::planes::chain_cut_of(n[0], n[1], n[2], cube_most(), MRLANG_CUBE_LEAST);

	if (!cut || !is_light(len[1 - cut.axis]))
		return m;

	m.other = Light{ len[1 - cut.axis] };
	m.axis = cut.axis;
	m.W = cut.W;
	m.S = cut.S;
	return m;
}

template <unsigned W, bool FORWARD, class Op>
bool launch_chain_side(const Chain& m, Op op, cplx* grid, cudaStream_t stream)
{
	static const Room room = room_of(chain_side_kernel<W, FORWARD, Op>);
	const size_t shared = shared_of(m.P[2], W);
	const cplx *table = twiddles(m.P[2]), *along = twiddles(m.P[m.axis]);

	if ((nullptr == table) || (nullptr == along)
			|| (cudaSuccess != cudaFuncSetAttribute(chain_side_kernel<W, FORWARD, Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
		return false;

	chain_side_kernel<W, FORWARD, Op><<<dim3(m.P[1 - m.axis], m.S), cube_threads(m.P[2] * W, room), shared, stream>>>(m, table, along, op, grid);
	return true;
}

template <unsigned S, unsigned T, class Op>
bool launch_chain_columns(const Chain& m, Op op, cplx* grid, cudaStream_t stream)
{
	static const Room room = room_of(chain_turn_kernel<S, T, Op>);
	const unsigned P = m.P[1 - m.axis];
	const size_t shared = shared_of(P, S * T);
	const cplx* table = twiddles(P);

	if ((nullptr == table)
			|| (cudaSuccess != cudaFuncSetAttribute(chain_turn_kernel<S, T, Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
		return false;

	chain_turn_kernel<S, T, Op><<<dim3((m.P[2] + T - 1) / T, m.W), cube_threads(P * S * T, room), shared, stream>>>(m, table, op, grid);
	return true;
}

template <bool FORWARD, class Op>
bool pass_chain_side(const Chain& m, Op op, cplx* grid, cudaStream_t stream)
{
	switch (m.W) {
	case 8: return launch_chain_side<8, FORWARD>(m, op, grid, stream);
	case 16: return launch_chain_side<16, FORWARD>(m, op, grid, stream);
	case 24: return launch_chain_side<24, FORWARD>(m, op, grid, stream);
	default: return false;
	}
}

template <unsigned S, class Op>
bool launch_chain_turn(const Chain& m, Op op, cplx* grid, cudaStream_t stream)
{
	return (MORE == cube_columns(m.P[1 - m.axis], S)) ? launch_chain_columns<S, MORE>(m, op, grid, stream)
							: launch_chain_columns<S, FEW>(m, op, grid, stream);
}

template <class Op>
bool pass_chain_turn(const Chain& m, Op op, cplx* grid, cudaStream_t stream)
{
	switch (m.S) {
	case 8: return launch_chain_turn<8>(m, op, grid, stream);
	case 10: return launch_chain_turn<10>(m, op, grid, stream);
	case 12: return launch_chain_turn<12>(m, op, grid, stream);
	case 16: return launch_chain_turn<16>(m, op, grid, stream);
	default: return false;
	}
}

} // namespace mrlang_lines

/* The parts of a unit with a chain (MRLANG_FIRST, lines.cuh), as those with a cube: 4 to 6
 * hold the rows by W, 7 and 8 the turn by S. */
#define MRLANG_CHAIN_ROWS(W, SIDES, HOW) \
	HOW template bool mrlang_lines::launch_chain_side<W, true, SIDES>(const mrlang_lines::Chain&, SIDES, mrlang_lines::cplx*, cudaStream_t); \
	HOW template bool mrlang_lines::launch_chain_side<W, false, SIDES>(const mrlang_lines::Chain&, SIDES, mrlang_lines::cplx*, cudaStream_t);
#define MRLANG_CHAIN_TURN(S, MID, HOW) \
	HOW template bool mrlang_lines::launch_chain_turn<S, MID>(const mrlang_lines::Chain&, MID, mrlang_lines::cplx*, cudaStream_t);

#ifndef MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID)
#elif 0 == MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID) \
	MRLANG_CHAIN_ROWS(8, SIDES, extern) MRLANG_CHAIN_ROWS(16, SIDES, extern) MRLANG_CHAIN_ROWS(24, SIDES, extern) \
	MRLANG_CHAIN_TURN(8, MID, extern) MRLANG_CHAIN_TURN(10, MID, extern) \
	MRLANG_CHAIN_TURN(12, MID, extern) MRLANG_CHAIN_TURN(16, MID, extern)
#elif 4 == MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID) MRLANG_CHAIN_ROWS(8, SIDES, )
#elif 5 == MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID) MRLANG_CHAIN_ROWS(16, SIDES, )
#elif 6 == MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID) MRLANG_CHAIN_ROWS(24, SIDES, )
#elif 7 == MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID) MRLANG_CHAIN_TURN(8, MID, ) MRLANG_CHAIN_TURN(10, MID, )
#elif 8 == MRLANG_PART
#define MRLANG_CHAINS(SIDES, MID) MRLANG_CHAIN_TURN(12, MID, ) MRLANG_CHAIN_TURN(16, MID, )
#endif

#endif

#ifndef MRLANG_CHAINS	/* no such launches here */
#define MRLANG_CHAINS(SIDES, MID)
#endif
#endif /* MRLANG_CHAIN_CUH */
