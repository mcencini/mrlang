/* A volume's transform, what lies between and the transform back in three trips through
 * the card's memory, where the passes of lines.cuh take five.  The second axis has no
 * trip of its own: with y = r + S m and the frequency j + W l, N = W S,
 *
 *   X[j + W l] = sum_r w_S^(r l)  w_N^(r j)  sum_m w_W^(m j) x[r + S m]
 *                \-- 2nd trip --/ \------------ 1st trip --------------/
 *
 * a thread takes W or S values of y in its registers beside the lines of a trip along
 * another axis: whole rows with the image in them, there and back (`side`), and between
 * them the first axis, there and back, with the middle (`turn`).  Between the trips
 * frequency j of part r lies in row j + W r, so that every trip writes what it read.
 *
 * The same trick as in grid.cuh.  A40, 8 coils, by five passes and by three, ms:
 * 128^3 3.59, 2.76; 160^3 6.96, 5.96; 192^3 12.9, 9.8; 240^3 23.2, 21.4; 256^3 27.0, 23.2;
 * 192 x 256^2 20.4, 17.3; 128 x 256^2 13.7, 11.1; the eight frequency sets of a radial scan at 192^3 105.9, 78.2.
 * The volume between the trips is the same one, and so is the memory. */
#ifndef MRLANG_CUBE_CUH
#define MRLANG_CUBE_CUH

#include "lines.cuh"
#include "between.h"
#include "short.h"

#if defined(__CUDACC__) && !defined(MRLANG_LINES_LIBRARY) && !defined(MRLANG_LINES_DX)
#define MRLANG_LINES_CUBE

namespace mrlang_lines MRLANG_LOCAL {

/* The volume, (P0, P1, P2), and how the second axis is cut: W with the rows, S beside. */
struct Cube {

	unsigned P[3];
	unsigned W, S, centred;
	Light rows, first;	/* the lengths of the last axis and of the first */
};

#ifndef MRLANG_CUBE_LEAST
#define MRLANG_CUBE_LEAST ((size_t)1 << 20)
#endif

/* Places of a row beside each other in the pass that turns back: two sectors of the cache
 * where a block has the room, else one. */
enum { FEW = mrlang::planes::CUT_COLUMNS, MORE = 2 * FEW };

/* Rows of a plane, W apart by S, with the image.  Its values pass through the tile, a few of
 * them asked for at once (`ahead`): W of them and their weights do not fit a thread's
 * registers.  A40, this pass alone with a full map, the way there, one by one and by 4,
 * ms: 192^3 0.353, 0.326; 256^3 0.882, 0.811.  Both ways then go at the memory's speed, 520
 * to 550 GB/s: only fewer bytes would make them faster. */
template <unsigned W, bool FORWARD, class Op>
MRLANG_DEVICE void cube_side(const Cube& m, const cplx* table, const cplx* along, const Op& op, cplx* grid, cplx* smem,
		unsigned plane, unsigned part, unsigned tid, unsigned nthreads)
{
	const Light l = m.rows;
	const unsigned P = l.P;
	const Row Q = row_along(P, W);
	const size_t first = (size_t)plane * m.P[1];
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	const auto beside = [&] {

		for (unsigned e = tid; e < P; e += nthreads) {

			cplx* const at = tile + (size_t)e * Q;
			cplx v[W];

			MRLANG_UNROLL
			for (unsigned j = 0; j < W; j++)
				v[j] = FORWARD ? at[j] : cmulc(at[j], along[part * j]);

			brief<(int)W, FORWARD ? -1 : 1>::run(v);

			MRLANG_UNROLL
			for (unsigned j = 0; j < W; j++)
				at[j] = FORWARD ? cmul(v[j], along[part * j]) : v[j];
		}

		MRLANG_SYNC();
	};

	/* The maps of eight voxels of a row at once, where a pass makes them: what `each` does
	 * with a place of the row, its row and the map there. */
	const auto shared = [&](auto each) {

		if constexpr (makes_maps<Op>::value) {

			if (!op.maps().shared(P))
				return false;

			for (Walk w(P / 8, tid, nthreads); w.row < W; w.next()) {

				cplx map[8];

				op.maps().eight(plane, part + m.S * w.row, w.col, map);

				MRLANG_UNROLL
				for (unsigned j = 0; j < 8; j++)
					each(w.col + j * (P / 8), w.row, map[j]);
			}

			return true;
		}

		return false;
	};

	if constexpr (FORWARD) {

		const bool done = shared([&](unsigned x, unsigned row, cplx map) {

			const unsigned y = part + m.S * row;

			if constexpr (makes_maps<Op>::value)
				tile[(size_t)x * Q + row] = op.load((first + y) * P + x, plane, y, x, map);
		});

		if (!done)
			settled<true>(op, [&](const auto& op) {

				ahead<ahead_of<decltype(op)>>(W, P, tid, nthreads,
					[&](unsigned row, unsigned x) {

						const unsigned y = part + m.S * row;

						return load_at(op, (first + y) * P + x, plane, y, x, 0);
					},
					[&](unsigned row, unsigned x, cplx v) { tile[(size_t)x * Q + row] = v; });
			});

		MRLANG_SYNC();
		beside();
		forward(tile, Q, W, l, turns, P, tid, nthreads);
	}

	const auto there = [&](unsigned row, unsigned x) -> cplx& { return grid[(first + row + W * part) * P + x]; };
	const auto here = [&](unsigned row, unsigned x) -> cplx& { return tile[(size_t)spot(l, x) * Q + row]; };

	if constexpr (FORWARD) {

		for (Walk w(P, tid, nthreads); w.row < W; w.next())
			there(w.row, w.col) = here(w.row, w.col);

	} else {

		ahead(W, P, tid, nthreads, there, [&](unsigned row, unsigned x, cplx v) { here(row, x) = v; });

		MRLANG_SYNC();
		inverse(tile, Q, W, l, turns, P, tid, nthreads);
		MRLANG_SYNC();
		beside();

		double sum = 0.;

		const bool done = shared([&](unsigned x, unsigned row, cplx map) {

			const unsigned y = part + m.S * row;

			if constexpr (makes_maps<Op>::value)
				sum += op.store((first + y) * P + x, tile[(size_t)x * Q + row], plane, y, x, map);
		});

		if (!done)
			settled<false>(op, [&](const auto& op) {

				for (Walk w(P, tid, nthreads); w.row < W; w.next()) {

					const unsigned y = part + m.S * w.row;

					sum += store_at(op, (first + y) * P + w.col, tile[(size_t)w.col * Q + w.row], plane, y, w.col, 0);
				}
			});

		total_at(op, sum, smem, (size_t)plane * m.S + part, tid, nthreads, 0);
	}
}

/* Along the first axis for T places of a row and S rows, the middle, and back.  The middle
 * is done within the last butterflies there and the first back: two trips through
 * the tile less, and a thread asks for the weights of 16 (or 8) frequencies at once.  One after
 * the other they were waited for one by one, longer than the transforms took: A40, this
 * pass alone, ms: 192^3 0.361 to 0.282, 256^3 0.909 to 0.804 (without any transform 0.304 and 0.807). */
template <unsigned S, unsigned T, class Op>
MRLANG_DEVICE void cube_turn(const Cube& m, const cplx* table, const Op& op, cplx* grid, cplx* smem,
		unsigned bx, unsigned part, unsigned tid, unsigned nthreads)
{
	constexpr unsigned all = S * T;
	const Light l = m.first;
	const unsigned P = l.P, nx = m.P[2], x0 = bx * T;
	const Row Q = row_across(all);
	const size_t plane = (size_t)m.P[1] * nx;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	const auto at = [&](unsigned r, unsigned c, unsigned e) -> cplx& {

		return grid[e * plane + (size_t)(part + m.W * r) * nx + x0 + c];
	};

	for (Walk w(T, tid, nthreads); w.row < P; w.next()) {

		if (x0 + w.col >= nx)
			continue;

		cplx v[S];

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			v[r] = at(r, w.col, w.row);

		brief<(int)S, -1>::run(v);

		MRLANG_UNROLL
		for (unsigned r = 0; r < S; r++)
			tile[(size_t)w.row * Q + r * T + w.col] = v[r];
	}

	MRLANG_SYNC();

	const auto start = [&](unsigned c) {

		const unsigned x = (x0 + c % T < nx) ? x0 + c % T : nx - 1;	/* past the row: values nobody stores */

		return BesideAt{ 0, period(m.P[1], part + m.W * (c / T), m.centred), period(nx, x, m.centred) };
	};

	const auto mid = [&](BesideAt a, cplx v) { return mid_at(op, a.f * plane + (size_t)a.q * nx + a.x, v, a.f, a.q, a.x, 0); };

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
			at(r, w.col, w.row) = v[r];
	}
}

template <unsigned W, bool FORWARD, class Op>
__global__ MRLANG_REGISTERS(Heavy) void cube_side_kernel(Cube m, const cplx* table, const cplx* along, Op op, cplx* grid)
{
	extern __shared__ __align__(16) unsigned char smem[];
	cube_side<W, FORWARD>(m, table, along, op, grid, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned S, unsigned T, class Op>
__global__ MRLANG_REGISTERS(Heavy) void cube_turn_kernel(Cube m, const cplx* table, Op op, cplx* grid)
{
	extern __shared__ __align__(16) unsigned char smem[];
	cube_turn<S, T>(m, table, op, grid, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* `go` with W or S as a number of the code. */
template <class Go>
bool cube_rows(unsigned W, Go go)
{
	switch (W) {
	case 16: return go(std::integral_constant<unsigned, 16>{});
	case 24: return go(std::integral_constant<unsigned, 24>{});
	case 32: return go(std::integral_constant<unsigned, 32>{});
	default: return false;
	}
}

template <class Go>
bool cube_beside(unsigned S, Go go)
{
	switch (S) {
	case 8: return go(std::integral_constant<unsigned, 8>{});
	case 10: return go(std::integral_constant<unsigned, 10>{});
	default: return false;
	}
}

/* The shared memory a block may have on the current card: 48 KiB unless asked for. */
inline size_t cube_most(void)
{
	int device = 0, most = 0;

	if (   (cudaSuccess != cudaGetDevice(&device))
	    || (cudaSuccess != cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device))) {

		cudaGetLastError();
		return 0;
	}

	return (size_t)most;
}

/* FEW or MORE, for lines of P points and S of them beside each place. */
inline unsigned cube_columns(unsigned P, unsigned S)
{
	return (FEW == tune().strided) ? (unsigned)FEW : (unsigned)mrlang::planes::cut_columns(P, S, cube_most());
}

/* How a volume is taken, W = 0 where by the five passes: zero-filled, several
 * coefficients, slabs asked for (`Tune`), a second axis without the two factors, a block without the room, or a
 * volume so small that its launches would not fill a card. */
inline Cube cube_of(const size_t* n, const unsigned* P, const Length* len, size_t count, unsigned centred)
{
	Cube m = { { P[0], P[1], P[2] }, 0, 0, centred, Light{ len[2] }, Light{ len[0] } };

	if ((1 != count) || (n[0] != P[0]) || (n[1] != P[1]) || (n[2] != P[2]) || (0 != tune().slabs)
			|| !is_light(len[0]) || !is_light(len[2]))
		return m;

	const auto cut = mrlang::planes::cut_of(P[0], P[1], P[2], cube_most(), MRLANG_CUBE_LEAST);

	m.W = cut.W;
	m.S = cut.S;
	return m;
}

/* 512 threads were the best on an A40, and 256 for the rows of 160^3: 1.8 ms for 2.0. */
inline unsigned cube_threads(unsigned values, const Room& room)
{
	const unsigned asked = (0 != tune().threads) ? tune().threads : (values <= 3200) ? 256 : 512;

	return std::min(asked, room.most);
}

/* The launches for one W and for one S, functions of their own: a unit is compiled in parts
 * (MRLANG_CUBES below). */
template <unsigned W, bool FORWARD, class Op>
bool launch_cube_side(const Cube& m, Op op, cplx* grid, cudaStream_t stream)
{
	static const Room room = room_of(cube_side_kernel<W, FORWARD, Op>);
	const unsigned threads = cube_threads(m.P[2] * W, room);
	const size_t shared = shared_of(m.P[2], W, threads);
	const cplx *table = twiddles(m.P[2]), *along = twiddles(m.P[1]);

	if ((nullptr == table) || (nullptr == along)
			|| (cudaSuccess != cudaFuncSetAttribute(cube_side_kernel<W, FORWARD, Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
		return false;

	cube_side_kernel<W, FORWARD, Op><<<dim3(m.P[0], m.S), threads, shared, stream>>>(m, table, along, op, grid);
	return true;
}

template <unsigned S, unsigned T, class Op>
bool launch_cube_columns(const Cube& m, Op op, cplx* grid, cudaStream_t stream)
{
	static const Room room = room_of(cube_turn_kernel<S, T, Op>);
	const size_t shared = shared_of(m.P[0], S * T);
	const cplx* table = twiddles(m.P[0]);

	if ((nullptr == table)
			|| (cudaSuccess != cudaFuncSetAttribute(cube_turn_kernel<S, T, Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
		return false;

	cube_turn_kernel<S, T, Op><<<dim3((m.P[2] + T - 1) / T, m.W), cube_threads(m.P[0] * S * T, room), shared, stream>>>(m, table, op, grid);
	return true;
}

template <unsigned S, class Op>
bool launch_cube_turn(const Cube& m, Op op, cplx* grid, cudaStream_t stream)
{
	return (MORE == cube_columns(m.P[0], S)) ? launch_cube_columns<S, MORE>(m, op, grid, stream)
						: launch_cube_columns<S, FEW>(m, op, grid, stream);
}

template <bool FORWARD, class Op>
bool pass_cube_side(const Cube& m, Op op, cplx* grid, cudaStream_t stream)
{
	return cube_rows(m.W, [&](auto w) { return launch_cube_side<decltype(w)::value, FORWARD>(m, op, grid, stream); });
}

template <class Op>
bool pass_cube_turn(const Cube& m, Op op, cplx* grid, cudaStream_t stream)
{
	return cube_beside(m.S, [&](auto s) { return launch_cube_turn<decltype(s)::value>(m, op, grid, stream); });
}

} // namespace mrlang_lines

/* The parts of a unit with a cube (MRLANG_FIRST, lines.cuh), before the first use: part 0
 * says that its launches are elsewhere, 4 to 6 hold the rows by W, 7 and 8 the turn by S. */
#define MRLANG_CUBE_ROWS(W, IN, OUT, HOW) \
	HOW template bool mrlang_lines::launch_cube_side<W, true, IN>(const mrlang_lines::Cube&, IN, mrlang_lines::cplx*, cudaStream_t); \
	HOW template bool mrlang_lines::launch_cube_side<W, false, OUT>(const mrlang_lines::Cube&, OUT, mrlang_lines::cplx*, cudaStream_t);
#define MRLANG_CUBE_TURN(S, MID, HOW) \
	HOW template bool mrlang_lines::launch_cube_turn<S, MID>(const mrlang_lines::Cube&, MID, mrlang_lines::cplx*, cudaStream_t);

#ifndef MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT)
#elif 0 == MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT) \
	MRLANG_CUBE_ROWS(16, IN, OUT, extern) MRLANG_CUBE_ROWS(24, IN, OUT, extern) MRLANG_CUBE_ROWS(32, IN, OUT, extern) \
	MRLANG_CUBE_TURN(8, MID, extern) MRLANG_CUBE_TURN(10, MID, extern)
#elif 4 == MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT) MRLANG_CUBE_ROWS(16, IN, OUT, )
#elif 5 == MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT) MRLANG_CUBE_ROWS(24, IN, OUT, )
#elif 6 == MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT) MRLANG_CUBE_ROWS(32, IN, OUT, )
#elif 7 == MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT) MRLANG_CUBE_TURN(8, MID, )
#elif 8 == MRLANG_PART
#define MRLANG_CUBES(IN, MID, OUT) MRLANG_CUBE_TURN(10, MID, )
#endif

#endif

#ifndef MRLANG_CUBES	/* no such launches here */
#define MRLANG_CUBES(IN, MID, OUT)
#endif
#endif /* MRLANG_CUBE_CUH */
