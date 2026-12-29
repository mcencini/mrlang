/* The transforms of a product with samples off the grid: a volume onto a finer grid that
 * wraps around its origin, and back.  The samples' side, spreading and reading off, is no
 * kernel of ours: a unit calls it between the two (`Samples`).
 *
 *   there  z: the image as the product loads it (maps, the kernel's correction, whatever
 *             stands there), into the columns of the grid it reaches;  y: those columns in
 *             place;  x: all rows in place
 *   back   the same backwards, into the image as the product stores it
 *
 * cuFFT with callbacks moves the whole grid in every pass, although the image fills 0.8 of
 * an edge at an upsampling of 1.25 and half of it at 2.  It works in place too, so the peak
 * is the same.  A40, one coil, ms, cuFFT and these: 256^3 on 320^3 there 3.02 and 2.54,
 * back 3.28 and 2.82, 192^3 on 240^3 1.31 and 1.12, 1.36 and 1.28.
 *
 * Where y has the factors (`grid_split`) it has no trip of its own, as in cube.cuh: with
 * y = r + S m and the frequency k = j + F l, N = F S,
 *
 *   X[j + F l] = sum_r w_S^(r l)  w_N^(r j)  sum_m w_F^(m j) x[r + S m]
 *                \-- 2nd trip --/ \------------ 1st trip --------------/
 *
 * a thread takes F or S values of y in its registers, beside the lines along z or x.
 * Between the trips frequency j of part r waits in row j + F r of its plane, so that a trip
 * writes the rows it read.  The image is in the trip along z on the way there, which is
 * the first, and in the one along x on the way back, the last: there and there alone whole
 * sectors of 32 bytes are read and written on both sides. */
#ifndef MRLANG_GRID_CUH
#define MRLANG_GRID_CUH

#include "cube.cuh"
#include "samples.h"

namespace mrlang_lines MRLANG_LOCAL {

#ifdef MRLANG_LINES_CUBE

/* The image, n, and the grid, N; the axes are z, y and x. */
struct Grid {

	unsigned n[3], N[3];
	Light len[3];
	/* The points of the grid that samples touch, a bit for four neighbours along x: a unit of
	 * the card's memory.  The others are neither written before the samples are read off nor
	 * read after they were spread.  Null: all. */
	const unsigned* touched;

	/* Where voxel i of an axis lies in the grid, frequency 0 first, and which voxel lies at k:
	 * the image's edge or more where there is none. */
	MRLANG_DEVICE unsigned lies(int d, unsigned i) const { return (i >= n[d] / 2) ? i - n[d] / 2 : N[d] - n[d] / 2 + i; }
	MRLANG_DEVICE unsigned voxel(int d, unsigned k) const
	{
		const unsigned i = k + n[d] / 2;
		return (i >= N[d]) ? i - N[d] : i;
	}

	MRLANG_DEVICE bool seen(unsigned z, unsigned y, unsigned x) const
	{
		if (nullptr == touched)
			return true;

		const unsigned row = (N[2] + 127) / 128;

		return touched[((size_t)z * N[1] + y) * row + x / 128] >> (x / 4 % 32) & 1;
	}
};

/* Of a pass between two others: no image. */
struct Between {

	static constexpr bool heavy = false;

	MRLANG_DEVICE cplx load(size_t, unsigned, unsigned, unsigned) const { return czero(); }
	MRLANG_DEVICE double store(size_t, cplx, unsigned, unsigned, unsigned) const { return 0.; }
};

/* V values of y, and lines along z for T places of x (Z) or whole rows (not Z). */
template <unsigned V, unsigned T, bool Z, bool FORWARD, class Op>
MRLANG_DEVICE void grid_trip(const Grid& a, const cplx* table, const cplx* along, const Op& op, cplx* grid, cplx* smem,
		unsigned bx, unsigned part, unsigned tid, unsigned nthreads)
{
	constexpr bool IMAGE = Z == FORWARD;
	constexpr int axis = Z ? 0 : 2;
	constexpr unsigned lines = V * T;
	const Light l = a.len[axis];
	const unsigned N = a.N[axis], n = a.n[axis];
	/* the other factor of y, and the places across: x by T, or a plane */
	const unsigned other = a.N[1] / V, across = bx * T;
	/* Before the image's trip only its voxels of the other axis are there. */
	const unsigned wide = IMAGE ? a.n[2 - axis] : a.N[2 - axis];
	const size_t row = a.N[2], plane = row * a.N[1];
	const Row Q = Z ? row_across(lines) : row_along(N, lines);
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	/* Value v of y, column c, place e along the lines, as the grid has it. */
	const auto at = [&](unsigned v, unsigned c, unsigned e) -> cplx& {

		const unsigned y = IMAGE ? v + V * part : part + other * v;
		const unsigned beside = IMAGE ? a.lies(2 - axis, across + c) : across + c;

		return grid[(Z ? e : beside) * plane + y * row + (Z ? beside : e)];
	};

	/* Whether samples touch it.  Between the trips every place counts. */
	const auto seen = [&](unsigned v, unsigned c, unsigned e) {

		return IMAGE || a.seen(Z ? e : across + c, part + other * v, Z ? across + c : e);
	};

	/* `each` for value m of y, column c, place e where the image has a voxel. */
	const auto pixel = [&](unsigned m, unsigned c, unsigned e, auto each) {

		const unsigned i = a.voxel(axis, e), y = a.voxel(1, part + other * m);

		if ((i >= n) || (y >= a.n[1]) || (across + c >= wide))
			return;

		const unsigned x = Z ? across + c : i, z = Z ? i : across + c;

		each(((size_t)z * a.n[1] + y) * a.n[2] + x, z, y, x);
	};

	if constexpr (FORWARD) {

		if constexpr (IMAGE && Op::heavy) {

			/* One voxel a thread, as on the way back.  A40, 192^3, 8 coils, maps made
			 * where they are used: all V in the registers took 2.4 ms longer. */
			bool done = false;

			if constexpr (makes_maps<Op>::value) {

				done = op.maps().shared(n);

				for (unsigned k = tid; done && (k < n / 8 * lines); k += nthreads) {

					const unsigned c = k % lines, i = k / lines, x = across + c % T;
					const unsigned y = a.voxel(1, part + other * (c / T));
					const bool some = (y < a.n[1]) && (x < wide);
					cplx map[8];

					if (some)
						op.maps().eight(i, y, x, map);

					MRLANG_UNROLL
					for (unsigned j = 0; j < 8; j++) {

						const unsigned z = i + j * (n / 8);

						tile[(size_t)a.lies(0, z) * Q + c] = some ? op.load(((size_t)z * a.n[1] + y) * a.n[2] + x, z, y, x, map[j]) : czero();
					}
				}
			}

			if (!done)
				ahead(N, lines, tid, nthreads,
					[&](unsigned e, unsigned c) {

						cplx v = czero();

						pixel(c / T, c % T, e, [&](size_t g, unsigned z, unsigned y, unsigned x) { v = op.load(g, z, y, x); });
						return v;
					},
					[&](unsigned e, unsigned c, cplx v) { tile[(size_t)e * Q + c] = v; });

			MRLANG_SYNC();
		}

		for (unsigned k = tid; k < N * T; k += nthreads) {

			const unsigned c = k % T, e = k / T;
			cplx v[V];

			MRLANG_UNROLL
			for (unsigned m = 0; m < V; m++)
				v[m] = czero();

			if ((a.voxel(axis, e) < n) && (across + c < wide)) {

				MRLANG_UNROLL
				for (unsigned m = 0; m < V; m++) {

					if constexpr (IMAGE && Op::heavy)
						v[m] = tile[(size_t)e * Q + m * T + c];
					else if constexpr (IMAGE)
						pixel(m, c, e, [&](size_t g, unsigned z, unsigned y, unsigned x) { v[m] = op.load(g, z, y, x); });
					else
						v[m] = at(m, c, e);
				}

				brief<(int)V, -1>::run(v);
			}

			MRLANG_UNROLL
			for (unsigned j = 0; j < V; j++)
				tile[(size_t)e * Q + j * T + c] = IMAGE ? cmul(v[j], along[part * j]) : v[j];
		}

		MRLANG_SYNC();
		forward(tile, Q, lines, l, turns, N, tid, nthreads);
	}

	/* The frequencies, neighbours in the grid by neighbouring threads. */
	const auto inside = [&](unsigned c, unsigned e) { return (across + c % T < wide) && seen(c / T, c % T, e); };

	if constexpr (FORWARD) {

		for (Walk w(Z ? lines : N, tid, nthreads); w.row < (Z ? N : lines); w.next()) {

			const unsigned c = Z ? w.col : w.row, e = Z ? w.row : w.col;

			if (inside(c, e))
				at(c / T, c % T, e) = tile[(size_t)spot(l, e) * Q + c];
		}

	} else {

		ahead(Z ? N : lines, Z ? lines : N, tid, nthreads,
			[&](unsigned row, unsigned col) {

				const unsigned c = Z ? col : row, e = Z ? row : col;

				return inside(c, e) ? at(c / T, c % T, e) : czero();
			},
			[&](unsigned row, unsigned col, cplx v) { tile[(size_t)spot(l, Z ? row : col) * Q + (Z ? col : row)] = v; });

		MRLANG_SYNC();
		inverse(tile, Q, lines, l, turns, N, tid, nthreads);
		MRLANG_SYNC();

		for (unsigned k = tid; k < N * T; k += nthreads) {

			const unsigned c = k % T, e = k / T;

			if ((a.voxel(axis, e) >= n) || (across + c >= wide))
				continue;

			cplx v[V];

			MRLANG_UNROLL
			for (unsigned j = 0; j < V; j++) {

				v[j] = tile[(size_t)e * Q + j * T + c];

				if (IMAGE)
					v[j] = cmulc(v[j], along[part * j]);
			}

			brief<(int)V, 1>::run(v);

			MRLANG_UNROLL
			for (unsigned r = 0; r < V; r++)
				(IMAGE ? tile[(size_t)e * Q + r * T + c] : at(r, c, e)) = v[r];
		}

		if constexpr (IMAGE) {

			/* The voxels by way of the tile, one a thread: V of them with their weights do
			 * not fit a thread's registers (A40, 192^3: 0.76 ms in place of 0.61). */
			MRLANG_SYNC();

			double sum = 0.;
			bool done = false;

			if constexpr (makes_maps<Op>::value) {

				done = op.maps().shared(n);

				for (unsigned k = tid; done && (k < n / 8 * V); k += nthreads) {

					const unsigned m = k / (n / 8), i = k % (n / 8), y = a.voxel(1, part + other * m);
					cplx map[8];

					if ((y >= a.n[1]) || (across >= wide))
						continue;

					op.maps().eight(across, y, i, map);

					MRLANG_UNROLL
					for (unsigned j = 0; j < 8; j++) {

						const unsigned x = i + j * (n / 8);

						sum += op.store(((size_t)across * a.n[1] + y) * a.n[2] + x, tile[(size_t)a.lies(2, x) * Q + m], across, y, x, map[j]);
					}
				}
			}

			for (unsigned k = tid; !done && (k < N * V); k += nthreads) {

				const unsigned m = k / N, e = k % N;

				pixel(m, 0, e, [&](size_t g, unsigned z, unsigned y, unsigned x) { sum += op.store(g, tile[(size_t)e * Q + m], z, y, x); });
			}

			op.last().total(sum, reinterpret_cast<double*>(smem), (size_t)across * other + part, tid, nthreads);
		}
	}
}

/* T lines of an axis side by side: along the image's x, or T rows.  Block `bx` of those and,
 * along z and y, line `by` of the other axis. */
template <int AXIS, bool FORWARD, class Op>
MRLANG_DEVICE void grid_lines(const Grid& a, const cplx* table, const Op& op, cplx* grid, cplx* smem, unsigned T,
		unsigned bx, unsigned by, unsigned tid, unsigned nthreads)
{
	constexpr bool ROWS = 2 == AXIS, IMAGE = 0 == AXIS;
	const Light l = a.len[AXIS];
	const unsigned N = a.N[AXIS], n = a.n[AXIS];
	const size_t row = a.N[2], plane = row * a.N[1], first = (size_t)bx * T;
	const size_t lines = ROWS ? (size_t)a.N[1] * a.N[0] : a.n[2];
	const Row Q = ROWS ? row_along(N, T) : row_across(T);
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const Roots turns{ smem };

	/* Entry e of line c in the grid. */
	const auto at = [&](unsigned c, unsigned e) -> cplx& {

		if (ROWS)
			return grid[(first + c) * row + e];

		const unsigned x = a.lies(2, (unsigned)first + c);

		return (1 == AXIS) ? grid[by * plane + e * row + x] : grid[e * plane + a.lies(1, by) * row + x];
	};

	/* The way there writes all points of a row: leaving some out gained nothing, and asking
	 * cost 4 % (A40, 240^3 and 320^3). */
	const auto seen = [&](unsigned c, unsigned e) {

		const size_t line = first + c;

		return a.seen((unsigned)(line / a.N[1]), (unsigned)(line % a.N[1]), e);
	};

	const auto place = [&](unsigned c, unsigned i) { return ((size_t)i * a.n[1] + by) * a.n[2] + first + c; };

	ahead(ROWS ? T : N, ROWS ? N : T, tid, nthreads,
		[&](unsigned one, unsigned two) {

			const unsigned c = ROWS ? one : two, e = ROWS ? two : one;
			const unsigned i = a.voxel(AXIS, e);
			cplx v = czero();

			if ((first + c >= lines) || (FORWARD && (i >= n)))
				;	/* no line there, or nothing on it yet */
			else if constexpr (FORWARD && IMAGE)
				v = op.load(place(c, i), i, by, (unsigned)first + c);
			else if (FORWARD || !ROWS || seen(c, e))
				v = at(c, e);

			return v;
		},
		[&](unsigned one, unsigned two, cplx v) {

			const unsigned c = ROWS ? one : two, e = ROWS ? two : one;

			tile[(size_t)(FORWARD ? e : spot(l, e)) * Q + c] = v;
		});

	MRLANG_SYNC();

	if (FORWARD)
		forward(tile, Q, T, l, turns, N, tid, nthreads);
	else
		inverse(tile, Q, T, l, turns, N, tid, nthreads);

	MRLANG_SYNC();

	double sum = 0.;

	for (unsigned k = tid; k < N * T; k += nthreads) {

		const unsigned c = ROWS ? k / N : k % T, e = ROWS ? k % N : k / T;
		const unsigned i = a.voxel(AXIS, e);

		if ((first + c >= lines) || (!FORWARD && (i >= n)))
			continue;

		const cplx v = tile[(size_t)(FORWARD ? spot(l, e) : e) * Q + c];

		if constexpr (FORWARD || !IMAGE)
			at(c, e) = v;
		else
			sum += op.store(place(c, i), v, i, by, (unsigned)first + c);
	}

	if constexpr (IMAGE && !FORWARD)
		op.last().total(sum, reinterpret_cast<double*>(smem), bx + (size_t)by * ((lines + T - 1) / T), tid, nthreads);
}

template <unsigned V, unsigned T, bool Z, bool FORWARD, class Op>
__global__ MRLANG_REGISTERS(Heavy) void grid_trip_kernel(Grid a, const cplx* table, const cplx* along, Op op, cplx* grid)
{
	extern __shared__ __align__(16) unsigned char smem[];
	grid_trip<V, T, Z, FORWARD>(a, table, along, op, grid, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <int AXIS, bool FORWARD, class Op>
__global__ MRLANG_REGISTERS(Light) void grid_lines_kernel(Grid a, const cplx* table, Op op, cplx* grid, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	grid_lines<AXIS, FORWARD>(a, table, op, grid, reinterpret_cast<cplx*>(smem), T, blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* The first and the last trip hold the product's own code, and are in its unit; the ones
 * between are the same for all (grid.cu). */
template <unsigned V, bool Z, bool FORWARD, class Op>
bool launch_grid_trip(const Grid& a, Op op, cplx* grid, cudaStream_t stream)
{
	constexpr int axis = Z ? 0 : 2;
	constexpr unsigned T = Z ? (unsigned)FEW : 1;
	static const Room room = room_of(grid_trip_kernel<V, T, Z, FORWARD, Op>);

	/* Short rows of the way there that leave most of their writes out gain nothing from 512
	 * (A40: 24 rows of 240 0.36 ms for 0.43, 36 of 320 1.37 for 0.98). */
	const bool few = FORWARD && !Z && (nullptr != a.touched) && (a.N[2] * V < 8192);
	const unsigned threads = std::min((0 != tune().threads) ? tune().threads : few ? 256u : 512u, room.most);
	const size_t shared = shared_of(a.N[axis], V * T, threads);
	const cplx *table = twiddles(a.N[axis]), *along = twiddles(a.N[1]);

	if ((nullptr == table) || (nullptr == along)
			|| (cudaSuccess != cudaFuncSetAttribute(grid_trip_kernel<V, T, Z, FORWARD, Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared)))
		return false;

	const unsigned wide = (Z == FORWARD) ? a.n[2 - axis] : a.N[2 - axis];

	grid_trip_kernel<V, T, Z, FORWARD, Op><<<dim3((wide + T - 1) / T, a.N[1] / V), threads, shared, stream>>>(a, table, along, op, grid);
	return true;
}

template <int AXIS, bool FORWARD, class Op>
bool launch_grid_lines(const Grid& a, Op op, cplx* grid, cudaStream_t stream)
{
	const unsigned N = a.N[AXIS];
	/* The best on an A40 of 16 or 8 columns, 8, 4 or 2 rows, 128 or 256 threads, at 320 and
	 * at 240: within 2 %. */
	const unsigned most = (2 == AXIS) ? 4 : FORWARD ? 8 : 16;
	const unsigned T = std::min((2 == AXIS) ? row_tile_of(N) : tile_of(N), most);
	const size_t across = (2 == AXIS) ? (size_t)a.N[1] * a.N[0] : a.n[2];
	const unsigned down = (2 == AXIS) ? 1 : (1 == AXIS) ? a.N[0] : a.n[1];
	const cplx* table = twiddles(N);

	if ((0 == T) || (nullptr == table))
		return false;

	const unsigned threads = (0 != tune().threads) ? tune().threads : 256;

	grid_lines_kernel<AXIS, FORWARD, Op><<<dim3((unsigned)((across + T - 1) / T), down), threads, shared_of(N, T, threads), stream>>>(a, table, op, grid, T);
	return true;
}

/* How many values of y go with the columns, the rest with the rows; 0: three trips, on a card
 * whose blocks have less memory or for a y that does not split so.  A40, 240^3, ms: there
 * 10 x 24 0.96, 12 x 20 0.98, back 8 x 30 1.18, 10 x 24 1.22, by three trips 1.25 and 1.32.
 * 320 along all three does not fit: 16 x 20 of 2 columns took 2.9 and 3.3 for 2.6 and 2.8. */
unsigned grid_split(const Grid& a, bool there);

/* The axis of the last trip, which writes the image: whole rows, or along z of three trips. */
inline unsigned grid_back_axis(const Grid& a) { return (0 == grid_split(a, false)) ? 0 : 2; }

/* The trips without the image: the second there, the first back; and zeros where samples will
 * be spread. */
bool grid_rows_there(const Grid& a, cplx* grid, cudaStream_t stream);
bool grid_columns_back(const Grid& a, cplx* grid, cudaStream_t stream);
bool grid_clear(const Grid& a, cplx* grid, cudaStream_t stream);

/* `go` with the first of the lengths that is `v`. */
template <unsigned... V, class Go>
bool grid_of_length(unsigned v, Go go)
{
	bool ok = false;
	(void)((v == V && (ok = go(std::integral_constant<unsigned, V>{}), true)) || ...);
	return ok;
}

template <class Op>
bool pass_grid_there(const Grid& a, Op op, cplx* grid, cudaStream_t s)
{
	const unsigned v = grid_split(a, true);
	const bool ok = (0 == v) ? launch_grid_lines<0, true>(a, op, grid, s)
		: grid_of_length<8, 9, 10>(v, [&](auto n) { return launch_grid_trip<decltype(n)::value, true, true>(a, op, grid, s); });

	return ok && grid_rows_there(a, grid, s);
}

template <class Op>
bool pass_grid_back(const Grid& a, Op op, cplx* grid, cudaStream_t s)
{
	const unsigned v = grid_split(a, false);

	if (!grid_columns_back(a, grid, s))
		return false;

	return (0 == v) ? launch_grid_lines<0, false>(a, op, grid, s)
		: grid_of_length<20, 24, 25, 27, 30, 32>(a.N[1] / v, [&](auto n) { return launch_grid_trip<decltype(n)::value, false, false>(a, op, grid, s); });
}

/* Whether a grid is transformed so: lengths the short kernel takes, and an image no larger.  A
 * small grid that the image fills well is left to cuFFT.  A40, 8 coils, time of these passes
 * over cuFFT's, there / back, at an upsampling of 1.25: 32^3 1.72 / 1.48, 64^3 1.28 / 1.12,
 * 96^3 1.03 / 0.94, 128^3 0.92 / 0.90, 192^3 0.91 / 0.94; at 2: 32^3 1.02 / 1.01, 64^3 0.60 /
 * 0.68, 192^3 0.56 / 0.56. */
bool grid_of(const size_t* n, const int64_t* N, const unsigned* touched, Grid* a);

/* What was said of the next kernel's samples (`mrlang_lines_samples`), once. */
const MrlangSamples* samples_given(void);

#endif

} // namespace mrlang_lines

#endif /* MRLANG_GRID_CUH */
