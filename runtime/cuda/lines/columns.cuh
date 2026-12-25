/* The normal operator of an encoding that is alike along the readout, a few places
 * of it at a time: all coils of these before the next ones.  What
 * `mri-emit-lines` writes for maps, a transform along the two outer axes, weights,
 * and the way back (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitColumns`).
 *
 * On a processor no coil's image is an array anywhere: the image is read once and written once,
 * and the rest is in a core's cache.  `folded_piece` (fold.cuh) does this for
 * regular patterns; here the transforms are whole ones.
 */
#ifndef MRLANG_COLUMNS_CUH
#define MRLANG_COLUMNS_CUH

#include "fold.cuh"
#include "made.cuh"

namespace mrlang_lines {

struct Columned {

	size_t n[3], coils;
	const cplx* src;
	cplx* dst;
	const float* weights;	/* of the frequencies, as the transform leaves them */
	size_t apart[3];
	bool adds;
	const float* scale;	/* a real image that all maps are multiplied by, or none */
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Bytes of a piece, which a thread holds three times. */
#ifndef MRLANG_COLUMNS_CACHE
#define MRLANG_COLUMNS_CACHE (1024 * 1024)
#endif

/* The maps of a piece: as they lie, or made into `room` a coil at a time. */
template <class Map>
struct PieceMaps {

	const Map& map;
	const size_t nx;
	size_t x0 = 0;

	static size_t room(size_t) { return 0; }
	PieceMaps(const Columned& f, const Map& m, size_t, cplx*) : map(m), nx(f.n[2]) {}
	void take(size_t, size_t from, size_t) { x0 = from; }
	const Map& maps(void) const { return map; }
	size_t row(size_t r) const { return r * nx + x0; }
};

struct MadeOf {

	Made from;
	Matrix by[3];
};

template <>
struct PieceMaps<MadeOf> {

	Maker maker;
	cplx* const made;

	static size_t room(size_t piece) { return piece; }
	PieceMaps(const Columned&, const MadeOf& m, size_t T, cplx* out) : maker(m.from, m.by, T), made(out) {}
	void take(size_t coil, size_t x0, size_t n) { maker.make(coil, x0, n, made); }
	Maps maps(void) const { return Maps{ made, 0 }; }
	size_t row(size_t r) const { return r * maker.T; }
};

/* Places along the readout in a piece. */
inline size_t columns_of(const Columned& f, size_t threads)
{
	const size_t row = sizeof(cplx) * f.n[0] * f.n[1];
	size_t T = 32;

	while ((T > 8) && ((T * row > MRLANG_COLUMNS_CACHE) || (4 * threads * T > f.n[2])))
		T /= 2;

	return T;
}

template <class Map>
void columned_piece(const Columned& f, PieceMaps<Map>& maps, size_t x0, size_t n, size_t T, cplx* room)
{
	const size_t rows = f.n[0] * f.n[1], nx = f.n[2];
	cplx *const in = room, *const tile = in + rows * T, *const out = tile + rows * T;
	const int64_t shape[3] = { (int64_t)f.n[0], (int64_t)f.n[1], (int64_t)T };
	const int64_t strides[3] = { (int64_t)(f.n[1] * T), (int64_t)T, 1 };

	/* What is beyond the last place stays zero. */
	memset((void*)room, 0, sizeof(cplx) * 3 * rows * T);

	for (size_t r = 0; r < rows; r++)
		memcpy((void*)(in + r * T), f.src + r * nx + x0, sizeof(cplx) * n);

	for (size_t r = 0; f.scale && (r < rows); r++)
		weighted(in + r * T, f.scale + r * nx + x0, 1, n);

	for (size_t coil = 0; coil < f.coils; coil++) {

		if (0 < coil)
			memset((void*)tile, 0, sizeof(cplx) * rows * T);

		maps.take(coil, x0, n);

		for (size_t r = 0; r < rows; r++)
			onto(tile + r * T, in + r * T, maps.maps(), coil, maps.row(r), n);

		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 1, 1., 1);
		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 1, 1., 1);

		for (size_t r = 0; r < rows; r++)
			weighted(tile + r * T, f.weights + r / f.n[1] * f.apart[0] + r % f.n[1] * f.apart[1] + x0 * f.apart[2], f.apart[2], n);

		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 0, 1., 1);
		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 0, 1. / (double)rows, 1);

		for (size_t r = 0; r < rows; r++)
			back_from(out + r * T, tile + r * T, maps.maps(), coil, maps.row(r), n);
	}

	for (size_t r = 0; r < rows; r++) {

		cplx* const to = f.dst + r * nx + x0;

		if (f.scale)
			weighted(out + r * T, f.scale + r * nx + x0, 1, n);

		if (!f.adds)
			memcpy((void*)to, out + r * T, sizeof(cplx) * n);
		else
			for (size_t x = 0; x < n; x++)
				put(to, x, cadd(at(to, x), at(out + r * T, x)));
	}
}

/* A piece is read before it is written, so the image may be written over. */
template <class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t nx = f.n[2], T = columns_of(f, (size_t)mrlang_max_threads());

	over_threads((nx + T - 1) / T, [&](size_t begin, size_t end) {

		const size_t piece = f.n[0] * f.n[1] * T;
		std::vector<cplx> room(3 * piece + PieceMaps<Map>::room(piece));
		PieceMaps<Map> maps(f, map, T, room.data() + 3 * piece);

		for (size_t at = begin; at < end; at++) {

			const size_t x0 = at * T;

			columned_piece(f, maps, x0, (nx - x0 < T) ? nx - x0 : T, T, room.data());
		}
	});

	return 0;
}

/* The maps' matrices once for all threads. */
inline int columned(const Columned& f, const Made& m)
{
	if ((0 == m.m[0]) || (0 == m.m[1]) || (0 == m.m[2]))
		return 1;

	return columned(f, MadeOf{ m, { Matrix(m.by[0], f.n[0], m.m[0]), Matrix(m.by[1], f.n[1], m.m[1]), Matrix(m.by[2], f.n[2], m.m[2]) } });
}

#else

/* On a card a coil at a time in three passes, for the five of a transform along
 * all axes: along the first axis what the maps make of the image, along the
 * second there, weights and back, and along the first again onto the image.  One
 * coil's volume lies between them. */
template <class Map>
struct ColumnsIn {

	const cplx* src;
	cplx* work;
	Map map;
	size_t coil;
	MRLANG_DEVICE cplx load(size_t g) const { return cmul(map(coil, g), src[g]); }
	MRLANG_DEVICE void store(size_t g, cplx v) const { work[g] = v; }
};

template <class Map>
struct ColumnsOut {

	const cplx* work;
	cplx* dst;
	Map map;
	size_t coil;
	bool adds;
	MRLANG_DEVICE cplx load(size_t g) const { return work[g]; }
	MRLANG_DEVICE void store(size_t g, cplx v) const
	{
		v = cmulc(v, map(coil, g));
		dst[g] = adds ? cadd(dst[g], v) : v;
	}
};

/* T lines along the second axis side by side: block b of row `by` of the first,
 * which its transform has left in its own order (`first`). */
MRLANG_DEVICE void columned_block(const Columned& f, cplx* work, Length first, Length l, const cplx* table, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P, Q = T + 1;
	const size_t nx = f.n[2], x0 = bx * T;
	cplx* tile = staged(smem, table, P, tid, nthreads);
	cplx* lines = work + by * P * nx + x0;

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);
		tile[(size_t)j * Q + c] = (x0 + c < nx) ? lines[j * nx + c] : czero();
	}

	MRLANG_SYNC();
	forward(tile, Q, T, l, smem, P, tid, nthreads);

	const float* row = f.weights + order(first, (unsigned)by) * f.apart[0] + x0 * f.apart[2];
	const float scale = 1.f / ((float)P * (float)first.P);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, e;
		split(k, T, &c, &e);

		if (x0 + c < nx)
			tile[(size_t)e * Q + c] = cscale(tile[(size_t)e * Q + c], scale * row[order(l, e) * f.apart[1] + c * f.apart[2]]);
	}

	MRLANG_SYNC();
	inverse(tile, Q, T, l, smem, P, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c < nx)
			lines[j * nx + c] = tile[(size_t)j * Q + c];
	}
}

#ifdef __CUDACC__

static __global__ void columned_kernel(Columned f, cplx* work, Length first, Length l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	columned_block(f, work, first, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

inline bool columned_middle(const Columned& f, cplx* work, Length first, Length l, unsigned T)
{
	static const unsigned most = most_threads(columned_kernel);
	const Blocks b = blocks_for(PASS_STRIDED, l.P, 1, f.n[2] * f.n[0], most);

	if (0 != b.lines)
		T = b.lines;

	dim3 grid((unsigned)((f.n[2] + T - 1) / T), (unsigned)f.n[0]);
	columned_kernel<<<grid, b.threads, shared_of(l.P, T), stream()>>>(f, work, first, l, twiddles(l.P), T);
	return cudaSuccess == cudaGetLastError();
}

template <class Op>
bool columned_outer(const Geom& m, Length l, const Op& op, bool fwd, unsigned)
{
	return pass(m, l, op, stream(), 1, fwd) && (cudaSuccess == cudaGetLastError());
}

#else

/* A block as one thread that has every place, or as many as a card has
 * (tests/lanes_on_host.h). */
#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

inline bool columned_middle(const Columned& f, cplx* work, Length first, Length l, unsigned T)
{
	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t by = 0; by < f.n[0]; by++)
		for (size_t bx = 0; bx < (f.n[2] + T - 1) / T; bx++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				columned_block(f, work, first, l, twiddles(l.P), T, smem.data(), bx, by, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(l.P * T, run);
		}

	return true;
}

template <class Op>
bool columned_outer(const Geom& m, Length l, const Op& op, bool fwd, unsigned T)
{
	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t bx = 0; bx < (m.nx + T - 1) / T; bx++) {

		const auto run = [&](unsigned tid, unsigned nthreads) {

			strided_block(m, l, twiddles(l.P), op, fwd, T, smem.data(), bx, 0, tid, nthreads);
		};

		MRLANG_FOLD_BLOCK(l.P * T, run);
	}

	return true;
}

#endif

/* 1: a length whose transform is not one of these, or the image is to be
 * written over, which the next coil still reads; nothing is written then. */
template <class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t rows = f.n[1] * f.n[2];
	Length z, y;

	if (f.scale || (f.src == f.dst) || !length_of((unsigned)f.n[0], &z) || !length_of((unsigned)f.n[1], &y))
		return 1;

	const unsigned over_z = tile_for(z.P, tune().strided), over_y = tile_for(y.P, tune().strided);

	if ((0 == over_z) || (0 == over_y) || (nullptr == twiddles(z.P)) || (nullptr == twiddles(y.P)))
		return 1;

	cplx* work = (cplx*)scratch(0, f.n[0] * rows * sizeof(cplx));

	if (nullptr == work)
		return 1;

	const Geom m = { rows, rows, 0, rows, 0, z.P, z.P, 0, 0, 0 };

	for (size_t coil = 0; coil < f.coils; coil++)
		if (!columned_outer(m, z, ColumnsIn<Map>{ f.src, work, map, coil }, true, over_z)
				|| !columned_middle(f, work, z, y, over_y)
				|| !columned_outer(m, z, ColumnsOut<Map>{ work, f.dst, map, coil, f.adds || (0 < coil) }, false, over_z))
			return 4;

	return 0;
}

#endif

} // namespace mrlang_lines

#endif
