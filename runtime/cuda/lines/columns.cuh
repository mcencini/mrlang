/* The normal operator of an encoding that is alike along the readout, a few places
 * of it at a time: all coils of these before the next ones.  What
 * `mri-emit-lines` writes for maps, a transform along the two outer axes, weights,
 * and the way back (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitColumns`).  With a
 * temporal basis the image is a volume a coefficient, and the weights are the upper
 * triangle of a matrix across them.
 *
 * On a processor no coil's image is an array anywhere: the image is read once and
 * written once, and the rest is in a core's cache.  `folded_piece` (fold.cuh) does this for
 * regular patterns; here the transforms are whole ones.
 */
#ifndef MRLANG_COLUMNS_CUH
#define MRLANG_COLUMNS_CUH

#include "fold.cuh"
#include "made.cuh"
#ifdef __CUDACC__
#include "turned.cuh"
#endif

namespace mrlang_lines MRLANG_LOCAL {

struct Columned {

	size_t n[3], coils;
	const cplx* src;
	cplx* dst;
	const float* weights;	/* of the frequencies, as the transform leaves them */
	size_t apart[3];
	size_t rank;		/* coefficients, with a matrix across them; else 0 */
	const float* matrix;	/* its real entries, or */
	const cplx* turned;	/* its complex ones */
	size_t entry;		/* from an entry of the matrix to the next */
	size_t between[2];	/* from a coefficient to the next: of src, of dst */
	bool adds;
	const float* scale;	/* a real image that all maps are multiplied by, or none */
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Bytes of a piece, which a thread holds three times, a coefficient. */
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

template <>
struct PieceMaps<MadeOf> {

	Maker maker;
	cplx* const made;

	static size_t room(size_t piece) { return piece; }
	PieceMaps(const Columned&, const MadeOf& m, size_t T, cplx* out) : maker(m.from, m.by, T), made(out) {}
	void take(size_t coil, size_t x0, size_t) { maker.make(coil, x0, made); }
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

inline void added(cplx* __restrict sum, const cplx* __restrict v, float w, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(sum, x, cadd(at(sum, x), cscale(at(v, x), w)));
}

inline void added(cplx* __restrict sum, const cplx* __restrict v, cplx w, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(sum, x, cadd(at(sum, x), cmul(at(v, x), w)));
}

inline float other_half(float w) { return w; }

inline cplx other_half(cplx w)
{
	w.y = -w.y;
	return w;
}

/* The matrix of one frequency on the coefficients of T places, `apart` from each other;
 * `sums` holds T places a coefficient. */
template <class W>
void across(cplx* line, size_t apart, const W* w, size_t entry, size_t R, size_t T, size_t n, cplx* sums)
{
	memset((void*)sums, 0, sizeof(cplx) * R * T);

	for (size_t j = 0; j < R; j++)
		for (size_t i = 0; i < R; i++) {

			const W by = (i <= j) ? w[(i + j * (j + 1) / 2) * entry] : other_half(w[(j + i * (i + 1) / 2) * entry]);

			added(sums + i * T, line + j * apart, by, n);
		}

	for (size_t i = 0; i < R; i++)
		memcpy((void*)(line + i * apart), sums + i * T, sizeof(cplx) * n);
}

/* What `columned_piece` works in, in entries. */
inline size_t columned_room(const Columned& f, size_t T)
{
	const size_t R = f.rank ? f.rank : 1;

	return 3 * R * f.n[0] * f.n[1] * T + f.rank * T;
}

template <class Map>
void columned_piece(const Columned& f, PieceMaps<Map>& maps, size_t x0, size_t n, size_t T, cplx* room)
{
	const size_t rows = f.n[0] * f.n[1], nx = f.n[2], R = f.rank ? f.rank : 1, one = rows * T;
	cplx *const in = room, *const tiles = in + R * one, *const out = tiles + R * one, *const sums = out + R * one;
	const int64_t shape[3] = { (int64_t)f.n[0], (int64_t)f.n[1], (int64_t)T };
	const int64_t strides[3] = { (int64_t)(f.n[1] * T), (int64_t)T, 1 };

	/* What is beyond the last place stays zero. */
	memset((void*)room, 0, sizeof(cplx) * 3 * R * one);

	for (size_t c = 0; c < R; c++)
		for (size_t r = 0; r < rows; r++)
			memcpy((void*)(in + c * one + r * T), f.src + c * f.between[0] + r * nx + x0, sizeof(cplx) * n);

	for (size_t c = 0; f.scale && (c < R); c++)
		for (size_t r = 0; r < rows; r++)
			weighted(in + c * one + r * T, f.scale + r * nx + x0, 1, n);

	for (size_t coil = 0; coil < f.coils; coil++) {

		if (0 < coil)
			memset((void*)tiles, 0, sizeof(cplx) * R * one);

		maps.take(coil, x0, n);

		for (size_t c = 0; c < R; c++) {

			cplx* const tile = tiles + c * one;

			for (size_t r = 0; r < rows; r++)
				onto(tile + r * T, in + c * one + r * T, maps.maps(), coil, maps.row(r), n);

			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 1, 1., 1);
			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 1, 1., 1);
		}

		for (size_t r = 0; r < rows; r++) {

			const size_t w = r / f.n[1] * f.apart[0] + r % f.n[1] * f.apart[1];

			if (nullptr != f.matrix)
				across(tiles + r * T, one, f.matrix + w, f.entry, R, T, n, sums);
			else if (nullptr != f.turned)
				across(tiles + r * T, one, f.turned + w, f.entry, R, T, n, sums);
			else
				weighted(tiles + r * T, f.weights + w + x0 * f.apart[2], f.apart[2], n);
		}

		for (size_t c = 0; c < R; c++) {

			cplx* const tile = tiles + c * one;

			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 0, 1., 1);
			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 0, 1. / (double)rows, 1);

			for (size_t r = 0; r < rows; r++)
				back_from(out + c * one + r * T, tile + r * T, maps.maps(), coil, maps.row(r), n);
		}
	}

	for (size_t c = 0; c < R; c++)
		for (size_t r = 0; r < rows; r++) {

			cplx* const to = f.dst + c * f.between[1] + r * nx + x0;
			cplx* const from = out + c * one + r * T;

			if (f.scale)
				weighted(from, f.scale + r * nx + x0, 1, n);

			if (!f.adds)
				memcpy((void*)to, from, sizeof(cplx) * n);
			else
				for (size_t x = 0; x < n; x++)
					put(to, x, cadd(at(to, x), at(from, x)));
		}
}

/* A piece is read before it is written, so the image may be written over. */
template <class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t nx = f.n[2], T = columns_of(f, (size_t)mrlang_max_threads());

	over_threads((nx + T - 1) / T, [&](size_t begin, size_t end) {

		const size_t mine = columned_room(f, T);
		std::vector<cplx> room(mine + PieceMaps<Map>::room(f.n[0] * f.n[1] * T));
		PieceMaps<Map> maps(f, map, T, room.data() + mine);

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

	Columned scaled = f;

	scaled.scale = m.scale;
	return columned(scaled, MadeOf(m, f.n));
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
template <class L>
MRLANG_DEVICE void columned_block(const Columned& f, cplx* work, Length first, L l, const cplx* table, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const size_t nx = f.n[2], x0 = bx * T;
	cplx* tile = staged(smem, table, l, tid, nthreads);
	cplx* lines = work + by * P * nx + x0;

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);
		tile[(size_t)j * Q + c] = (x0 + c < nx) ? lines[j * nx + c] : czero();
	}

	MRLANG_SYNC();
	forward(tile, Q, T, l, turns, P, tid, nthreads);

	const float* row = f.weights + order(first, (unsigned)by) * f.apart[0] + x0 * f.apart[2];
	const float scale = 1.f / ((float)P * (float)first.P);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, e;
		split(k, T, &c, &e);

		if (x0 + c < nx)
			tile[(size_t)e * Q + c] = cscale(tile[(size_t)e * Q + c], scale * row[order(l, e) * f.apart[1] + c * f.apart[2]]);
	}

	MRLANG_SYNC();
	inverse(tile, Q, T, l, turns, P, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c < nx)
			lines[j * nx + c] = tile[(size_t)j * Q + c];
	}
}

/* The entries of the matrix at one frequency on its R coefficients. */
template <unsigned R, class W>
MRLANG_DEVICE void across(cplx* v, const W* w, size_t entry, float scale)
{
	cplx o[R];

	MRLANG_UNROLL
	for (unsigned c = 0; c < R; c++)
		o[c] = czero();

	MRLANG_UNROLL
	for (unsigned hi = 0; hi < R; hi++)
		MRLANG_UNROLL
		for (unsigned lo = 0; lo <= hi; lo++) {

			const W m = w[(lo + hi * (hi + 1) / 2) * entry];

			if constexpr (std::is_same<W, cplx>::value) {

				o[lo] = cadd(o[lo], cmul(v[hi], m));

				if (lo != hi)
					o[hi] = cadd(o[hi], cmulc(v[lo], m));
			} else {

				o[lo] = cadd(o[lo], cscale(v[hi], m));

				if (lo != hi)
					o[hi] = cadd(o[hi], cscale(v[lo], m));
			}
		}

	MRLANG_UNROLL
	for (unsigned c = 0; c < R; c++)
		v[c] = cscale(o[c], scale);
}

/* A pass with the lines of R coefficients at T places side by side in one tile: what
 * they share, a map or the matrix, is then read once for all of them. */
struct Across {

	size_t nx, S, O;	/* places in a row, from an element of a line to the next, from a row */
	Length l;
	const cplx* table;
	unsigned T;
};

/* The maps on the image, onto the volumes that the coil has between the passes. */
template <class Map>
struct AcrossIn {

	static constexpr bool FORWARD = true, INVERSE = false;
	const cplx* src;
	size_t between;
	cplx* work;
	size_t apart;
	Map map;
	size_t coil;

	template <unsigned R>
	MRLANG_DEVICE void load(size_t g, cplx* v) const
	{
		const cplx m = map(coil, g);

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			v[c] = cmul(m, src[c * between + g]);
	}

	template <unsigned R>
	MRLANG_DEVICE void store(size_t g, const cplx* v) const
	{
		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			work[c * apart + g] = v[c];
	}
};

template <class W>
struct AcrossMiddle {

	static constexpr bool FORWARD = true, INVERSE = true;
	const W* matrix;
	size_t rows, places, entry;	/* of the matrix: from a frequency to the next, of either axis */
	Length first, l;
	cplx* work;
	size_t apart;

	template <unsigned R>
	MRLANG_DEVICE void load(size_t g, cplx* v) const
	{
		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			v[c] = work[c * apart + g];
	}

	template <unsigned R>
	MRLANG_DEVICE void mix(size_t by, unsigned e, cplx* v) const
	{
		across<R>(v, matrix + order(first, (unsigned)by) * rows + order(l, e) * places, entry, 1.f / ((float)l.P * (float)first.P));
	}

	template <unsigned R>
	MRLANG_DEVICE void store(size_t g, const cplx* v) const
	{
		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			work[c * apart + g] = v[c];
	}
};

template <class Map>
struct AcrossOut {

	static constexpr bool FORWARD = false, INVERSE = true;
	const cplx* work;
	size_t apart;
	cplx* dst;
	size_t between;
	Map map;
	size_t coil;
	bool adds;

	template <unsigned R>
	MRLANG_DEVICE void load(size_t g, cplx* v) const
	{
		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			v[c] = work[c * apart + g];
	}

	template <unsigned R>
	MRLANG_DEVICE void store(size_t g, const cplx* v) const
	{
		const cplx m = map(coil, g);

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++) {

			const cplx o = cmulc(v[c], m);

			dst[c * between + g] = adds ? cadd(dst[c * between + g], o) : o;
		}
	}
};

/* How such a tile lies.  A warp has a few places of eight neighbours along the lines, for
 * one coefficient at a time: with a multiple of eight lines these would share a bank. */
MRLANG_BOTH unsigned across_pitch(unsigned R, unsigned T)
{
	return (0 == R * T % 8) ? (R + 1) * T : R * T;
}

template <unsigned R, class Op>
MRLANG_DEVICE void across_block(const Across& a, const Op& op, cplx* smem, size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Length l = a.l;
	const unsigned P = l.P, T = a.T;
	const Row Q(across_pitch(R, T));
	const Roots turns{ smem };
	const size_t x0 = bx * T, start = by * a.O + x0;
	cplx* const tile = staged(smem, a.table, l, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, j;
		split(k, T, &x, &j);

		cplx v[R];
		cplx* const at = tile + (size_t)j * Q + x;

		if (x0 + x < a.nx)
			op.template load<R>(start + j * a.S + x, v);
		else
			MRLANG_UNROLL
			for (unsigned c = 0; c < R; c++)
				v[c] = czero();

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			at[c * T] = v[c];
	}

	MRLANG_SYNC();

	if constexpr (Op::FORWARD)
		forward(tile, Q, R * T, l, turns, P, tid, nthreads);

	if constexpr (Op::FORWARD && Op::INVERSE) {

		for (unsigned k = tid; k < P * T; k += nthreads) {

			unsigned x, e;
			split(k, T, &x, &e);

			cplx v[R];
			cplx* const at = tile + (size_t)e * Q + x;

			MRLANG_UNROLL
			for (unsigned c = 0; c < R; c++)
				v[c] = at[c * T];

			op.template mix<R>(by, e, v);

			MRLANG_UNROLL
			for (unsigned c = 0; c < R; c++)
				at[c * T] = v[c];
		}

		MRLANG_SYNC();
	}

	if constexpr (Op::INVERSE)
		inverse(tile, Q, R * T, l, turns, P, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, j;
		split(k, T, &x, &j);

		cplx v[R];
		const cplx* const at = tile + (size_t)j * Q + x;

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			v[c] = at[c * T];

		if (x0 + x < a.nx)
			op.template store<R>(start + j * a.S + x, v);
	}
}

/* Coefficients from which on a card keeps its five passes. */
#define MRLANG_COLUMNS_MOST 8

/* `run` with the number of coefficients known to the compiler. */
template <class Run>
bool by_rank(size_t rank, const Run& run)
{
	switch (rank) {
	case 1: return run(std::integral_constant<unsigned, 1>());
	case 2: return run(std::integral_constant<unsigned, 2>());
	case 3: return run(std::integral_constant<unsigned, 3>());
	case 4: return run(std::integral_constant<unsigned, 4>());
	case 5: return run(std::integral_constant<unsigned, 5>());
	case 6: return run(std::integral_constant<unsigned, 6>());
	case 7: return run(std::integral_constant<unsigned, 7>());
	case 8: return run(std::integral_constant<unsigned, 8>());
	default: return false;
	}
}

/* Places that a block has of every coefficient: as many as its shared
 * memory holds, up to 8; 0 where not even two fit. */
inline unsigned columned_places(unsigned P, size_t rank)
{
	unsigned T = 8;

	while ((T > 1) && (shared_of(P, across_pitch((unsigned)rank, T)) > MRLANG_LINES_SHARED))
		T /= 2;

	return (T > 1) ? T : 0;
}

#ifdef __CUDACC__

/* Without the other kernels' limit of registers: with 64 and 96 for 124 the normal of
 * a shot of random lines took 14.2 ms for 13.1 on an A40. */
template <class L>
__global__ void columned_kernel(Columned f, cplx* work, Length first, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	columned_block(f, work, first, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

inline bool columned_middle(const Columned& f, cplx* work, Length first, Length l, unsigned T)
{
	static const Room room = room_of(columned_kernel<Length>);
	const Launch b(MRLANG_WHO, { l.P, f.n[2], f.n[0] }, PASS_STRIDED, l.P, 1, f.n[2] * f.n[0], room, stream());

	if (0 != b.lines)
		T = b.lines;

	dim3 grid((unsigned)((f.n[2] + T - 1) / T), (unsigned)f.n[0]);
	columned_kernel<Length><<<grid, b.threads, shared_of(l.P, T), stream()>>>(f, work, first, l, twiddles(l.P), T);
	return cudaSuccess == cudaGetLastError();
}

template <unsigned R, class Op>
__global__ void across_kernel(Across a, Op op)
{
	extern __shared__ __align__(16) unsigned char smem[];
	across_block<R>(a, op, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Op>
bool across_pass(size_t rank, size_t rows, const Across& a, const Op& op)
{
	return by_rank(rank, [&](auto count) {

		constexpr unsigned R = decltype(count)::value;
		static const Room room = room_of(across_kernel<R, Op>);
		const unsigned threads = std::min(threads_for(a.l.P), room.most);
		const dim3 grid((unsigned)((a.nx + a.T - 1) / a.T), (unsigned)rows);

		across_kernel<R, Op><<<grid, threads, shared_of(a.l.P, across_pitch(R, a.T)), stream()>>>(a, op);
		return cudaSuccess == cudaGetLastError();
	});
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
bool across_pass(size_t rank, size_t rows, const Across& a, const Op& op)
{
	std::vector<cplx> smem(shared_of(a.l.P, across_pitch((unsigned)rank, a.T)) / sizeof(cplx));

	return by_rank(rank, [&](auto count) {

		constexpr unsigned R = decltype(count)::value;

		for (size_t by = 0; by < rows; by++)
			for (size_t bx = 0; bx < (a.nx + a.T - 1) / a.T; bx++) {

				const auto run = [&](unsigned tid, unsigned nthreads) {

					across_block<R>(a, op, smem.data(), bx, by, tid, nthreads);
				};

				MRLANG_FOLD_BLOCK(a.l.P * a.T, run);
			}

		return true;
	});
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

#if defined(__CUDACC__) && defined(MRLANG_LINES_MANY)

/* A few places of the readout in front of their planes, as plane.cuh takes them: the
 * image, the answer and the maps in arrays of their own, the weights where they lie. */
template <class Map>
struct Ahead {

	struct Run {

		const cplx* src;
		cplx* dst;
		const float* weights;
		Map map;
		size_t at;		/* of the maps, in entries */
		float scale;
	};

	struct In {

		Run r;

		MRLANG_DEVICE cplx load(size_t g) const { return cmul(r.map(0, r.at + g), r.src[g]); }
	};

	struct Mid {

		Run r;

		MRLANG_DEVICE cplx mid(size_t g, cplx v) const { return cscale(v, r.scale * r.weights[g]); }
	};

	struct Out {

		Run r;

		MRLANG_DEVICE Last last() const { return Last{ nullptr, nullptr, 0.f, 1 }; }
		MRLANG_DEVICE cplx part(size_t g, cplx v, unsigned, unsigned, unsigned) const { return cmulc(v, r.map(0, r.at + g)); }

		MRLANG_DEVICE double whole(size_t g, cplx v) const
		{
			r.dst[g] = v;
			return 0.;
		}
	};

	Run a;
	unsigned places;
	size_t flat;		/* entries of a plane */

	static constexpr bool rows = false;

	MRLANG_DEVICE Run at(size_t i) const
	{
		const unsigned place = (unsigned)i % places;
		Run r = a;

		r.src += place * flat;
		r.dst += place * flat;
		r.at = i * flat;
		return r;
	}

	MRLANG_DEVICE static In in(const Run& r) { return In{ r }; }
	MRLANG_DEVICE static Mid mid(const Run& r) { return Mid{ r }; }
	MRLANG_DEVICE static Out out(const Run& r) { return Out{ r }; }
};

/* What a slice kernel wants of the maps: an array of entries of so many bytes. */
inline uint32_t* entries_of(const PairMaps& m) { return (uint32_t*)m.w; }
inline cplx* entries_of(const Maps& m) { return (cplx*)m.w; }
inline size_t entries_apart(const PairMaps& m) { return m.apart / 2; }
inline size_t entries_apart(const Maps& m) { return m.apart; }
inline PairMaps maps_at(const PairMaps&, void* w) { return PairMaps{ (const __nv_bfloat16*)w, 0 }; }
inline Maps maps_at(const Maps&, void* w) { return Maps{ (const cplx*)w, 0 }; }

/* The product a few places at a time: brought in front of their planes, taken through the
 * card's cache (plane.cuh), and brought back.  Read where they lie, across memory, they
 * took 31 ms and more for the 19 of the passes below (A40, 8 coils, 256^3).  Never more memory
 * than those passes hold, but for a few places.  false: not for this, and nothing
 * was written. */
template <class Map>
bool columned_ahead(const Columned& f, const Map& map, Length z, Length y)
{
	const size_t flat = f.n[0] * f.n[1], nx = f.n[2];
	const mrlang::planes::Slices all{ f.n[0], f.n[1], z.P, y.P, 1, nx };
	const auto way = mrlang::planes::best(all, processors(), [](size_t room) { return (int)(mrlang::planes::ROOM / room); });

	if (!way || !planes_wanted() || f.adds || (0 != f.apart[2]) || ((1 < f.n[0]) && (f.apart[0] != f.apart[1] * f.n[1])) || (1 != f.apart[1]))
		return false;

	/* As many rounds of slices as one coil's volume has room for. */
	const size_t each = (f.coils * Map::bytes + 2 * sizeof(cplx)) * flat;
	const size_t rounds = std::max<size_t>(1, nx * flat * sizeof(cplx) / each / way.slices);
	const size_t size = std::min(nx, rounds * way.slices);

	cplx* const src = (cplx*)scratch(1, size * each);

	if (nullptr == src)
		return false;

	cplx* const dst = src + size * flat;
	auto* const maps = (decltype(entries_of(map)))(dst + size * flat);
	const int64_t from[4] = { (int64_t)entries_apart(map), 1, (int64_t)(f.n[1] * nx), (int64_t)nx };

	const int64_t shape[4] = { (int64_t)f.coils, (int64_t)size, (int64_t)f.n[0], (int64_t)f.n[1] };
	const int64_t one[4] = { 1, shape[1], shape[2], shape[3] };
	const int64_t into[4] = { (int64_t)(size * flat), (int64_t)flat, (int64_t)f.n[1], 1 };

	for (size_t start = 0; start < nx; start += size) {

		const size_t x = std::min(start, nx - size);	/* the last ones begin earlier */

		if (!mrlang_turned::turned(entries_of(map) + x, from, maps, into, shape, stream())
				|| !mrlang_turned::turned(f.src + x, from, src, into, one, stream()))
			return false;

		const Ahead<Map> m{ { src, dst, f.weights, maps_at(map, maps), 0, 1.f / ((float)z.P * (float)y.P) }, (unsigned)size, flat };

		if (!pass_planes_cached(m, m, f.n[0], f.n[1], z, y, 0, 1, size, f.coils, stream()))
			return false;

		if (!mrlang_turned::turned(dst, into, f.dst + x, from, one, stream()))
			return false;
	}

	return true;
}

#endif

/* Three passes a coil with a matrix across the coefficients, of each of which one
 * coil's volume lies between them. */
template <class W, class Map>
int columned_across(const Columned& f, const W* matrix, const Map& map, Length z, Length y)
{
	const size_t rows = f.n[1] * f.n[2], volume = f.n[0] * rows;
	const Across outer = { rows, rows, 0, z, twiddles(z.P), columned_places(z.P, f.rank) };
	const Across inner = { f.n[2], f.n[2], rows, y, twiddles(y.P), columned_places(y.P, f.rank) };

	if ((MRLANG_COLUMNS_MOST < f.rank) || (0 == outer.T) || (0 == inner.T) || (nullptr == outer.table) || (nullptr == inner.table))
		return 1;

	cplx* work = (cplx*)scratch(0, f.rank * volume * sizeof(cplx));

	if (nullptr == work)
		return 1;

	for (size_t coil = 0; coil < f.coils; coil++) {

		const AcrossIn<Map> in = { f.src, f.between[0], work, volume, map, coil };
		const AcrossMiddle<W> middle = { matrix, f.apart[0], f.apart[1], f.entry, z, y, work, volume };
		const AcrossOut<Map> out = { work, volume, f.dst, f.between[1], map, coil, f.adds || (0 < coil) };

		if (!across_pass(f.rank, 1, outer, in) || !across_pass(f.rank, f.n[0], inner, middle) || !across_pass(f.rank, 1, outer, out))
			return 4;
	}

	return 0;
}

/* 1: a length whose transform is not one of these, too many coefficients, or the
 * image is to be written over, which the next coil still reads; nothing is written
 * then. */
template <class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t rows = f.n[1] * f.n[2];
	Length z, y;

	if (f.scale || (f.src == f.dst) || !length_of((unsigned)f.n[0], &z) || !length_of((unsigned)f.n[1], &y))
		return 1;

	if (0 != f.rank)
		return f.matrix ? columned_across(f, f.matrix, map, z, y) : columned_across(f, f.turned, map, z, y);

	const unsigned over_z = tile_for(z.P, tune().strided), over_y = tile_for(y.P, tune().strided);

	if ((0 == over_z) || (0 == over_y) || (nullptr == twiddles(z.P)) || (nullptr == twiddles(y.P)))
		return 1;

#if defined(__CUDACC__) && defined(MRLANG_LINES_MANY)
	if constexpr (std::is_same<Map, Maps>::value || std::is_same<Map, PairMaps>::value)
		if (columned_ahead(f, map, z, y))
			return 0;

#endif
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
