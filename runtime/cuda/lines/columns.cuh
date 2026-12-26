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

#include "across.cuh"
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
	Descent down;		/* a solver's step in the last store, or none */
	Last last;		/* or its sum */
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

/* A piece is read before it is written, so the image may be written over.  `W`: the
 * entries of the matrix across coefficients, void without one. */
template <class W, bool ROUNDED = false, class Map>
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
template <class W>
int columned(const Columned& f, const Made& m)
{
	if ((0 == m.m[0]) || (0 == m.m[1]) || (0 == m.m[2]))
		return 1;

	Columned scaled = f;

	scaled.scale = m.scale;
	return columned<W>(scaled, MadeOf(m, f.n));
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

/* `columned_block` with a matrix across coefficients: the lines of all of them at T places
 * lie side by side in one tile.  The passes around it go a coefficient at a time: four
 * places of four coefficients there took 13.5 and 35.2 ms for 11.0 and 15.3 on an A40
 * (192^3, 8 coils), though the maps were read once for all. */
template <class W>
struct Across {

	const Columned f;
	const W* matrix;
	cplx* work;		/* a coil's volume of each coefficient, one behind the other */
	Length first, l;
	const cplx* table;
	unsigned T;
	size_t coils;		/* whose volumes lie one behind the other */
	MRLANG_DEVICE size_t held() const { return f.rank * f.n[0] * f.n[1] * f.n[2]; }
};

template <unsigned R, class W>
MRLANG_DEVICE void across_block(const Across<W>& a, cplx* smem, size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Length l = a.l;
	const unsigned P = l.P, T = a.T;
	const Row Q(across_pitch(R, T));
	const Roots turns{ smem };
	const size_t nx = a.f.n[2], x0 = bx * T, apart = a.f.n[0] * P * nx;
	cplx* const tile = staged(smem, a.table, l, tid, nthreads);
	cplx* const lines = a.work + by * P * nx + x0;

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, j;
		split(k, T, &x, &j);

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			tile[(size_t)j * Q + c * T + x] = (x0 + x < nx) ? lines[c * apart + j * nx + x] : czero();
	}

	MRLANG_SYNC();
	forward(tile, Q, R * T, l, turns, P, tid, nthreads);

	const W* const row = a.matrix + order(a.first, (unsigned)by) * a.f.apart[0];
	const float scale = 1.f / ((float)P * (float)a.first.P);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, e;
		split(k, T, &x, &e);

		cplx v[R];
		cplx* const at = tile + (size_t)e * Q + x;

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			v[c] = at[c * T];

		across<R>(v, row + order(l, e) * a.f.apart[1], a.f.entry, scale);

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			at[c * T] = v[c];
	}

	MRLANG_SYNC();
	inverse(tile, Q, R * T, l, turns, P, tid, nthreads);

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned x, j;
		split(k, T, &x, &j);

		if (x0 + x >= nx)
			continue;

		MRLANG_UNROLL
		for (unsigned c = 0; c < R; c++)
			lines[c * apart + j * nx + x] = tile[(size_t)j * Q + c * T + x];
	}
}

#ifdef __CUDACC__

/* Without the other kernels' limit of registers: with 64 and 96 for 124 the normal of
 * a shot of random lines took 14.2 ms for 13.1 on an A40. */
template <class L>
__global__ void columned_kernel(Columned f, cplx* work, Length first, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	work += blockIdx.z * (f.n[0] * f.n[1] * f.n[2]);
	columned_block(f, work, first, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

inline bool columned_middle(const Columned& f, cplx* work, Length first, Length l, unsigned T, size_t coils = 1)
{
	static const Room room = room_of(columned_kernel<Length>);
	const Launch b(MRLANG_WHO, { l.P, f.n[2], f.n[0] }, PASS_STRIDED, l.P, 1, f.n[2] * f.n[0] * coils, room, stream());

	if (0 != b.lines)
		T = b.lines;

	dim3 grid((unsigned)((f.n[2] + T - 1) / T), (unsigned)f.n[0], (unsigned)coils);
	columned_kernel<Length><<<grid, b.threads, shared_of(l.P, T), stream()>>>(f, work, first, l, twiddles(l.P), T);
	return cudaSuccess == cudaGetLastError();
}

template <unsigned R, class W>
__global__ void across_kernel(Across<W> a)
{
	extern __shared__ __align__(16) unsigned char smem[];
	a.work += blockIdx.z * a.held();
	across_block<R>(a, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* For one number of coefficients: a function of its own for the parts of a unit. */
template <unsigned R, class W>
bool launch_across(const Across<W>& a)
{
	static const Room room = room_of(across_kernel<R, W>);
	/* A40, 8 coils, ms of these launches with 64, 128 and 256: 192^3 9.9, 7.8, 6.6;
	 * 256^3, 4 coils, 12.1, 9.1, 7.8. */
	const unsigned threads = std::min((0 != tune().threads) ? tune().threads : 256u, room.most);
	const dim3 grid((unsigned)((a.f.n[2] + a.T - 1) / a.T), (unsigned)a.f.n[0], (unsigned)a.coils);

	across_kernel<R, W><<<grid, threads, shared_of(a.l.P, across_pitch(R, a.T)), stream()>>>(a);
	return cudaSuccess == cudaGetLastError();
}

template <class W>
bool across_pass(const Across<W>& a)
{
	return by_rank(a.f.rank, [&](auto count) { return launch_across<decltype(count)::value, W>(a); });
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

inline bool columned_middle(const Columned& f, cplx* work, Length first, Length l, unsigned T, size_t coils = 1)
{
	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t i = 0; i < f.n[0] * coils; i++)
		for (size_t bx = 0; bx < (f.n[2] + T - 1) / T; bx++) {

			const size_t by = i % f.n[0];
			cplx* const own = work + i / f.n[0] * f.n[0] * f.n[1] * f.n[2];
			const auto run = [&](unsigned tid, unsigned nthreads) {

				columned_block(f, own, first, l, twiddles(l.P), T, smem.data(), bx, by, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(l.P * T, run);
		}

	return true;
}

template <class W>
bool across_pass(const Across<W>& a)
{
	std::vector<cplx> smem(shared_of(a.l.P, across_pitch((unsigned)a.f.rank, a.T)) / sizeof(cplx));

	return by_rank(a.f.rank, [&](auto count) {

		constexpr unsigned R = decltype(count)::value;
		Across<W> own = a;

		for (size_t i = 0; i < a.f.n[0] * a.coils; i++)
			for (size_t bx = 0; bx < (a.f.n[2] + a.T - 1) / a.T; bx++) {

				const size_t by = i % a.f.n[0];

				own.work = a.work + i / a.f.n[0] * a.held();

				const auto run = [&](unsigned tid, unsigned nthreads) {

					across_block<R>(own, smem.data(), bx, by, tid, nthreads);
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

} // namespace mrlang_lines

#include "strips.cuh"

namespace mrlang_lines MRLANG_LOCAL {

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

		static constexpr bool HOLDS = true;

		MRLANG_DEVICE cplx image(size_t g) const { return r.src[g]; }
		MRLANG_DEVICE cplx load_held(cplx v, size_t g, unsigned, unsigned, unsigned) const { return cmul(r.map(0, r.at + g), v); }

		MRLANG_DEVICE cplx load_kept(cplx v, size_t g, unsigned, unsigned, unsigned, cplx* slot) const
		{
			const cplx map = r.map(0, r.at + g);

			*slot = map;
			return cmul(map, v);
		}
	};

	struct Mid {

		Run r;

		MRLANG_DEVICE cplx mid(size_t g, cplx v) const { return cscale(v, r.scale * r.weights[g]); }
	};

	struct Out {

		Run r;

		MRLANG_DEVICE Last last() const { return Last{}; }
		MRLANG_DEVICE cplx part(size_t g, cplx v, unsigned, unsigned, unsigned) const { return cmulc(v, r.map(0, r.at + g)); }
		MRLANG_DEVICE cplx part_kept(size_t, cplx v, unsigned, unsigned, unsigned, const cplx* slot) const { return cmulc(v, *slot); }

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

/* A complex number in 32 bits, for the maps of a few places: eight bits of exponent, that
 * of the larger part, and twelve of either part with its sign.  Off by 1/2048 of the larger
 * part at most, whatever the maps' scale; half precision leaves its range, and bfloat16
 * has eight bits. */
MRLANG_DEVICE uint32_t packed(cplx v)
{
	const float most = fmaxf(fabsf(v.x), fabsf(v.y));
	const uint32_t e = __float_as_uint(most) >> 23;

	if ((e < 24) || (e > 250))
		return 0;	/* below 1e-31, or no number of a map */

	const float up = __uint_as_float((264 - e) << 23);	/* the larger to 2^10 up to 2^11 */
	const int re = min(2047, __float2int_rn(v.x * up)), im = min(2047, __float2int_rn(v.y * up));

	return (e << 24) | (((uint32_t)re & 0xfff) << 12) | ((uint32_t)im & 0xfff);
}

MRLANG_DEVICE cplx unpacked(uint32_t w)
{
	const float down = __uint_as_float(((w >> 24) - 10) << 23);

	return (0 == w) ? cplx{ 0.f, 0.f } : cplx{ down * (float)((int32_t)(w << 8) >> 20), down * (float)((int32_t)(w << 20) >> 20) };
}

struct PackedMaps {

	const uint32_t* w;
	size_t apart;
	enum { bytes = 4 };
	MRLANG_DEVICE cplx operator()(size_t c, size_t g) const { return unpacked(w[c * apart + g]); }
};

struct Packing {

	MRLANG_DEVICE uint32_t operator()(cplx v) const { return packed(v); }
};

/* What a slice kernel wants of the maps: an array of entries of so many bytes. */
inline uint32_t* entries_of(const PairMaps& m) { return (uint32_t*)m.w; }
inline cplx* entries_of(const Maps& m) { return (cplx*)m.w; }
inline size_t entries_apart(const PairMaps& m) { return m.apart / 2; }
inline size_t entries_apart(const Maps& m) { return m.apart; }
inline PairMaps maps_at(const PairMaps&, void* w) { return PairMaps{ (const __nv_bfloat16*)w, 0 }; }
inline Maps maps_at(const Maps&, void* w) { return Maps{ (const cplx*)w, 0 }; }
inline uint32_t* entries_of(const PackedMaps& m) { return (uint32_t*)m.w; }
inline PackedMaps maps_at(const PackedMaps&, void* w) { return PackedMaps{ (const uint32_t*)w, 0 }; }

/* The product a few places at a time: brought in front of their planes, taken through the
 * card's cache (plane.cuh), and brought back.  Read where they lie, across memory, they
 * took 31 ms and more for the 19 of the passes below (A40, 8 coils, 256^3).  Never more memory
 * than those passes hold, but for a few places.  1: not for this, and nothing
 * was written; 4: a launch was refused, or MRLANG_HALFWAY.
 *
 * `Few`: how the maps of these places are kept.  Turning them is most of what is moved,
 * so entries of 8 bytes may be packed into 4 on the way: 2.2e-4 of the product, and an A40
 * takes 15.8 ms for 18.3 (8 coils, 256^3) and 5.7 for 7.0 (192^3).  Only a solver with a
 * prior asks for that (_layout.rounded).
 *
 * A solver's step or sum goes into the way back.  The step writes the image there: the places are
 * problems of their own, and none is read again but by the last ones, whose answers to
 * those are left out. */
template <class Few, class As, class Map>
int columned_ahead(const Columned& f, const Map& map, Length z, Length y)
{
	const size_t flat = f.n[0] * f.n[1], nx = f.n[2];
	const mrlang::planes::Slices all{ f.n[0], f.n[1], z.P, y.P, 1, nx };
	const auto way = mrlang::planes::best(all, processors(), [](size_t room) { return (int)(mrlang::planes::ROOM / room); });

	if (!way || !planes_wanted() || !launches_together() || f.adds || (0 != f.apart[2]) || ((1 < f.n[0]) && (f.apart[0] != f.apart[1] * f.n[1])) || (1 != f.apart[1]))
		return 1;

	if (!planes_asked() && !mrlang::planes::pays(all, way, f.coils, Few::bytes))
		return false;

	const size_t each = f.coils * Few::bytes + 2 * sizeof(cplx);
	const size_t size = mrlang::planes::ahead(nx, way.slices, each);

	cplx* const src = (cplx*)scratch(1, size * each * flat);

	if (nullptr == src)
		return 1;

	cplx* const dst = src + size * flat;
	auto* const maps = (decltype(entries_of(Few())))(dst + size * flat);
	const int64_t from[4] = { (int64_t)entries_apart(map), 1, (int64_t)(f.n[1] * nx), (int64_t)nx };

	const int64_t shape[4] = { (int64_t)f.coils, (int64_t)size, (int64_t)f.n[0], (int64_t)f.n[1] };
	const int64_t one[4] = { 1, shape[1], shape[2], shape[3] };
	const int64_t into[4] = { (int64_t)(size * flat), (int64_t)flat, (int64_t)f.n[1], 1 };
	Ends* const step = descent_for(f.src, flat * nx);
	Ends* const ends = (nullptr != step) ? step : ends_for(flat * nx);
	const Descent down = descent_of(step);
	const Last last = last_of((nullptr == step) ? ends : nullptr, true, 0);
	const auto refused = [&](size_t start) { return ((nullptr != step) && (0 < start)) ? MRLANG_HALFWAY : 4; };

	for (size_t start = 0; start < nx; start += size) {

		const size_t x = std::min(start, nx - size);	/* the last ones begin earlier */

		if (!mrlang_turned::turned(entries_of(map) + x, from, maps, into, shape, stream(), As())
				|| !mrlang_turned::turned(f.src + x, from, src, into, one, stream()))
			return refused(start);

		const Ahead<Few> m{ { src, dst, f.weights, maps_at(Few(), maps), 0, 1.f / ((float)z.P * (float)y.P) }, (unsigned)size, flat };

		if (!pass_planes_cached(m, m, f.n[0], f.n[1], z, y, 0, 1, size, f.coils, stream()))
			return refused(start);

		if (nullptr != ends) {

			const mrlang_turned::Same same;
			const size_t known = start - x;
			const int64_t fresh[4] = { 1, (int64_t)(size - known), one[2], one[3] };
			const cplx* const made = dst + known * flat;

			if (!((nullptr != step) ? mrlang_turned::turned(made, into, down.z + start, from, fresh, stream(), same, down)
						: mrlang_turned::turned(made, into, f.dst + start, from, fresh, stream(), same, Summed{ f.dst, last })))
				return refused(start);

		} else if (!mrlang_turned::turned(dst, into, f.dst + x, from, one, stream())) {

			return 4;
		}
	}

	if (nullptr != ends)
		ends->done = 1;

	return 0;
}

#endif

/* Whether all coils of a few places go together (strips.cuh): with a basis, where a call has
 * more than one.  MRLANG_STRIPS: 0 never, 1 always, for comparisons. */
inline bool strips_wanted(bool chosen)
{
	const char* asked = getenv("MRLANG_STRIPS");

	return (nullptr == asked) ? chosen : ('0' != asked[0]);
}

/* The second axis of so many coils' volumes there, the weights or the matrix, and back. */
template <class W>
bool columned_between(const Columned& f, cplx* work, Length z, Length y, unsigned T, size_t coils)
{
	if constexpr (std::is_void<W>::value)
		return columned_middle(f, work, z, y, T, coils);
	else if constexpr (std::is_same<W, float>::value)
		return across_pass(Across<W>{ f, f.matrix, work, z, y, twiddles(y.P), T, coils });
	else
		return across_pass(Across<W>{ f, f.turned, work, z, y, twiddles(y.P), T, coils });
}

/* Maps kept as k-space kernels, made in the blocks (`Strung`): 1 also where a block does not
 * hold what makes them. */
template <class W>
int columned(const Columned& f, const Made& m)
{
	Columned scaled = f;
	Length z, y;

	scaled.scale = m.scale;

	for (int a = 0; a < 3; a++)
		if ((m.m[a] < 2) || (m.m[a] > f.n[a]))
			return 1;

	if ((MRLANG_COLUMNS_MOST < f.rank) || (f.src == f.dst) || !length_of((unsigned)f.n[0], &z) || !length_of((unsigned)f.n[1], &y))
		return 1;

	const unsigned over_y = f.rank ? columned_places(y.P, f.rank) : tile_for(y.P, tune().strided);

	if ((0 == over_y) || (nullptr == twiddles(z.P)) || (nullptr == twiddles(y.P)))
		return 1;

	return columned_strips<!std::is_void<W>::value>(scaled, m, z, [&](const Columned& g, cplx* work, size_t coils) {

		return columned_between<W>(g, work, z, y, over_y, coils);
	});
}

/* 1: a length whose transform is not one of these, too many coefficients, or the
 * image is to be written over, which the next coil still reads; nothing is written
 * then.  With a matrix across coefficients, of entries `W` (else void), a coil's volume
 * of each is held. */
template <class W, bool ROUNDED = false, class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t rows = f.n[1] * f.n[2], volume = f.n[0] * rows, count = f.rank ? f.rank : 1;
	Length z, y;

	if ((MRLANG_COLUMNS_MOST < f.rank) || f.scale || (f.src == f.dst) || !length_of((unsigned)f.n[0], &z) || !length_of((unsigned)f.n[1], &y))
		return 1;

	const unsigned over_z = tile_for(z.P, tune().strided);
	const unsigned over_y = f.rank ? columned_places(y.P, f.rank) : tile_for(y.P, tune().strided);

	if ((0 == over_z) || (0 == over_y) || (nullptr == twiddles(z.P)) || (nullptr == twiddles(y.P)))
		return 1;

#if defined(__CUDACC__) && defined(MRLANG_LINES_MANY)
	if constexpr (std::is_void<W>::value && (std::is_same<Map, Maps>::value || std::is_same<Map, PairMaps>::value)) {

		constexpr bool pack = ROUNDED && std::is_same<Map, Maps>::value;
		using Few = std::conditional_t<pack, PackedMaps, Map>;
		using As = std::conditional_t<pack, Packing, mrlang_turned::Same>;

		const int done = columned_ahead<Few, As>(f, map, z, y);

		if ((0 == done) || (MRLANG_HALFWAY == done))
			return done;
	}

#endif
	const auto middle = [&](const Columned& g, cplx* work, size_t coils) {

		return columned_between<W>(g, work, z, y, over_y, coils);
	};

	if (strips_wanted(!std::is_void<W>::value && (1 < f.coils))) {

		const int done = columned_strips<!std::is_void<W>::value>(f, map, z, middle);

		if (1 != done)
			return done;
	}

	cplx* work = (cplx*)scratch(0, count * volume * sizeof(cplx));

	if (nullptr == work)
		return 1;

	const Geom m = { rows, rows, 0, rows, 0, z.P, z.P, 0, 0, 0 };

	for (size_t coil = 0; coil < f.coils; coil++) {

		bool done = true;

		for (size_t c = 0; done && (c < count); c++)
			done = columned_outer(m, z, ColumnsIn<Map>{ f.src + c * f.between[0], work + c * volume, map, coil }, true, over_z);

		done = done && middle(f, work, 1);

		for (size_t c = 0; done && (c < count); c++)
			done = columned_outer(m, z, ColumnsOut<Map>{ work + c * volume, f.dst + c * f.between[1], map, coil, f.adds || (0 < coil) }, false, over_z);

		if (!done)
			return 4;
	}

	return 0;
}

#endif

} // namespace mrlang_lines

/* The parts of a unit with a matrix of entries `W` (MRLANG_FIRST, lines.cuh): from the
 * fourth on a number of coefficients each. */
#define MRLANG_ACROSS(R, W) template bool mrlang_lines::launch_across<R, W>(const mrlang_lines::Across<W>&);

#ifndef MRLANG_PART
#define MRLANG_ACROSS_OF(W)
#elif 0 == MRLANG_PART
#define MRLANG_ACROSS_OF(W) extern MRLANG_ACROSS(1, W) extern MRLANG_ACROSS(2, W) extern MRLANG_ACROSS(3, W) extern MRLANG_ACROSS(4, W) extern MRLANG_ACROSS(5, W) extern MRLANG_ACROSS(6, W) extern MRLANG_ACROSS(7, W) extern MRLANG_ACROSS(8, W)
#elif 4 <= MRLANG_PART
#define MRLANG_ACROSS_OF(W) MRLANG_ACROSS(MRLANG_PART - 3, W)
#else
#define MRLANG_ACROSS_OF(W)
#endif

#endif
