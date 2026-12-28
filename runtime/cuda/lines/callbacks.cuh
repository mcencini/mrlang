/*
 * A normal operator at the image's own size with everything but the
 * transforms inside cuFFT's own kernels, as callbacks it runs where they read
 * and write.
 *
 * The scheme is bartorch's Cartesian normal (src/csrc/ops/fft_callbacks.cu,
 * `bartorch_cb_grid_*`; src/csrc/ops/fft_callbacks_lto.cu; grid.cuh): the
 * forward transform reads a coefficient times the coil's map and writes only
 * the places the samples reach, gathered; the matrix across the coefficients
 * runs there; the inverse reads the gathered spectrum, zeros elsewhere, and
 * adds what it writes, times the conjugate map, to the answer.  So a coil and
 * a coefficient cost two transforms, and one volume serves them all.
 *
 * There the four functions are written for that one normal.  Here they call
 * the load, middle and store that the compiler writes for any product (the
 * same ones its line kernels have, EmitLines.cpp), through what it says of
 * them in `Calls`.  Images side by side are a batch of transforms.  And as
 * there, where the function does not vary along the readout the two
 * transforms along it cancel: only the others are made, a batch of planes that
 * the callbacks read from and write to the image's own order (`grid_index`).
 *
 * A kernel is compiled twice (tools/build_lines.py --callbacks): to LTO-IR,
 * which leaves the callbacks alone (MRLANG_LINES_LTO), and to a library that
 * holds it, which cuFFT links into its kernels when a plan is made: neither
 * needs a compiler where it runs.  On the host the callbacks are called around
 * the CPU's transform, for the tests.
 */
#pragma once

#include "lines.cuh"

/* A kernel's callbacks as LTO-IR, given with its library's units. */
#ifndef MRLANG_LINES_IMAGE
#define MRLANG_LINES_IMAGE nullptr
#define MRLANG_LINES_IMAGE_BYTES 0
#endif

namespace mrlang_lines MRLANG_LOCAL {

/* What the callbacks read, on the card. */
template <class Run>
struct Around {

	Run r;			/* the batch's first image, with its maps and weights */
	Run next;		/* the one after it: every pointer moves on by as much */
	cplx* bank;		/* the places kept of the spectra, an image after the other */
	unsigned V, kept;	/* places of an image, and entries of the function */
	unsigned nx;		/* points of the last axis where it is left alone; 1: transformed */
	bool woven;		/* then its planes lie point beside point, as in the image */
	unsigned items;		/* images there are: the last batch may be a short one */
	unsigned batch;
};

template <class T>
MRLANG_DEVICE void moved(T*& to, const T* a, const T* b, size_t k)
{
	to = const_cast<T*>(a + (ptrdiff_t)k * (b - a));
}

template <class T>
MRLANG_DEVICE void moved(const T*& to, const T* a, const T* b, size_t k)
{
	to = a + (ptrdiff_t)k * (b - a);
}

MRLANG_DEVICE void moved(const void*& to, const void* a, const void* b, size_t k)
{
	to = (const char*)a + (ptrdiff_t)k * ((const char*)b - (const char*)a);
}

/* Where an offset of cuFFT's lies: the image, the place `g` in it, and the
 * plane of cuFFT's batch.  Offsets are below 2^32: divisions of 64 bits cost
 * bartorch's inverse a sixth of its time (fft_callbacks_lto.cu, `phase_of`). */
struct Spot {

	unsigned image, g, plane;
};

template <class Run>
MRLANG_DEVICE Spot spot_at(const Around<Run>& a, unsigned off)
{
	Spot s;

	s.image = (1 == a.batch) ? 0 : off / a.V;
	s.g = off - s.image * a.V;
	s.plane = s.image;

	if (a.woven) {

		s.plane = s.g % a.nx;

	} else if (1 != a.nx) {

		const unsigned all = a.V / a.nx, x = s.g / all;

		s.g = (s.g - x * all) * a.nx + x;
		s.plane = s.image * a.nx + x;
	}

	return s;
}

/* Where the gathered spectra have a plane's entry `place`. */
template <class Run>
MRLANG_DEVICE size_t banked(const Around<Run>& a, const Spot& s, int place)
{
	return a.woven ? (size_t)place * a.nx + s.plane : (size_t)s.plane * a.kept + (unsigned)place;
}

/* The place in the function of the frequency at `g`: a centred transform and
 * its adjoint cancel but for the function read half a period on (lines.cuh,
 * `place`). */
template <class K>
MRLANG_DEVICE unsigned rolled(const typename K::R& r, unsigned g)
{
	if (!K::centred)
		return g;

	const unsigned nx = r.P[K::axes - 1];
	unsigned rest = g / nx;
	unsigned x = g - rest * nx;

	x = (x < nx - nx / 2) ? x + nx / 2 : x - (nx - nx / 2);

	if (1 == K::axes)
		return x;

	const unsigned ny = r.P[(2 <= K::axes) ? K::axes - 2 : 0];
	unsigned z = (3 == K::axes) ? rest / ny : 0;
	unsigned y = rest - z * ny;

	y = (y < ny - ny / 2) ? y + ny / 2 : y - (ny - ny / 2);

	if (3 == K::axes)
		z = (z < r.P[0] - r.P[0] / 2) ? z + r.P[0] / 2 : z - (r.P[0] - r.P[0] / 2);

	return (z * ny + y) * nx + x;
}

/* Where a load or store was written to be told its coordinates. */
template <class K, class Op>
MRLANG_DEVICE auto loaded(const Op& op, const typename K::R& r, unsigned g, int) -> decltype(op.load((size_t)g, 0u, 0u, 0u))
{
	const unsigned nx = (unsigned)r.n[K::axes - 1], ny = (3 == K::axes) ? (unsigned)r.n[1] : 1;
	const unsigned rest = g / nx;

	return op.load((size_t)g, rest / ny, rest % ny, g - rest * nx);
}

template <class K, class Op>
MRLANG_DEVICE cplx loaded(const Op& op, const typename K::R&, unsigned g, long)
{
	return op.load((size_t)g);
}

template <class K, class Op>
MRLANG_DEVICE auto stored(const Op& op, const typename K::R& r, unsigned g, cplx v, int) -> decltype(op.store((size_t)g, v, 0u, 0u, 0u))
{
	const unsigned nx = (unsigned)r.n[K::axes - 1], ny = (3 == K::axes) ? (unsigned)r.n[1] : 1;
	const unsigned rest = g / nx;

	return op.store((size_t)g, v, rest / ny, rest % ny, g - rest * nx);
}

template <class K, class Op>
MRLANG_DEVICE void stored(const Op& op, const typename K::R&, unsigned g, cplx v, long)
{
	(void)op.store((size_t)g, v);
}

/* --- the four callbacks --------------------------------------------------- */

template <class K>
MRLANG_DEVICE cplx call_load_in(const Around<typename K::R>& a, unsigned off)
{
	const Spot s = spot_at(a, off);

	if (s.image >= a.items)
		return czero();

	const typename K::R r = K::at(a.r, a.next, s.image);

	return loaded<K>(K::in(r), r, s.g, 0);
}

template <class K>
MRLANG_DEVICE void call_store_middle(const Around<typename K::R>& a, cplx* out, unsigned off, cplx v)
{
	const Spot s = spot_at(a, off);

	if constexpr (K::kept) {

		const int place = a.r.at[rolled<K>(a.r, s.g)];

		if (0 <= place)
			a.bank[banked(a, s, place)] = v;

	} else if constexpr (K::rows) {

		out[off] = v;

	} else {

		if (s.image < a.items)
			v = K::mid(K::at(a.r, a.next, s.image)).mid(rolled<K>(a.r, s.g), v);

		out[off] = v;
	}
}

template <class K>
MRLANG_DEVICE cplx call_load_middle(const Around<typename K::R>& a, const cplx* in, unsigned off)
{
	if constexpr (K::kept) {

		const Spot s = spot_at(a, off);
		const int place = a.r.at[rolled<K>(a.r, s.g)];

		return (0 <= place) ? a.bank[banked(a, s, place)] : czero();

	} else {

		return in[off];
	}
}

template <class K>
MRLANG_DEVICE void call_store_out(const Around<typename K::R>& a, unsigned off, cplx v)
{
	const Spot s = spot_at(a, off);

	if (s.image >= a.items)
		return;

	const typename K::R r = K::at(a.r, a.next, s.image);

	stored<K>(K::out(r), r, s.g, v, 0);
}

/* The matrix across the coefficients at entry `i` of what is between the
 * transforms: the gathered spectra or whole ones, `apart` from a coefficient
 * to the next. */
template <class K, unsigned N>
MRLANG_DEVICE void mix_entry(const Around<typename K::R>& a, cplx* spectra, size_t apart, unsigned i)
{
	const unsigned count = (0 != N) ? N : a.r.count;
	unsigned k, g;
	cplx v[(0 != N) ? N : MRLANG_LINES_MOST];

	MRLANG_UNROLL
	for (unsigned c = 0; c < count; c++)
		v[c] = spectra[c * apart + i];

	if constexpr (K::kept) {

		const unsigned plane = i / (a.woven ? a.nx : a.kept);

		g = a.woven ? plane : i - plane * a.kept;
		k = a.woven ? 0 : plane / a.nx;

	} else {

		const Spot s = spot_at(a, i);

		g = rolled<K>(a.r, s.g);
		k = s.image;
	}

	K::template matrix<N>(K::at(a.r, a.next, k), g, v);

	MRLANG_UNROLL
	for (unsigned c = 0; c < count; c++)
		spectra[c * apart + i] = v[c];
}

/* --- where they run ------------------------------------------------------- */

#ifndef MRLANG_LINES_LTO

/* A pair of transforms with a kernel's callbacks, of `batch` images. */
struct Linked {

	int plan[2];
	void* info;	/* what the callbacks read, on the card */
	size_t work;	/* bytes the transforms work in */
	void* area[2];	/* where they were last told to */
	cudaStream_t on[2];
	bool told[2];
};

/* What a pair is made of: the kernel's callbacks as LTO-IR. */
struct Image {

	const char* name;
	const void* data;
	size_t size;
};

#ifdef __CUDACC__

/* Whether the next kernel's function is the same all along the last axis (1),
 * and the plan is to have the image's own order (2). */
int last_alone(void);

/* The pair, made at its first use; null where cuFFT cannot link callbacks. */
Linked* linked(const Image& image, size_t info, unsigned axes, const unsigned n[3], unsigned batch, bool woven);
bool transformed(Linked* pair, int which, cplx* volume, void* area, cudaStream_t s);

template <class T>
__global__ void put_kernel(T* to, T from)
{
	*to = from;
}

template <class K, unsigned N>
__global__ void matrix_kernel(Around<typename K::R> a, cplx* spectra, size_t apart, unsigned entries)
{
	const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

	if (i < entries)
		mix_entry<K, N>(a, spectra, apart, i);
}

template <class K>
bool run_transform(Linked* pair, int which, const Around<typename K::R>& a, cplx* volume, void* area, cudaStream_t s)
{
	put_kernel<<<1, 1, 0, s>>>((Around<typename K::R>*)pair->info, a);
	return transformed(pair, which, volume, area, s);
}

template <class K, unsigned N>
void run_matrix(const Around<typename K::R>& a, cplx* spectra, size_t apart, unsigned entries, cudaStream_t s)
{
	matrix_kernel<K, N><<<(entries + 255) / 256, 256, 0, s>>>(a, spectra, apart, entries);
}

#else

inline int last_alone(void)
{
#ifdef MRLANG_LINES_ALONE
	return MRLANG_LINES_ALONE;
#else
	return 0;
#endif
}

inline Linked* linked(const Image&, size_t, unsigned, const unsigned*, unsigned, bool)
{
	static Linked here = {};
	return &here;
}

template <class K>
bool run_transform(Linked*, int which, const Around<typename K::R>& a, cplx* volume, void*, cudaStream_t)
{
	const unsigned all = a.V * a.batch;
	std::vector<cplx> t(all);

	for (unsigned i = 0; i < all; i++)
		t[i] = (0 == which) ? call_load_in<K>(a, i) : call_load_middle<K>(a, volume, i);

	/* The batch, and the axes that are transformed. */
	const int rank = (int)K::axes + ((1 == a.nx) ? 1 : 0), axes = rank - 1;
	const int first = a.woven ? 0 : 1; /* of those */
	int64_t shape[4] = {}, strides[4], step = 1;

	shape[a.woven ? axes : 0] = a.batch * a.nx;

	for (int i = 0; i < axes; i++)
		shape[first + i] = a.r.P[i];

	for (int i = rank - 1; i >= 0; i--) {

		strides[i] = step;
		step *= shape[i];
	}

	mrlang_cpu_fft_strided_f32(t.data(), rank, shape, strides, (((int64_t)1 << axes) - 1) << first, (0 == which) ? 1 : 0, 1.0, 1);

	for (unsigned i = 0; i < all; i++)
		if (0 == which)
			call_store_middle<K>(a, volume, i, t[i]);
		else
			call_store_out<K>(a, i, t[i]);

	return true;
}

template <class K, unsigned N>
void run_matrix(const Around<typename K::R>& a, cplx* spectra, size_t apart, unsigned entries, cudaStream_t)
{
	for (unsigned i = 0; i < entries; i++)
		mix_entry<K, N>(a, spectra, apart, i);
}

#endif

/* Places that go through a transform at once where images are many: enough
 * that starting a kernel (some 7 us, A40) is little beside its work, and no
 * more, because the volume is as large. */
#ifndef MRLANG_LINES_BATCH
#define MRLANG_LINES_BATCH (1u << 22)
#endif

/* The matrix, with the usual numbers of coefficients known to the compiler. */
template <class K>
void matrix_between(const Around<typename K::R>& a, cplx* spectra, size_t apart, cudaStream_t s)
{
	const unsigned entries = (K::kept ? a.kept * a.nx : a.V) * a.items;

	if (0 == entries)
		return;

	switch (a.r.count) {
	case 2: run_matrix<K, 2>(a, spectra, apart, entries, s); return;
	case 3: run_matrix<K, 3>(a, spectra, apart, entries, s); return;
	case 4: run_matrix<K, 4>(a, spectra, apart, entries, s); return;
	case 5: run_matrix<K, 5>(a, spectra, apart, entries, s); return;
	case 6: run_matrix<K, 6>(a, spectra, apart, entries, s); return;
	case 7: run_matrix<K, 7>(a, spectra, apart, entries, s); return;
	case 8: run_matrix<K, 8>(a, spectra, apart, entries, s); return;
	default: run_matrix<K, 0>(a, spectra, apart, entries, s);
	}
}

/* The whole normal.  `to(f, c, b)` is the Run of item f, coil c and
 * coefficient b.  0; 1 where it does not run here and nothing was written; 2
 * without room; 5 for a transform that failed half way. */
template <class K, class To>
int normal_around(const Image& image, To to, size_t coils, size_t count, size_t items, cudaStream_t s)
{
	Around<typename K::R> a;

	a.r = to((size_t)0, (size_t)0, (size_t)0);

	const size_t V = a.r.n[0] * a.r.n[1] * a.r.n[2];
	size_t batch = 1;

	if (1 < items) {

		const size_t most = (V < MRLANG_LINES_BATCH) ? MRLANG_LINES_BATCH / V : 1;
		const size_t runs = (items + most - 1) / most;

		batch = (items + runs - 1) / runs;
	}

	if (V * batch >= ((size_t)1 << 32))
		return 1;

	a.V = (unsigned)V;
	a.batch = (unsigned)batch;
	a.nx = last_alone() ? (unsigned)a.r.n[K::axes - 1] : 1;
	a.woven = (2 == last_alone()) && (1 == batch);
	a.kept = 0;

	if constexpr (K::kept)
		a.kept = (unsigned)a.r.kept;

	/* A transform and its adjoint that are not made need no scale. */
	auto run = [&](size_t f, size_t c, size_t b) {

		typename K::R r = to(f, c, b);
		r.scale *= (float)a.nx;
		return r;
	};

	const unsigned axes = K::axes - ((1 == a.nx) ? 0 : 1);
	const unsigned sizes[3] = { a.r.P[0], (1 < axes) ? a.r.P[1] : 1, (2 < axes) ? a.r.P[2] : 1 };

	Linked* const pair = linked(image, sizeof a, axes, sizes, a.batch * a.nx, a.woven);

	if (nullptr == pair)
		return 1;

	const bool whole = K::rows && !K::kept; /* the spectra stay volumes */
	const size_t apart = (K::kept ? (size_t)a.kept * a.nx : V) * batch;
	cplx* const volume = (cplx*)scratch(0, sizeof(cplx) * V * batch * (whole ? count : 1));
	cplx* const bank = K::kept ? (cplx*)scratch(1, sizeof(cplx) * apart * count) : volume;
	void* const area = (0 < pair->work) ? scratch(2, pair->work) : volume;

	if ((nullptr == volume) || (nullptr == bank) || (nullptr == area))
		return 2;

	bool fresh = true; /* nothing has read the function yet (`before_middle`) */

	for (size_t f = 0; f < items; f += batch) {

		a.items = (unsigned)((f + batch <= items) ? batch : items - f);

		for (size_t c = 0; c < coils; c++) {

			for (int which = 0; which < 2; which++) {

				/* The function is read by the matrix, or by the
				 * forward transform's store. */
				if (fresh && ((K::rows ? 1 : 0) == which)) {

					before_middle(s);
					fresh = false;
				}

				if constexpr (K::rows) {

					a.r = run(f, c, (size_t)0);
					a.next = run((1 < a.items) ? f + 1 : f, c, (size_t)0);

					if (1 == which)
						matrix_between<K>(a, bank, apart, s);
				}

				if ((1 == which) && (f + batch >= items) && (c + 1 == coils))
					after_middle(s);

				for (size_t b = 0; b < count; b++) {

					a.r = run(f, c, b);
					a.next = run((1 < a.items) ? f + 1 : f, c, b);
					a.bank = bank + b * apart;

					if (!run_transform<K>(pair, which, a, volume + (whole ? b * apart : 0), area, s))
						return 5;
				}
			}
		}
	}

	return 0;
}

#endif /* MRLANG_LINES_LTO */

} // namespace mrlang_lines

/* The callbacks of a kernel by the names its plans ask for.  cuFFT declares
 * them with C++ linkage. */
#ifdef MRLANG_LINES_LTO
#define MRLANG_LINES_CALLED(K)                                                                    \
	__device__ float2 mrlang_load_in(void*, unsigned long long off, void* info, void*)           \
	{                                                                                             \
		const mrlang_lines::cplx v = mrlang_lines::call_load_in<K>(                           \
			*(const mrlang_lines::Around<K::R>*)info, (unsigned)off);                     \
		return make_float2(v.x, v.y);                                                         \
	}                                                                                             \
	__device__ void mrlang_store_middle(void* out, unsigned long long off, float2 v, void* info, void*) \
	{                                                                                             \
		mrlang_lines::call_store_middle<K>(*(const mrlang_lines::Around<K::R>*)info,          \
			(mrlang_lines::cplx*)out, (unsigned)off, mrlang_lines::cplx{ v.x, v.y });     \
	}                                                                                             \
	__device__ float2 mrlang_load_middle(void* in, unsigned long long off, void* info, void*)     \
	{                                                                                             \
		const mrlang_lines::cplx v = mrlang_lines::call_load_middle<K>(                       \
			*(const mrlang_lines::Around<K::R>*)info, (const mrlang_lines::cplx*)in, (unsigned)off); \
		return make_float2(v.x, v.y);                                                         \
	}                                                                                             \
	__device__ void mrlang_store_out(void*, unsigned long long off, float2 v, void* info, void*)  \
	{                                                                                             \
		mrlang_lines::call_store_out<K>(*(const mrlang_lines::Around<K::R>*)info,             \
			(unsigned)off, mrlang_lines::cplx{ v.x, v.y });                               \
	}
#endif
