/*
 * Line transforms that other steps are fused into: what the compiler's
 * generated kernels are made of (mri-emit-lines,
 * docs/design/fused-line-transforms.md).
 *
 * A pass transforms every line of a volume along one axis.  What it reads
 * and what it writes are functors the compiler writes from the neighbouring
 * factors of the product, so a multiplication by a coil map, a zero-fill, a
 * crop or an accumulation is part of the pass and not a pass of its own.
 *
 * The staging is bartorch's (src/csrc/ops/octet.cu, `strided` and `along_x`;
 * src/csrc/ops/paired_rank.cu for the exchange between coefficients): a
 * pass along an outer axis stages a tile of lines side by side along the
 * innermost axis through shared memory, so every access to the card's
 * memory runs along that axis; the pass along the innermost axis
 * transforms, applies the middle and transforms back in one kernel.  The
 * transform itself is mrlang's own (transform.h), with the length read at
 * run time.
 *
 * Every pass is written once as the work of one block, taking the block's
 * and the thread's indices as arguments.  On a card a kernel calls it from
 * each thread; on the host the same body is called block after block as a
 * single thread, which is how the generated kernels are tested without a
 * card.
 */
#pragma once

#include "climb.h"
#include "fits.h"
#include "straight.h"
#include "../fitted.h"
#include "../../common/pointwise.h"

#include <functional>
#include <initializer_list>
#include <type_traits>

/* The driver translates all kernels of a file for its card when the first of them runs, 10 s
 * and more where planes in the cache are among them.  So such a unit is compiled in parts:
 * part 0 (MRLANG_PART) is the host's side with what is launched once, the others are the
 * passes by kind of length (MRLANG_KINDS) and the kernels of planes (plane.cuh). */
#if !defined(MRLANG_PART) || (0 == MRLANG_PART)
#define MRLANG_FIRST 1
#else
#define MRLANG_FIRST 0
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#else
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#ifdef MRLANG_LINES_LIBRARY
#include "../../common/caches.h"
#endif

typedef void* cudaStream_t;
#define cudaSuccess 0
struct __nv_bfloat16 { uint16_t bits; };
inline int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { memset(p, v, n); return 0; }
#endif

namespace mrlang_lines MRLANG_LOCAL {

MRLANG_DEVICE float widen(float w) { return w; }

#ifdef __CUDACC__
MRLANG_DEVICE float widen(__nv_bfloat16 w) { return __bfloat162float(w); }
#else
inline float widen(__nv_bfloat16 w)
{
	uint32_t u = (uint32_t)w.bits << 16;
	float f;
	memcpy(&f, &u, sizeof f);
	return f;
}
#endif

/* A complex weight kept as a pair of bfloat16, the i-th.  On a card the pair
 * is one 32-bit word: a bfloat16 is the upper half of a float. */
MRLANG_DEVICE cplx pair_of(const __nv_bfloat16* w, size_t i)
{
	cplx v;
#ifdef __CUDA_ARCH__
	const unsigned both = reinterpret_cast<const unsigned*>(w)[i];

	v.x = __uint_as_float(both << 16);
	v.y = __uint_as_float(both & 0xffff0000u);
#else
	v.x = widen(w[2 * i]);
	v.y = widen(w[2 * i + 1]);
#endif
	return v;
}

/* The neighbours a processor takes through that matrix together. */
#define MRLANG_LINES_RUN 64

/* The table of exp(-2 pi i k / P), k < P, where the kernels run. */
const cplx* twiddles(unsigned P);

/* What a card may want different, set without a rebuild
 * (mrlang_lines_tune): threads to a block, lines to a block in the passes
 * along outer axes and in the innermost one (0: tile_of), and `bare`, the
 * passes without their transforms, which gives wrong answers and is for
 * timing what the loads and stores alone cost. */
struct Tune {

	unsigned threads;
	unsigned strided;
	unsigned inner;
	unsigned bare;
	unsigned upto;	/* timing only: the kernel stops after this pass (0: all) */
	unsigned slabs;	/* of the first axis, for the passes along the inner ones (0: the default) */
	unsigned keep;	/* the output is added to, not cleared and written */
	unsigned heard;	/* a kernel that can do so has asked for `keep` */
};

Tune& tune(void);

/* The answers to that, beside those of a kernel that does not take the product. */
enum Able { ABLE = 16, IN_PLACE = 1, ADDS = 2 };

unsigned& query(void);	/* on its own for the same reason as `spending` */
inline bool queried(void) { return 0 != query(); }

/* Whether pass `k` (1: along z in, 2: along y in, 3: the innermost,
 * 4: along y back, 5: along z back) is left out. */
inline bool until(unsigned k) { return (0 != tune().upto) && (tune().upto < k); }

/* Slabs of the first axis the inner passes are taken in, for `held` values in the
 * volume between them, which is then one slab's.  The planner counts with the same
 * rule (cost.h, `inner_slabs`). */
inline unsigned slabs(size_t held)
{
	if (0 != tune().slabs)
		return tune().slabs;

	return (sizeof(cplx) * held <= ((size_t)64 << 20)) ? 1 : 4;
}

/* Whether a kernel adds its answer to what the output holds. */
inline bool keeps(void)
{
	tune().heard = 1;
	return 0 != tune().keep;
}

/* Whether a kernel's passes may lie where its input does, which nobody needs
 * again (mrlang_lines_tune, 8).  Not a field of `Tune`: on a processor all
 * libraries that a process loads have one of these between them, and those of
 * another version have another `Tune`. */
unsigned& spending(void);
inline bool spends(void) { return 0 != spending(); }

#define MRLANG_LAST_AXES 4

/* Periodic finite differences G of an image, as total variation has them: `Grid` in
 * runtime/common/ops.h, the same struct. */
struct Differences {

	int64_t rank, size[MRLANG_LAST_AXES], stride[MRLANG_LAST_AXES];
	double times[MRLANG_LAST_AXES];		/* of G^H G along each axis */
	double scale[MRLANG_LAST_AXES];
};

/* What a solver has the next kernel do as it writes its answer for the last
 * time: q = answer + lam p and the parts of <p, q>, conjugate gradients'
 * pass over p and q (runtime/common/passes.h, `Curvature`; the same struct
 * is in runtime/solvers.h).  `parts` are doubles on the card, cleared, that
 * add up to the sum; `size` the entries of p.  The kernel says in `done`
 * that it did.
 *
 * Or, with `b`, a step of the image instead: of_p p + of_answer answer + of_b b,
 * written over p, and the answer nowhere (a gradient step, `Descend` in
 * passes.h), and of that sum the proximal step `then` (common/pointwise.h).  Only a kernel
 * that asks `descent_for` knows of it; the others leave `done` as it is. */
struct Ends {

	const cplx* p;
	double* parts;
	double lam;
	int64_t size;
	int32_t count;
	int32_t done;
	const cplx* b;
	double of_p, of_answer, of_b;
	int64_t entries;		/* `size`, where there is a `b`: a kernel from before finds 0 there */
	double rho;
	const Differences* grid;	/* null, or q = answer + lam p + rho G^H G p */
	int32_t knows;			/* what this kernel was compiled with the last two of */
	int32_t then;
	double by, high;
};

inline Ends*& asked(void)
{
	static Ends* ends = nullptr;
	return ends;
}

/* MRLANG_STEP_INSIDE=0: gradient steps and differences stay passes of their own, for
 * comparisons. */
inline bool steps_wanted(void)
{
	const char* asked = getenv("MRLANG_STEP_INSIDE");

	return (nullptr == asked) || ('0' != asked[0]);
}

/* What was asked of a kernel whose answer has `size` entries, once. */
inline Ends* ends_for(size_t size)
{
#ifdef MRLANG_LINES_LIBRARY
	(void)size;
	return nullptr;
#else
	Ends* ends = asked();

	asked() = nullptr;
	return ((nullptr != ends) && (nullptr == ends->b) && ((size_t)ends->size == size)) ? ends : nullptr;
#endif
}

/* The step asked of a kernel, by its last store; `b` null: none. */
struct Descent {

	cplx* z;
	const cplx* b;
	float of_z, of_answer, of_b;
	mrlang_point::Any<float> then;	/* a proximal step of what that makes */
	static constexpr bool SUMS = false;

	/* The sum that z at g becomes, which is `old`, as the answer there is v: without `then`, for a
	 * kernel that reads all its entries of b first.  A branch behind a read waits for it. */
	MRLANG_DEVICE cplx sum(size_t g, cplx old, cplx v) const
	{
		return cadd(cscale(old, of_z), cadd(cscale(v, of_answer), cscale(b[g], of_b)));
	}
	MRLANG_DEVICE void operator()(size_t g, cplx old, cplx v) const { z[g] = then(sum(g, old, v)); }

	/* The same from a pointer to the entry of z, for a copy that writes it (turned.cuh). */
	MRLANG_DEVICE void store(cplx* to, cplx v) const { (*this)((size_t)(to - z), *to, v); }
};

/* What was asked of a kernel that takes the image `src`, in one piece of `size` entries. */
inline Ends* descent_for(const cplx* src, size_t size)
{
#ifdef MRLANG_LINES_LIBRARY
	(void)src;
	(void)size;
	return nullptr;
#else
	Ends* ends = asked();

	if ((nullptr == ends) || (nullptr == ends->b)) /* left to `ends_for` */
		return nullptr;

	asked() = nullptr;

	if (!steps_wanted())
		return nullptr;

	return ((ends->p == src) && ((size_t)ends->entries == size)) ? ends : nullptr;
#endif
}

inline Descent descent_of(const Ends* ends)
{
	if (nullptr == ends)
		return Descent{ nullptr, nullptr, 0.f, 0.f, 0.f, { 0, 0.f, 0.f } };

	return Descent{ const_cast<cplx*>(ends->p), ends->b, (float)ends->of_p, (float)ends->of_answer, (float)ends->of_b,
			{ ends->then, (float)ends->by, (float)ends->high } };
}

/* The answer of a kernel that stopped with a part of the image written over: nothing can
 * stand in for it then (runtime/common/lines.h). */
#define MRLANG_HALFWAY 5

/* The same as the last pass is handed it: nothing before the last coil,
 * whose store is the one that sees the finished answer. */
struct Last {

	const cplx* p = nullptr;
	double* parts = nullptr;
	float lam = 0.f;
	unsigned count = 1;
	const cplx* whole = nullptr;	/* where the array begins that p is a part of */
	unsigned rank = 0;		/* axes with differences */
	unsigned size[MRLANG_LAST_AXES] = {}, stride[MRLANG_LAST_AXES] = {};
	float times[MRLANG_LAST_AXES] = {};	/* with rho */

	/* Where entry g is along axis K < `rank`.  No loop over the axes: an array in a struct
	 * that is asked at a running place moves to the stack, with the struct. */
	template <unsigned K>
	MRLANG_DEVICE unsigned place(size_t g) const
	{
		const unsigned k = K;

		return (unsigned)(p + g - whole) / stride[k] % size[k];
	}

	/* The neighbours along that axis of entry g, which is at place c of it. */
	template <unsigned K>
	MRLANG_DEVICE void beside(size_t g, unsigned c, cplx* ahead, cplx* behind) const
	{
		const unsigned k = K;
		const unsigned n = size[k];
		const int64_t by = stride[k];

		*ahead = p[(int64_t)g + ((c + 1 < n) ? by : -(int64_t)(n - 1) * by)];
		*behind = p[(int64_t)g + ((0 != c) ? -by : (int64_t)(n - 1) * by)];
	}

	/* v and the entry a beside them, as `Laplacian` in runtime/common/differences.h. */
	template <unsigned K>
	MRLANG_DEVICE cplx bent(cplx a, cplx ahead, cplx behind, cplx v) const
	{
		const unsigned k = K;

		return cadd(v, cscale(csub(cadd(a, a), cadd(ahead, behind)), times[k]));
	}

	template <unsigned K>
	MRLANG_DEVICE cplx near(size_t g, cplx a, cplx v) const
	{
		if (K >= rank)
			return v;

		cplx ahead, behind;

		beside<K>(g, place<K>(g), &ahead, &behind);
		return bent<K>(a, ahead, behind, v);
	}

	/* `run` for each of the axes that have differences, for a kernel that takes all of its
	 * entries along one axis before the next. */
	template <unsigned K = 0, class F>
	MRLANG_DEVICE void each_axis(const F& run) const
	{
		if constexpr (K < MRLANG_LAST_AXES)
			if (K < rank) {

				run(std::integral_constant<unsigned, K>{});
				each_axis<K + 1>(run);
			}
	}

	MRLANG_DEVICE double operator()(size_t g, cplx& v) const
	{
		const cplx a = p[g];

		v = cadd(v, cscale(a, lam));

		v = near<3>(g, a, near<2>(g, a, near<1>(g, a, near<0>(g, a, v))));

		return (double)(a.x * v.x + a.y * v.y);
	}

	/* The block's sum, over shared memory that is free by then, into one of
	 * the parts. */
	MRLANG_DEVICE void total(double sum, double* room, size_t block, unsigned tid, unsigned nthreads) const
	{
		if (nullptr == p)
			return;

		MRLANG_SYNC();
		room[tid] = sum;

		for (unsigned n = nthreads; n > 1; n = (n + 1) / 2) {

			MRLANG_SYNC();

			if (tid < n / 2)
				room[tid] += room[tid + (n + 1) / 2];
		}

		if (0 != tid)
			return;
#ifdef __CUDA_ARCH__
		atomicAdd(parts + block % count, room[0]);
#else
		parts[block % count] += room[0];
#endif
	}
};

/* The same as the copy that writes the answer does it (turned.cuh). */
struct Summed {

	cplx* q;
	Last last;
	static constexpr bool SUMS = true;

	MRLANG_DEVICE double store(cplx* to, cplx v) const
	{
		const double sum = last((size_t)(to - q), v);

		*to = v;
		return sum;
	}

	MRLANG_DEVICE void total(double sum, double* room, size_t block, unsigned tid, unsigned nthreads) const
	{
		last.total(sum, room, block, tid, nthreads);
	}
};

inline Last last_of(Ends* ends, bool now, size_t at)
{
	Last last;

	const bool differences = steps_wanted();

	if (nullptr != ends)
		ends->knows = differences;

	if ((nullptr == ends) || !now)
		return last;

	last.p = ends->p + at;
	last.parts = ends->parts;
	last.lam = (float)ends->lam;
	last.count = (unsigned)ends->count;
	last.whole = ends->p;

	if (differences && (nullptr != ends->grid)) {

		last.rank = (unsigned)ends->grid->rank;

		for (unsigned k = 0; k < last.rank; k++) {

			last.size[k] = (unsigned)ends->grid->size[k];
			last.stride[k] = (unsigned)ends->grid->stride[k];
			last.times[k] = (float)(ends->rho * ends->grid->times[k]);
		}
	}

	return last;
}

/* Threads to a block: 0 asks for the measured choice (RTX 4060, 2026-12-23:
 * 128 up to a length of 256, 256 above). */
inline unsigned threads_for(unsigned P)
{
	return (0 != tune().threads) ? tune().threads : ((P <= 256) ? 128 : 256);
}

inline unsigned tile_for(unsigned P, unsigned asked)
{
	return ((0 != asked) && (shared_of(P, asked) <= MRLANG_LINES_SHARED)) ? asked : tile_of(P);
}

inline unsigned row_tile_for(unsigned P, unsigned asked)
{
	if ((0 != asked) && (shared_of(P, asked) <= MRLANG_LINES_SHARED))
		return (asked < P) ? asked : P;

	return (row_tile_of(P) < 4) ? row_tile_of(P) : 4;
}

/* What the passes of a kernel are handed, laid out alike for every product, so that two
 * products share the passes that they have in common (EmitLines.cpp, `Shared`).  A pass
 * reads what it is for; the rest is not set. */
struct Frame {

	const cplx* src;
	cplx* dst;
	cplx* buf[2];
	const void* w[8];		/* the weights; the pass knows what they are */
	size_t n[3];
	size_t m[3], off[3];		/* an image within the block, and where it begins */
	unsigned P[3];			/* the zero-filled lengths */
	Length len[3];
	unsigned count;			/* coefficients */
	unsigned zs;			/* the slab of the first axis the inner passes are at */
	size_t z0;
	size_t apart, block, entry;	/* from one to the next: buffers, images, entries of a matrix */
	const int* at;			/* where a function kept in part lies */
	size_t kept;
	bool adds;			/* the answer is added to what the output holds */
	float scale;
	Last last;			/* a solver's work in the last store */
};

/* The arguments of a launch may take 4096 bytes, and one over flat images has eight. */
static_assert(sizeof(Frame) <= 416, "a frame too large for the launches over planes");

/* The same with a signal model in the first load and the last store. */
struct ModelFrame : Frame {

	const void* jac;		/* of this image, a map after the other */
	size_t step, V;
	unsigned maps, reals;		/* the first `reals` maps are real numbers */
	const cplx* amp;
	const cplx *coil, *frame;	/* this coil's map, this image */
	size_t own;			/* where the unknown map of this coil lies */
	cplx *sum, *back;		/* on the host: this image from the maps, and back */
};

/* The kinds of pass whose blocks are chosen: along an outer axis, along the
 * innermost, and along the innermost with a matrix across coefficients, a
 * block to a row (its lines are the coefficients: only threads to choose). */
enum { PASS_STRIDED = 0, PASS_INNER = 1, PASS_MIXED = 2 };

/* Where a pass's lines lie: the tile of a block starts at x = bx * T, of
 * nx; a line's elements are S apart and a block's row (by) is O from the
 * next, in what is read and in what is written; `n_in` elements of a line
 * are read, the rest zero, and `n_out` written. */
struct Geom {

	size_t nx;
	size_t S_in, O_in;
	size_t S_out, O_out;
	unsigned n_in, n_out;

	/* A transform that stands alone leaves its lines in the natural order:
	 * `scatter` writes what the forward transform leaves at j where it
	 * belongs, `gather` reads what the inverse wants at j from there.
	 * `centred`: the transform is centred (even lengths), which is a sign
	 * by the parity of the place on either side of this axis's pass. */
	unsigned gather, scatter, centred;
};

MRLANG_DEVICE cplx signed_at(cplx v, unsigned place, unsigned centred)
{
	if (centred && (place & 1)) {

		v.x = -v.x;
		v.y = -v.y;
	}

	return v;
}

/* The lengths of the passes already taken, whose lines lie in the
 * transform's order: row a * l[1].P + b of the innermost pass, or row a
 * where there is one. */
struct Outer {

	Length l[2];
	unsigned count;
	unsigned centred;
	size_t first;	/* the row the pass starts at, of all the rows */
};

/* The place, in the function the middle reads, of the frequency `k` (`period`), and
 * of the one the transform leaves at `e`.  Between a centred transform and its adjoint the
 * modulations of the two cancel, for the even lengths taken here, and what
 * is left is the function read half a period on: F_c^H D F_c = F^H D' F
 * with D'[k] = D[(k + P / 2) mod P]. */
MRLANG_DEVICE unsigned period(unsigned P, unsigned k, unsigned centred)
{
	const unsigned up = P - P / 2;

	return !centred ? k : (k < up) ? k + P / 2 : k - up;
}

MRLANG_DEVICE unsigned place(Length l, unsigned e, unsigned centred)
{
	return period(l.P, order(l, e), centred);
}

/* The other way about: where the transform leaves the frequency that the
 * middle reads at place `f` of its function. */
MRLANG_DEVICE unsigned spot_of(Length l, unsigned f, unsigned centred)
{
	return spot(l, centred ? (f + l.P / 2) % l.P : f);
}

/* The k-th frequency that is visited by threads k = 0, 1, ...  Neighbours in the
 * function lie P / 32 or more apart in the tile where P is a power of two (`spot`),
 * for all 32 threads of a warp in one bank of the shared memory, which serves them
 * one after the other.  So they take frequencies far apart, whose places are
 * neighbours; the function's neighbours are read by other warps of the block, from
 * the cache.  A40, one coefficient, the innermost pass, ms: 128^3 2.11 to 1.61,
 * 256^3 15.6 to 13.6; rank 4, 192^3 29.3 to 23.4, 256^3 34.3 to 27.1.  Eight, four
 * or two neighbours to a warp lie between the two. */
MRLANG_DEVICE unsigned visited(unsigned k, unsigned P)
{
#if defined(MRLANG_LINES_DX) || defined(MRLANG_LINES_LIBRARY)
	return k;	/* the frequencies lie in their natural order */
#else
	const unsigned even = P & (0u - P), warp = (even < 32) ? even : 32;

	return (k % warp) * (P / warp) + k / warp;
#endif
}

MRLANG_DEVICE size_t natural(const Outer& o, size_t row)
{
	if (0 == o.count)	/* one axis: the line is the whole of it */
		return 0;

	row += o.first;

	if (2 == o.count)
		return (size_t)place(o.l[0], (unsigned)(row / o.l[1].P), o.centred) * o.l[1].P
			+ place(o.l[1], (unsigned)(row % o.l[1].P), o.centred);

	return place(o.l[0], (unsigned)row, o.centred);
}

/* The table into shared memory, then the tile after it. */
MRLANG_DEVICE cplx* staged(cplx* smem, const cplx* table, Length l, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;

	for (unsigned k = tid; (k < P) && (2 != l.bare); k += nthreads)
		smem[Roots::place(k)] = table[k];

	return smem + Roots::place(P - 1) + 1;
}

/* A load or a store that is handed where the pass is -- the place along
 * its line, its row and its column -- where the compiler wrote one, so
 * that a weight along one axis is found without dividing the place. */
template <class Op>
MRLANG_DEVICE auto load_at(const Op& op, size_t g, unsigned line, unsigned row, unsigned col, int) -> decltype(op.load(g, line, row, col))
{
	return op.load(g, line, row, col);
}

template <class Op>
MRLANG_DEVICE cplx load_at(const Op& op, size_t g, unsigned, unsigned, unsigned, long)
{
	return op.load(g);
}

/* `run` with the operation of a pass for a loop over its loads or, else, its stores.  One that is
 * asked at every value how its weights are stored hands over one that knows (any.cuh). */
template <class Op>
struct asks : std::false_type {};

template <bool LOADS, class Op, class Run>
MRLANG_DEVICE void settled(const Op& op, const Run& run)
{
	run(op);
}

/* Whether the maps of an operation are made on the spot (half_made.cuh), and the pass may
 * make those of eight voxels at once and hand them over. */
template <class Op, class = void>
struct makes_maps : std::false_type {};

template <class Op>
struct makes_maps<Op, std::void_t<decltype(std::declval<const Op&>().maps())>> : std::true_type {};

template <class Op>
MRLANG_DEVICE auto mid_at(const Op& op, size_t g, cplx v, unsigned line, unsigned row, unsigned col, int) -> decltype(op.mid(g, v, line, row, col))
{
	return op.mid(g, v, line, row, col);
}

template <class Op>
MRLANG_DEVICE cplx mid_at(const Op& op, size_t g, cplx v, unsigned, unsigned, unsigned, long)
{
	return op.mid(g, v);
}

template <class Op>
MRLANG_DEVICE auto store_at(const Op& op, size_t g, cplx v, unsigned line, unsigned row, unsigned col, int) -> decltype(op.store(g, v, line, row, col), 0.)
{
	if constexpr (std::is_void<decltype(op.store(g, v, line, row, col))>::value) {

		op.store(g, v, line, row, col);
		return 0.;

	} else {

		return op.store(g, v, line, row, col);
	}
}

template <class Op>
MRLANG_DEVICE double store_at(const Op& op, size_t g, cplx v, unsigned, unsigned, unsigned, long)
{
	if constexpr (std::is_void<decltype(op.store(g, v))>::value) {

		op.store(g, v);
		return 0.;

	} else {

		return op.store(g, v);
	}
}

/* What the stores of a thread returned, where the operation wants it. */
template <class Op>
MRLANG_DEVICE auto total_at(const Op& op, double sum, void* room, size_t block, unsigned tid, unsigned nthreads, int) -> decltype(op.last(), void())
{
	op.last().total(sum, static_cast<double*>(room), block, tid, nthreads);
}

template <class Op>
MRLANG_DEVICE void total_at(const Op&, double, void*, size_t, unsigned, unsigned, long)
{
}

/* The places a thread has of a tile whose rows are `width` wide, k = row * width
 * + col for k = tid, tid + nthreads, ...: a step to the next without a division,
 * which a width that is no power of two (the length of a line) takes at every
 * value. */
struct Walk {

	unsigned row, col, width, down, over;

	MRLANG_DEVICE Walk(unsigned w, unsigned tid, unsigned nthreads)
		: row(tid / w), col(tid % w), width(w), down(nthreads / w), over(nthreads % w) {}

	MRLANG_DEVICE void next(void)
	{
		row += down;
		col += over;

		if (col >= width) {

			col -= width;
			row++;
		}
	}
};

/* How many values a thread asks the card's memory for before it needs the first
 * (A40, 256^3, the innermost pass: 16.5 ms with 1, 15.9 with 2, 15.8 with 4 and 8). */
#define MRLANG_AHEAD 4

/* N places at a time while there are as many, asked once for all of them: with a question before
 * each, the card waits for a value before it asks for the next.  What is left goes by halves. */
template <unsigned N, class Get, class Put>
MRLANG_DEVICE void together(Walk w, unsigned rows, const Get& get, const Put& put)
{
	while (w.row < rows) {

		Walk back = w, last = w;

		MRLANG_UNROLL
		for (unsigned i = 1; i < N; i++)
			last.next();

		if (last.row >= rows)
			break;

		cplx v[N];

		MRLANG_UNROLL
		for (unsigned i = 0; i < N; i++, w.next())
			v[i] = get(w.row, w.col);

		MRLANG_UNROLL
		for (unsigned i = 0; i < N; i++, back.next())
			put(back.row, back.col, v[i]);
	}

	if constexpr (N > 1)
		together<N / 2>(w, rows, get, put);
}

/* The same for the loads of an operation: one where it asks at every value. */
template <class Op>
constexpr unsigned ahead_of = asks<std::decay_t<Op>>::value ? 1 : MRLANG_AHEAD;

/* get(row, col) of the first `rows` rows of a tile, then put(row, col, value), some
 * ahead. */
template <unsigned N = MRLANG_AHEAD, class Get, class Put>
MRLANG_DEVICE void ahead(unsigned rows, unsigned width, unsigned tid, unsigned nthreads, Get get, Put put)
{
	together<N>(Walk(width, tid, nthreads), rows, get, put);
}

/* The rest of `strided_tile` below, once the tile holds what its threads have read. */
template <class Op, class L>
MRLANG_DEVICE double strided_filled(const Geom& m, L l, const Op& op, bool fwd, unsigned T, cplx* tile, Roots turns,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const size_t x0 = bx * T, out = x0 + by * m.O_out;
	const unsigned filled = (m.n_in < l.P) ? m.n_in : l.P;
	double sum = 0.;

	MRLANG_SYNC();

	if (fwd) {

		forward(tile, Q, T, l, turns, filled, tid, nthreads);

	} else {

		for (unsigned k = tid; k < (l.P - filled) * T; k += nthreads) {

			unsigned c, j;
			split(k, T, &c, &j);
			tile[(size_t)(filled + j) * Q + c] = czero();
		}

		MRLANG_SYNC();
		inverse(tile, Q, T, l, turns, m.n_out, tid, nthreads);
	}

	settled<false>(op, [&](const auto& op) {

		for (Walk w(T, tid, nthreads); w.row < m.n_out; w.next()) {

			const unsigned c = w.col, j = w.row, to = m.scatter ? order(l, j) : j;

			if (x0 + c < m.nx)
				sum += store_at(op, out + (size_t)to * m.S_out + c, signed_at(tile[(size_t)j * Q + c], to, m.centred), to, (unsigned)by, (unsigned)(x0 + c), 0);
		}
	});

	return sum;
}

/* A tile of lines along an outer axis: read `n_in` -- `op.load(g)` --
 * transform, write the first `n_out` -- `op.store(g, v)`.  STRAIGHT, here and in the
 * tiles below: the ends of the lines do without the tile where the length allows it
 * (straight.h). */
template <bool STRAIGHT = false, class Op, class L>
MRLANG_DEVICE double strided_tile(const Geom& m, L l, const Op& op, bool fwd, unsigned T, cplx* tile, Roots turns,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);

	const size_t x0 = bx * T;
	const size_t in = x0 + by * m.O_in;
	const size_t out = x0 + by * m.O_out;

	/* Only as far as the line is filled: the transform does not read the
	 * rest (octet.cu loads `n_in` too, and zeroes in registers). */
	const unsigned filled = (m.n_in < l.P) ? m.n_in : l.P;

	double sum = 0.;

	if constexpr (STRAIGHT) {

		if (goes_straight(l, filled) && goes_straight(l, m.n_out)) {

			const auto same = [](unsigned c) { return c; };

			const auto from = source<false>(same, [&](unsigned c, unsigned j) {

				const unsigned at = m.gather ? order(l, j) : j;

				return (x0 + c < m.nx) ? signed_at(load_at(op, in + (size_t)at * m.S_in + c, at, (unsigned)by, (unsigned)(x0 + c), 0), at, m.centred) : czero();
			});

			const auto to = target<false>(same, [&](unsigned c, unsigned j, cplx v) {

				const unsigned at = m.scatter ? order(l, j) : j;

				if ((j < m.n_out) && (x0 + c < m.nx))
					sum += store_at(op, out + (size_t)at * m.S_out + c, signed_at(v, at, m.centred), at, (unsigned)by, (unsigned)(x0 + c), 0);
			});

			const InTile tiled = { tile, Q };

			if (fwd)
				forward_straight<false>(from, to, tiled, T, l, turns, filled, tid, nthreads);
			else
				inverse_straight<false>(from, to, tiled, T, l, turns, m.n_out, tid, nthreads);

			return sum;
		}
	}

	/* Past the end of a row the last place is read once more, for values that nobody stores. */
	const unsigned most = (unsigned)(m.nx - x0) - 1;

	settled<true>(op, [&](const auto& op) {

		ahead<ahead_of<decltype(op)>>(filled, T, tid, nthreads, [&](unsigned j, unsigned col) {

			const unsigned from = m.gather ? order(l, j) : j, c = (col < most) ? col : most;

			return signed_at(load_at(op, in + (size_t)from * m.S_in + c, from, (unsigned)by, (unsigned)(x0 + c), 0), from, m.centred);

		}, [&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q + c] = v; });
	});

	return strided_filled(m, l, op, fwd, T, tile, turns, bx, by, tid, nthreads);
}

template <class Op, class L>
MRLANG_DEVICE void strided_block(const Geom& m, L l, const cplx* table, const Op& op, bool fwd, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads, size_t before = 0)
{
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const double sum = strided_tile(m, l, op, fwd, T, tile, Roots{ smem }, bx, by, tid, nthreads);

	total_at(op, sum, smem, before + bx + by * ((m.nx + T - 1) / T), tid, nthreads, 0);
}

/* A pass along an outer axis there and its inverse back, with what lies between: `in`
 * loads, and gives the value at a frequency (`mid`), and `out` stores.  One trip
 * through the card's memory for the two passes `in` and `out` are otherwise. */
template <class In, class Out>
struct ThereAndBack {

	In in;
	Out out;
	size_t from;	/* the block's first place, */
	size_t apart;	/* from a place of a line to the next, */
	unsigned row, col;	/* and where it lies */

	/* At frequency (at mod 2^16) of the block's line (at / 2^16). */
	MRLANG_DEVICE cplx mid(unsigned at, cplx v) const
	{
		const unsigned f = at & 0xffffu, c = at >> 16;

		return mid_at(in, from + f * apart + c, v, f, row, col + c, 0);
	}
};

template <class In, class Out, class L>
MRLANG_DEVICE void turned_block(const Geom& m, L l, const cplx* table, const In& in, const Out& out, unsigned T, cplx* smem,
		size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const unsigned P = l.P;
	const size_t x0 = bx * T, from = x0 + by * m.O_in, to = x0 + by * m.O_out;
	const unsigned live = (m.nx - x0 < T) ? (unsigned)(m.nx - x0) : T;
	cplx* tile = staged(smem, table, l, tid, nthreads);
	const ThereAndBack<In, Out> op = { in, out, from, m.S_in, (unsigned)by, (unsigned)x0 };

	ahead(P, T, tid, nthreads,
		[&](unsigned j, unsigned c) { return (c < live) ? load_at(in, from + j * m.S_in + c, j, (unsigned)by, (unsigned)x0 + c, 0) : czero(); },
		[&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q + c] = v; });

	MRLANG_SYNC();
	there_and_back(tile, Q, T, l, Roots{ smem }, P, m.centred, live, tid, nthreads, [](unsigned c) { return c << 16; }, op);

	for (Walk w(T, tid, nthreads); w.row < P; w.next())
		if (w.col < live)
			(void)store_at(out, to + w.row * m.S_out + w.col, tile[(size_t)w.row * Q + w.col], w.row, (unsigned)by, (unsigned)x0 + w.col, 0);
}

/* Two passes that are one. */
template <class I, class O>
struct Both {

	using In = I;
	using Out = O;
};

/* A row of the volume: which one of all, its plane, and which one of that. */
struct RowAt {

	size_t row;
	unsigned z, y;

	MRLANG_DEVICE RowAt(size_t r, size_t plane)
		: row(r), z((unsigned)r / (unsigned)plane), y((unsigned)r - z * (unsigned)plane) {}

	MRLANG_DEVICE RowAt(size_t r, unsigned _z, unsigned _y) : row(r), z(_z), y(_y) {}
};

/* The rows of a block, which divides once: the place of row c is found from that of the first
 * one without another division, which is some 20 instructions for every value of a loop. */
struct RowsAt {

	RowAt from;
	unsigned plane, parts;	/* 2^32 parts of one by `plane`, rounded down */

	MRLANG_DEVICE RowsAt(size_t first, size_t _plane)
		: from(first, _plane), plane((unsigned)_plane), parts(0xffffffffu / (unsigned)_plane) {}

	MRLANG_DEVICE RowAt operator()(unsigned c) const
	{
		const unsigned y = from.y + c;
		/* The first is right while y times `plane` stays below 2^32, and never too large.  For
		 * longer planes than that no block goes over more than one end of them. */
		const unsigned many = (unsigned)(((unsigned long long)parts * (y + 1u)) >> 32), one = (y >= plane) ? 1 : 0;
		const unsigned past = (many < one) ? one : many;

		return RowAt(from.row + c, from.z + past, y - past * plane);
	}
};

/* A transform alone along the innermost axis: T rows of P to a block,
 * `op.load(g)` and `op.store(g, v)` with g the place in the volume, the
 * frequencies in their natural order on the side that has them.  `plane` rows are
 * one of the volume's planes: where a row lies is found once for it (`load_at` with
 * the plane, the row in it and the place along it) and not by dividing for every
 * value, which took longer than the memory did (docs/design/fitting-the-processor.md). */
template <class Op, class L>
MRLANG_DEVICE void row_block(size_t rows, size_t plane, L l, const cplx* table, const Op& op, bool fwd, unsigned centred, unsigned T, cplx* smem,
		size_t bx, unsigned tid, unsigned nthreads)
{
	const Row Q = row_along(l.P, T);
	const Roots turns{ smem };
	const unsigned P = l.P;
	cplx* tile = staged(smem, table, l, tid, nthreads);

	/* Neighbouring threads take neighbours in memory on both sides.  At the
	 * frequencies these are far apart in the tile, often in one bank, and `visited` keeps them
	 * out of each other's way there; but then all 32 threads of a warp ask the card's
	 * memory for places far from one another, for what is stored and for every weight.
	 * A40, wave encoding, 64 x 256 x 256 (768 along the readout), 8 coils, ms: 19.9 with
	 * `visited`, 17.4 with 4 neighbours to a warp, 16.8 with 32. */
	settled<true>(op, [&](const auto& op) {

		ahead<ahead_of<decltype(op)>>(T, P, tid, nthreads, [&](unsigned c, unsigned j) {

			const size_t row = bx * T + c;
			const RowAt at((row < rows) ? row : rows - 1, plane);	/* past the last: nobody stores it */

			return signed_at(load_at(op, at.row * P + j, at.z, at.y, j, 0), j, centred);

		}, [&](unsigned c, unsigned j, cplx v) { tile[(size_t)(fwd ? j : spot(l, j)) * Q + c] = v; });
	});

	MRLANG_SYNC();

	if (fwd)
		forward(tile, Q, T, l, turns, P, tid, nthreads);
	else
		inverse(tile, Q, T, l, turns, P, tid, nthreads);

	settled<false>(op, [&](const auto& op) {

		for (unsigned c = 0; (c < T) && (bx * T + c < rows); c++) {

			const RowAt at(bx * T + c, plane);

			for (unsigned j = tid; j < P; j += nthreads)
				(void)store_at(op, at.row * P + j, signed_at(tile[(size_t)(fwd ? spot(l, j) : j) * Q + c], j, centred), at.z, at.y, j, 0);
		}
	});
}

/* The pass along the innermost axis: T rows of `nx` to a block -- `rows`
 * of them, `nx` apart -- transformed, `op.mid(g, v)` at every frequency
 * with g its place in the natural order of all axes, transformed back, and
 * the first `nx` written where they were read. */
template <bool STRAIGHT = false, class Op, class L>
MRLANG_DEVICE void inner_tile(cplx* B, size_t rows, size_t nx, L l, const Outer& outer, const Op& op,
		unsigned T, cplx* tile, Roots turns, size_t bx, unsigned tid, unsigned nthreads)
{
	const Row Q = row_along(l.P, T);
	const unsigned P = l.P;

	const unsigned filled = (nx < P) ? (unsigned)nx : P;

	/* Where each line's row of the function starts, behind the tile or in the column
	 * that pads it (T <= P: row_tile_of): found once a line, and not once a value. */
	const bool padded = Q.pitch > T;
	size_t* const starts = reinterpret_cast<size_t*>(tile + (padded ? 0 : (size_t)(P - 1) * Q) + T);
	const unsigned apart = padded ? Q.pitch : 1;

	const unsigned live = (rows - bx * T < T) ? (unsigned)(rows - bx * T) : T;	/* lines */

	for (unsigned c = tid; c < live; c += nthreads)
		starts[c * apart] = natural(outer, bx * T + c) * P;

	if constexpr (STRAIGHT) {

		if (goes_straight(l, filled)) {

			const auto line = [&](unsigned c) { return (bx * T + c < rows) ? B + (bx * T + c) * nx : nullptr; };

			const auto from = source<true>(line, [](const cplx* at, unsigned j) { return (nullptr != at) ? at[j] : czero(); });
			const auto to = target<true>(line, [](cplx* at, unsigned j, cplx v) {

				if (nullptr != at)
					at[j] = v;
			});

			there_and_back_straight(from, to, InTile{ tile, Q }, T, l, turns, filled, outer.centred, live, tid, nthreads,
				[&](unsigned c) { return starts[c * apart]; }, op);
			return;
		}
	}

	/* A line at a time, its neighbours in memory to neighbouring threads. */
	ahead(T, filled, tid, nthreads,
		[&](unsigned c, unsigned j) { return (bx * T + c < rows) ? B[(bx * T + c) * nx + j] : czero(); },
		[&](unsigned c, unsigned j, cplx v) { tile[(size_t)j * Q + c] = v; });

	MRLANG_SYNC();
	there_and_back(tile, Q, T, l, turns, filled, outer.centred, live, tid, nthreads,
		[&](unsigned c) { return starts[c * apart]; }, op);

	for (Walk w(filled, tid, nthreads); w.row < T; w.next())
		if (bx * T + w.row < rows)
			B[(bx * T + w.row) * nx + w.col] = tile[(size_t)w.col * Q + w.row];
}

template <class Op, class L>
MRLANG_DEVICE void inner_block(cplx* B, size_t rows, size_t nx, L l, const Outer& outer, const cplx* table, const Op& op,
		unsigned T, cplx* smem, size_t bx, unsigned tid, unsigned nthreads)
{
	cplx* const tile = staged(smem, table, l, tid, nthreads);

	inner_tile(B, rows, nx, l, outer, op, T, tile, Roots{ smem }, bx, tid, nthreads);
}

/* One line that is the whole of the data (a transform along one axis):
 * loaded through `op.load(j)`, transformed, `op.mid(g, v)` at every
 * frequency, transformed back and stored through `op.store(j, v)`, all in
 * one block. */
template <class Op, class L>
MRLANG_DEVICE void whole_block(size_t n, L l, unsigned centred, const cplx* table, const Op& op, cplx* smem, unsigned tid, unsigned nthreads)
{
	const Row Q = row_along(l.P, 1);
	const Roots turns{ smem };
	const unsigned P = l.P;
	cplx* tile = staged(smem, table, l, tid, nthreads);
	const unsigned filled = (n < P) ? (unsigned)n : P;

	for (unsigned j = tid; j < filled; j += nthreads)
		tile[(size_t)j * Q] = op.load(j);

	MRLANG_SYNC();
	there_and_back(tile, Q, 1, l, turns, filled, centred, 1, tid, nthreads, [](unsigned) { return (size_t)0; }, op);

	for (unsigned j = tid; j < filled; j += nthreads)
		op.store(j, tile[(size_t)j * Q]);
}

/* The matrix at a thread's share of the frequencies of a tile, `count`
 * coefficients side by side.  R is their number where it is known (0 where
 * not): the choice is made once, outside the loop, so that the values at a
 * frequency are in registers.  With the count read at run time inside it
 * they are an array indexed by a variable, which a card keeps in its
 * memory (268 loads and stores of it in the compiled pass). */
template <unsigned R, class Op>
MRLANG_DEVICE void middle_tile(const Op& op, cplx* tile, Row Q, unsigned many, Length l, size_t g0, unsigned centred, unsigned tid, unsigned nthreads)
{
	const unsigned count = (0 != R) ? R : many;

	for (unsigned k = tid; k < l.P; k += nthreads) {

		const unsigned f = visited(k, l.P);
		cplx* at = tile + (size_t)spot_of(l, f, centred) * Q;
		cplx v[(0 != R) ? R : MRLANG_LINES_MOST];

		MRLANG_UNROLL
		for (unsigned c = 0; c < count; c++)
			v[c] = at[c];

		op.template mixed<R>(g0 + f, v);

		MRLANG_UNROLL
		for (unsigned c = 0; c < count; c++)
			at[c] = v[c];
	}
}

template <class Op>
MRLANG_DEVICE void middle_of(const Op& op, cplx* tile, Row Q, unsigned count, Length l, size_t g0, unsigned centred, unsigned tid, unsigned nthreads)
{
	switch (count) {
	case 2: middle_tile<2>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	case 3: middle_tile<3>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	case 4: middle_tile<4>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	case 5: middle_tile<5>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	case 6: middle_tile<6>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	case 7: middle_tile<7>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	case 8: middle_tile<8>(op, tile, Q, count, l, g0, centred, tid, nthreads); return;
	default: middle_tile<0>(op, tile, Q, count, l, g0, centred, tid, nthreads);
	}
}

/* The innermost pass with a matrix across `count` coefficients, `apart`
 * from one another: a block holds the coefficients' lines of T rows (one in a pass)
 * side by side, transforms them, applies `op.mix(g, v)` to the `count` values at
 * each frequency, and transforms them back.  The exchange in shared memory
 * is bartorch's (paired_rank.cu, `fused`), with the number of coefficients
 * read at run time. */
template <class Op, class L>
MRLANG_DEVICE void mixed_tile(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, L l, const Outer& outer, const Op& op,
		unsigned T, cplx* tile, const Roots& turns, size_t bx, unsigned tid, unsigned nthreads)
{
	const unsigned all = count * T;
	const Row Q = row_along(l.P, all);
	const unsigned P = l.P;
	const unsigned filled = (nx < P) ? (unsigned)nx : P;
	const size_t row = bx * T;

	for (unsigned t = 0; t < T; t++)
		for (unsigned c = 0; c < count; c++)
			for (unsigned j = tid; j < filled; j += nthreads)
				tile[(size_t)j * Q + t * count + c] = (row + t < rows) ? B[c * apart + (row + t) * nx + j] : czero();

	MRLANG_SYNC();
	forward(tile, Q, all, l, turns, filled, tid, nthreads);

	for (unsigned t = 0; (t < T) && (row + t < rows); t++)
		middle_of(op, tile + t * count, Q, count, l, natural(outer, row + t) * P, outer.centred, tid, nthreads);

	MRLANG_SYNC();
	inverse(tile, Q, all, l, turns, filled, tid, nthreads);

	for (unsigned t = 0; (t < T) && (row + t < rows); t++)
		for (unsigned c = 0; c < count; c++)
			for (unsigned j = tid; j < filled; j += nthreads)
				B[c * apart + (row + t) * nx + j] = tile[(size_t)j * Q + t * count + c];
}

template <class Op, class L>
MRLANG_DEVICE void mixed_block(cplx* B, size_t nx, unsigned count, size_t apart, L l, const Outer& outer, const cplx* table,
		const Op& op, cplx* smem, size_t row, unsigned tid, unsigned nthreads)
{
	cplx* const tile = staged(smem, table, l, tid, nthreads);

	mixed_tile(B, row + 1, nx, count, apart, l, outer, op, 1, tile, Roots{ smem }, row, tid, nthreads);
}

/* The same with the middle of that row: where the matrix is kept as a run a line
 * (`Row` in EmitLines.cpp) it is that line's, and a line with nothing gives zeros. */
template <class Op, class L>
MRLANG_DEVICE auto mixed_row(cplx* B, size_t nx, unsigned count, size_t apart, L l, const Outer& outer, const cplx* table,
		const Op& op, cplx* smem, size_t row, unsigned tid, unsigned nthreads, int) -> decltype(op.of_row(row), void())
{
	const auto line = op.of_row(natural(outer, row));

	if (!line.empty()) {

		mixed_block(B, nx, count, apart, l, outer, table, line, smem, row, tid, nthreads);
		return;
	}

	for (unsigned c = 0; c < count; c++)
		for (size_t j = tid; j < nx; j += nthreads)
			B[c * apart + row * nx + j] = czero();
}

template <class Op, class L>
MRLANG_DEVICE void mixed_row(cplx* B, size_t nx, unsigned count, size_t apart, L l, const Outer& outer, const cplx* table,
		const Op& op, cplx* smem, size_t row, unsigned tid, unsigned nthreads, long)
{
	mixed_block(B, nx, count, apart, l, outer, table, op, smem, row, tid, nthreads);
}

/* A pointer of image k where those of image 0 and 1 are `a` and `b`. */
template <class T>
MRLANG_DEVICE void stepped(T*& to, const T* a, const T* b, size_t k)
{
	to += (ptrdiff_t)k * (b - a);
}

template <class T>
MRLANG_DEVICE void stepped(const T*& to, const T* a, const T* b, size_t k)
{
	to += (ptrdiff_t)k * (b - a);
}

/* The same for weights of whatever kind. */
MRLANG_DEVICE void stepped(const void*& to, const void* a, const void* b, size_t k)
{
	to = (const char*)to + (ptrdiff_t)k * ((const char*)b - (const char*)a);
}

/* Flat images of many slices, frames, coils and coefficients go through a pass
 * in one launch, `ops.item(i)` the operation of image i.  With a launch for each
 * a stack of 64 slices of 192^2, 6 coils, rank 4, took 3456 a product: 50 ms on
 * the A40, against 29 as one volume.
 *
 * Blocks that follow one another are at the same place of images that read the same
 * arrays -- of all coils, which share the image, and of all coefficients, which
 * share the map; in the middle, of every image, as all share the function -- so
 * that these come from the card's memory once and then from its cache.  On the way
 * back a block goes through the coils itself: what it adds to is still in the cache. */
struct Images {

	unsigned count, items, coils;	/* image (c * items + f) * count + b */
};

#if !defined(MRLANG_LINES_LIBRARY) && !defined(MRLANG_LINES_DX)
#define MRLANG_LINES_MANY

/* The places of the working memory that a launch fills: some 10 us have to be
 * little beside it. */
#ifndef MRLANG_LINES_TOGETHER
#define MRLANG_LINES_TOGETHER mrlang::planes::LAUNCH
#endif

/* The coils and items that go together (planes.h). */
inline mrlang::planes::Batch together(size_t held, size_t count, size_t wide, size_t coils, size_t items)
{
	return mrlang::planes::together(held, count, wide, coils, items, MRLANG_LINES_TOGETHER);
}
#endif

/* A straight copy between two passes. */
struct Plain {

	const cplx* src;
	cplx* dst;

	MRLANG_DEVICE cplx load(size_t g) const { return src[g]; }
	MRLANG_DEVICE void store(size_t g, cplx v) const { dst[g] = v; }
};

#ifdef __CUDACC__

/* The registers a kernel with a transform may take, for each of its threads: a
 * kernel has as many as its hungriest stage, whichever length it is given.
 * The stage of a factor of 31 would like 127.  At 96 one more block of 128 threads
 * fits a processor, but that stage keeps numbers on the stack: on an A40 a rotation of
 * 32 x 432 x 496 took 2.48 ms so and takes 2.12, the short transform of a fold 0.243
 * and 0.222, with the same memory.  Without it 64 are enough for everything
 * (ptxas -v, sm_86).  cuFFTDx's kernels take 40 to 72. */
#ifdef __maxnreg__
#define MRLANG_REGISTERS(L) __maxnreg__((std::is_same<L, Heavy>::value ? 128 : 64))
#else
#define MRLANG_REGISTERS(L)
#endif

template <class Op, class L>
__global__ MRLANG_REGISTERS(L) void strided_kernel(Geom m, L l, const cplx* table, Op op, int fwd, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	strided_block(m, l, table, op, 0 != fwd, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* Without the limit of registers: with it the middle of wave encoding took 4.27 ms for
 * 3.84 (A40, 256 of 64 x 256 x 768, 8 coils). */
template <class In, class Out, class L>
__global__ void turned_kernel(Geom m, L l, const cplx* table, In in, Out out, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	turned_block(m, l, table, in, out, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Op, class L>
__global__ MRLANG_REGISTERS(L) void inner_kernel(cplx* B, size_t rows, size_t nx, L l, Outer outer, const cplx* table, Op op, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	inner_block(B, rows, nx, l, outer, table, op, T, reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <class Ops, class L>
__global__ MRLANG_REGISTERS(L) void strided_many_kernel(Geom m, L l, const cplx* table, Ops ops, Images all, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const unsigned c = blockIdx.x / all.count, b = blockIdx.x - c * all.count;
	const size_t i = (size_t)(c * all.items + blockIdx.z) * all.count + b;
	strided_block(m, l, table, ops.item(i), true, T, reinterpret_cast<cplx*>(smem), blockIdx.y, 0, threadIdx.x, blockDim.x);
}

/* Back, the coils of an image one after the other. */
template <class Ops, class L>
__global__ MRLANG_REGISTERS(L) void strided_added_kernel(Geom m, L l, const cplx* table, Ops ops, Images all, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t i = (size_t)blockIdx.z * all.count + blockIdx.x;

	for (unsigned c = 0; c < all.coils; c++) {

		if (c > 0)
			MRLANG_SYNC();

		strided_block(m, l, table, ops.item(i + (size_t)c * all.items * all.count, c + 1 == all.coils), false, T,
				reinterpret_cast<cplx*>(smem), blockIdx.y, 0, threadIdx.x, blockDim.x, i * gridDim.y);
	}
}

template <class Ops, class L>
__global__ MRLANG_REGISTERS(L) void inner_many_kernel(size_t rows, size_t nx, L l, Outer outer, const cplx* table, Ops ops, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const auto op = ops.item(blockIdx.x);
	inner_block(op.r.buf[0], rows, nx, l, outer, table, op, T, reinterpret_cast<cplx*>(smem), blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Ops, class L>
__global__ MRLANG_REGISTERS(L) void mixed_many_kernel(size_t nx, unsigned count, size_t apart, L l, Outer outer, const cplx* table, Ops ops)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const auto op = ops.item(blockIdx.x);
	mixed_block(op.r.buf[0], nx, count, apart, l, outer, table, op, reinterpret_cast<cplx*>(smem), blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Op, class L>
__global__ MRLANG_REGISTERS(L) void row_kernel(size_t rows, size_t plane, L l, const cplx* table, Op op, int fwd, unsigned centred, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	row_block(rows, plane, l, table, op, 0 != fwd, centred, T, reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x);
}

template <class Op, class L>
__global__ MRLANG_REGISTERS(L) void whole_kernel(size_t n, L l, unsigned centred, const cplx* table, Op op)
{
	extern __shared__ __align__(16) unsigned char smem[];
	whole_block(n, l, centred, table, op, reinterpret_cast<cplx*>(smem), threadIdx.x, blockDim.x);
}

template <class Op, class L>
__global__ MRLANG_REGISTERS(L) void mixed_kernel(cplx* B, size_t nx, unsigned count, size_t apart, L l, Outer outer, const cplx* table, Op op)
{
	extern __shared__ __align__(16) unsigned char smem[];
	mixed_row(B, nx, count, apart, l, outer, table, op, reinterpret_cast<cplx*>(smem), blockIdx.x, threadIdx.x, blockDim.x, 0);
}

template <class Op>
__global__ void each_kernel(size_t count, Op op)
{
	const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (g < count)
		op.store(g, op.load(g));
}

/* What is asked of the card's memory of launches (support.cu). */
struct Asked {

	unsigned long long launch;
	int what[4];	/* kind, length, coefficients, lines: for people */
	cudaStream_t stream;
};

/* The blocks of a launch where they were found on this card; `b`, by the rule, is left
 * as it is otherwise.  A launch nobody has asked about yet is noted for the caller
 * (mrlang_lines_news).  One that is being watched gets the blocks to try, from the
 * climb that `start` makes; true: `timed` is to follow behind the launch. */
bool found(const Asked& a, Blocks* b, const std::function<Climb(void)>& start);
void timed(const Asked& a);

/* No transform: every place loaded and stored, as a transform along one
 * axis has its line brought in and taken out. */
#ifndef MRLANG_LINES_DX

/* Processors of the current card (support.cu). */
unsigned processors(void);

/* Lines to a block for `lines` of them in a launch.  Of a small image a wide
 * tile makes fewer blocks than the card runs at once, two to a processor, and
 * the pass is done no sooner than one of them: it is narrowed, to four, until
 * there are five for every two processors.  A40 (84 of them), 64 coils, rank
 * 4, 2-D, ns a point with 16, 8 and 4 lines: 256^2 0.89, 0.59, 0.47; 320^2
 * 0.66, 0.48, 0.41; 384^2 -, 0.40, 0.36; from 448^2 on four gain nothing
 * (bench/line_lengths.py). */
inline unsigned spread(unsigned T, size_t lines, unsigned asked)
{
	while ((0 == asked) && (T > 4) && (2 * lines < (size_t)5 * processors() * T))
		T /= 2;

	return T;
}

/* What the driver's compiler made of a kernel: the most threads a block may
 * have (a large kernel may take more registers than a full block has), and
 * the registers of a thread, 0 where it does not say. */
struct Room {

	unsigned most;
	int registers;
};

template <class Kernel>
Room room_of(Kernel kernel)
{
	cudaFuncAttributes can;

	if (cudaSuccess != cudaFuncGetAttributes(&can, kernel)) {

		cudaGetLastError();
		return Room{ 256, 0 };
	}

	return Room{ (unsigned)can.maxThreadsPerBlock, can.numRegs };
}

/* What a processor of the current card holds (support.cu). */
mrlang_limits limits(void);

/* The threads of a block that holds `shared` bytes: as many as fill a
 * processor together with the other blocks it has shared memory for, two at
 * least, so that one works while another waits.  128 to 512.
 *
 * An A40 with kernels of 96 registers has room for 21 warps, and for two
 * blocks of 16 lines of 256 or of 320: 320 threads, which were the best there
 * at nine lengths of ten (bench/line_lengths.py), up to 22 % faster than the
 * 128 and 256 found on an RTX 4060 with an earlier transform. */
inline unsigned filling(int registers, size_t shared)
{
	const mrlang_limits l = limits();
	int warps = mrlang_warps_fit(l, registers);
	int blocks = mrlang_shared_blocks(l, shared);

	warps = (warps < l.warps) ? warps : l.warps;
	blocks = (blocks < 2) ? 2 : ((blocks < l.blocks) ? blocks : l.blocks);

	const int each = warps / blocks;

	return MRLANG_WARP * (unsigned)((each < 4) ? 4 : ((each > 16) ? 16 : each));
}

#ifdef _MSC_VER
#define MRLANG_WHO __FUNCSIG__
#else
#define MRLANG_WHO __PRETTY_FUNCTION__
#endif

/* The blocks of the launch that follows, by the rule or as found on this card.
 * While they are being found the launch is timed, until this goes out of scope.
 * `who` and the sizes tell it from others.  In one place for all kernels (blocks.cu):
 * written into each of them it was 3 % of the library. */
class Launch {

public:

	unsigned threads, lines;

	Launch(const char* who, std::initializer_list<unsigned long long> sizes, unsigned kind, unsigned P, unsigned count, size_t all, Room room, cudaStream_t s);
	~Launch();
	Launch(const Launch&) = delete;

private:

	Asked asked;
	bool times = false;
};

/* `launch` with the length as the kind that has kernels of its own.  One kernel
 * for all lengths at 64 registers makes the library half as large, and was 6 to
 * 16 % slower on an A40. */
template <class Launch>
bool by_length(const Length& l, Launch launch)
{
	if (is_light(l))
		return launch(Light{ l });

	if (is_wide(l))
		return launch(Wide{ l });

	return launch(Heavy{ l });
}

#endif

template <class Op>
bool pass_each(size_t count, Op op, cudaStream_t stream)
{
	const unsigned threads = threads_for(256);

	each_kernel<Op><<<(unsigned)((count + threads - 1) / threads), threads, 0, stream>>>(count, op);
	return true;
}

#ifdef MRLANG_LINES_DX
template <class Op>
bool dx_row(size_t rows, size_t plane, Length l, Op op, cudaStream_t stream, bool fwd, unsigned centred);
#endif

#ifndef MRLANG_LINES_DX
template <class Op, class L>
bool launch_row(size_t rows, size_t plane, L l, Op op, cudaStream_t stream, bool fwd, unsigned centred)
{
	static const Room room = room_of(row_kernel<Op, L>);
	const Launch b(MRLANG_WHO, { l.P, rows, fwd }, PASS_INNER, l.P, 1, rows, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;
	row_kernel<Op, L><<<(unsigned)((rows + T - 1) / T), b.threads, shared_of(l.P, T, b.threads), stream>>>(rows, plane, l, table, op, fwd ? 1 : 0, centred, T);
	return true;
}
#endif

template <class Op>
bool pass_row(size_t rows, size_t plane, Length l, Op op, cudaStream_t stream, bool fwd, unsigned centred)
{
#ifdef MRLANG_LINES_DX
	return dx_row(rows, plane, l, op, stream, fwd, centred);
#else
	return by_length(l, [&] (auto l) { return launch_row<Op>(rows, plane, l, op, stream, fwd, centred); });
#endif
}

template <class Op>
bool pass_whole(size_t n, Length l, unsigned centred, Op op, cudaStream_t stream)
{
#ifdef MRLANG_LINES_DX
	return false;
#else
	const cplx* table = twiddles(l.P);

	if ((nullptr == table) || (shared_of(l.P, 1) > MRLANG_LINES_SHARED))
		return false;

	l.bare = tune().bare;
	return by_length(l, [&] (auto l) {

		whole_kernel<Op, decltype(l)><<<1, threads_for(l.P), shared_of(l.P, 1, threads_for(l.P)), stream>>>(n, l, centred, table, op);
		return true;
	});
#endif
}

#ifdef MRLANG_LINES_DX

/*
 * For comparison only, never shipped (tools/build_lines.py --dx P): the
 * same passes with cuFFTDx as the transform of a line, at the one length
 * the library is compiled for.  The staging is octet.cu's `strided` and
 * `along_x`, as in the first version of this file; the functors are the
 * compiler's, unchanged.  Other lengths, and a matrix in the middle, are
 * answered with false, and the plain kernel runs.
 */
} // namespace mrlang_lines

#include <cufftdx.hpp>

namespace mrlang_lines MRLANG_LOCAL {

#ifndef MRLANG_LINES_SM
#define MRLANG_LINES_SM 890
#endif

namespace dx {

template <unsigned P, cufftdx::fft_direction D, unsigned F>
using FFT1 = decltype(cufftdx::Size<P>() + cufftdx::Precision<float>() + cufftdx::Type<cufftdx::fft_type::c2c>()
		+ cufftdx::Direction<D>() + cufftdx::FFTsPerBlock<F>() + cufftdx::SM<MRLANG_LINES_SM>() + cufftdx::Block());

using value = typename FFT1<MRLANG_LINES_DX, cufftdx::fft_direction::forward, 1>::value_type;

constexpr size_t cmax(size_t a, size_t b) { return (a > b) ? a : b; }

constexpr unsigned rows_per_block = 2;	/* octet.cu: four and eight measured slower */

/* What a length's blocks are made of. */
template <unsigned P>
struct Shape {

	static constexpr unsigned tile = (sizeof(cplx) * P * 17 <= MRLANG_LINES_SHARED) ? 16 : ((sizeof(cplx) * P * 9 <= MRLANG_LINES_SHARED) ? 8 : 4);
	static constexpr unsigned pitch = tile + 1;

	using LF = FFT1<P, cufftdx::fft_direction::forward, tile>;
	using LI = FFT1<P, cufftdx::fft_direction::inverse, tile>;
	static constexpr size_t lines_smem = cmax(sizeof(cplx) * P * pitch, cmax(LF::shared_memory_size, LI::shared_memory_size));

	using RF = FFT1<P, cufftdx::fft_direction::forward, rows_per_block>;
	using RI = FFT1<P, cufftdx::fft_direction::inverse, rows_per_block>;
	static constexpr size_t rows_smem = cmax(RF::shared_memory_size, RI::shared_memory_size);
};

__device__ inline value zero(void) { value z; z.x = 0.f; z.y = 0.f; return z; }

template <unsigned P, class FFT, class Op>
__global__ void __launch_bounds__(FFT::max_threads_per_block) strided(Geom m, Op op)
{
	constexpr unsigned T = Shape<P>::tile;
	constexpr unsigned Q = Shape<P>::pitch;

	extern __shared__ __align__(16) unsigned char smem[];
	value* held = reinterpret_cast<value*>(smem);

	const size_t x0 = (size_t)blockIdx.x * T;
	const size_t in = x0 + (size_t)blockIdx.y * m.O_in;
	const size_t out = x0 + (size_t)blockIdx.y * m.O_out;
	const unsigned tid = threadIdx.x + threadIdx.y * FFT::block_dim.x;
	const unsigned nthreads = FFT::block_dim.x * FFT::block_dim.y;

	for (unsigned k = tid; k < m.n_in * T; k += nthreads) {

		unsigned c = k % T, j = k / T;
		cplx v = (x0 + c < m.nx) ? signed_at(load_at(op, in + (size_t)j * m.S_in + c, j, blockIdx.y, (unsigned)(x0 + c), 0), j, m.centred) : czero();
		held[j * Q + c].x = v.x;
		held[j * Q + c].y = v.y;
	}

	__syncthreads();

	value r[FFT::storage_size];

#pragma unroll
	for (unsigned i = 0; i < FFT::storage_size; i++) {

		unsigned e = threadIdx.x + i * FFT::stride;
		r[i] = ((i < FFT::elements_per_thread) && (e < m.n_in)) ? held[e * Q + threadIdx.y] : zero();
	}

	__syncthreads();
	FFT().execute(r, smem);
	__syncthreads();

#pragma unroll
	for (unsigned i = 0; i < FFT::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * FFT::stride;

		if (e < m.n_out)
			held[e * Q + threadIdx.y] = r[i];
	}

	__syncthreads();

	double sum = 0.;

	for (unsigned k = tid; k < m.n_out * T; k += nthreads) {

		unsigned c = k % T, j = k / T;

		if (x0 + c < m.nx) {

			cplx v;
			v.x = held[j * Q + c].x;
			v.y = held[j * Q + c].y;
			sum += store_at(op, out + (size_t)j * m.S_out + c, signed_at(v, j, m.centred), j, blockIdx.y, (unsigned)(x0 + c), 0);
		}
	}

	total_at(op, sum, smem, blockIdx.x + (size_t)blockIdx.y * gridDim.x, tid, nthreads, 0);
}

/* A transform alone along the innermost axis (`row_block`). */
template <unsigned P, class FFT, class Op>
__global__ void __launch_bounds__(FFT::max_threads_per_block) row(size_t rows, size_t plane, unsigned centred, Op op)
{
	extern __shared__ __align__(16) unsigned char smem[];

	const size_t at = (size_t)blockIdx.x * rows_per_block + threadIdx.y;
	const RowAt where(at, plane);
	const bool live = at < rows;

	value r[FFT::storage_size];

#pragma unroll
	for (unsigned i = 0; i < FFT::storage_size; i++) {

		unsigned e = threadIdx.x + i * FFT::stride;

		r[i] = zero();

		if (live && (i < FFT::elements_per_thread) && (e < P)) {

			cplx v = signed_at(load_at(op, at * P + e, where.z, where.y, e, 0), e, centred);
			r[i].x = v.x;
			r[i].y = v.y;
		}
	}

	FFT().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < FFT::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * FFT::stride;

		if (live && (e < P)) {

			cplx v;
			v.x = r[i].x;
			v.y = r[i].y;
			(void)store_at(op, at * P + e, signed_at(v, e, centred), where.z, where.y, e, 0);
		}
	}
}

template <unsigned P, class Op>
__global__ void __launch_bounds__(Shape<P>::RF::max_threads_per_block) inner(cplx* B, size_t rows, size_t nx, Length l, Outer outer, Op op)
{
	using RF = typename Shape<P>::RF;
	using RI = typename Shape<P>::RI;

	extern __shared__ __align__(16) unsigned char smem[];

	const size_t row = (size_t)blockIdx.x * rows_per_block + threadIdx.y;
	const bool live = row < rows;
	const cplx* line = B + row * nx;
	const size_t g0 = live ? natural(outer, row) * P : 0;

	value r[RF::storage_size];

#pragma unroll
	for (unsigned i = 0; i < RF::storage_size; i++) {

		unsigned e = threadIdx.x + i * RF::stride;

		r[i] = zero();

		if (live && (i < RF::elements_per_thread) && (e < nx)) {

			r[i].x = line[e].x;
			r[i].y = line[e].y;
		}
	}

	RF().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < RF::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * RF::stride;

		if (live && (e < P)) {

			cplx v;
			v.x = r[i].x;
			v.y = r[i].y;
			v = op.mid(g0 + place(l, e, outer.centred), v);
			r[i].x = v.x;
			r[i].y = v.y;
		}
	}

	__syncthreads();
	RI().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < RI::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * RI::stride;

		if (live && (e < nx)) {

			cplx v;
			v.x = r[i].x;
			v.y = r[i].y;
			B[row * nx + e] = v;
		}
	}
}

/* The innermost pass with a matrix across the coefficients: bartorch's
 * `fused` (src/csrc/ops/paired_rank.cu) with the compiler's functor in the
 * place of its function read.  The coefficients' lines of a row are read
 * where they lie into registers, transformed there, exchanged through
 * shared memory only for the matrix, which runs through the function as it
 * lies in memory, transformed back in registers and stored once.  The rank
 * is compiled in (MRLANG_LINES_DX_RANK), as there. */
constexpr unsigned R = MRLANG_LINES_DX_RANK;

template <unsigned P>
struct Mixed {

	using XF = FFT1<P, cufftdx::fft_direction::forward, R>;
	using XI = FFT1<P, cufftdx::fft_direction::inverse, R>;
	static constexpr size_t smem = cmax(sizeof(cplx) * R * P, cmax(XF::shared_memory_size, XI::shared_memory_size));
};

template <unsigned P, class Op>
__device__ __forceinline__ void mixed_block(cplx* B, size_t nx, size_t apart, Length l, Outer outer, Op op, unsigned char* smem)
{
	using XF = typename Mixed<P>::XF;
	using XI = typename Mixed<P>::XI;

	value* exch = reinterpret_cast<value*>(smem);

	const unsigned f = threadIdx.y;
	const unsigned tid = threadIdx.x + threadIdx.y * XF::block_dim.x;
	const unsigned nthreads = XF::block_dim.x * XF::block_dim.y;
	const size_t row = blockIdx.x;
	cplx* line = B + (size_t)f * apart + row * nx;
	const size_t g0 = natural(outer, row) * P;

	value r[XF::storage_size];

#pragma unroll
	for (unsigned i = 0; i < XF::storage_size; i++) {

		unsigned e = threadIdx.x + i * XF::stride;

		r[i] = zero();

		if ((i < XF::elements_per_thread) && (e < nx)) {

			r[i].x = line[e].x;
			r[i].y = line[e].y;
		}
	}

	XF().execute(r, smem);
	__syncthreads();

#pragma unroll
	for (unsigned i = 0; i < XF::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * XF::stride;

		if (e < P)
			exch[f * P + e] = r[i];
	}

	__syncthreads();

	/* k runs through the function as it lies in memory. */
	for (unsigned k = tid; k < P; k += nthreads) {

		const unsigned e = spot_of(l, k, outer.centred);
		cplx v[MRLANG_LINES_MOST];

#pragma unroll
		for (unsigned c = 0; c < R; c++) {

			v[c].x = exch[c * P + e].x;
			v[c].y = exch[c * P + e].y;
		}

		op.template mixed<R>(g0 + k, v);

#pragma unroll
		for (unsigned c = 0; c < R; c++) {

			exch[c * P + e].x = v[c].x;
			exch[c * P + e].y = v[c].y;
		}
	}

	__syncthreads();

#pragma unroll
	for (unsigned i = 0; i < XI::storage_size; i++) {

		unsigned e = threadIdx.x + i * XI::stride;

		r[i] = ((i < XI::elements_per_thread) && (e < P)) ? exch[f * P + e] : zero();
	}

	__syncthreads();
	XI().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < XI::elements_per_thread; i++) {

		unsigned e = threadIdx.x + i * XI::stride;

		if (e < nx) {

			cplx v;
			v.x = r[i].x;
			v.y = r[i].y;
			line[e] = v;
		}
	}
}

/* With the middle of the row, as outside (`mixed_row`). */
template <unsigned P, class Op>
__device__ __forceinline__ auto mixed_row(cplx* B, size_t nx, size_t apart, Length l, Outer outer, Op op, unsigned char* smem, int)
		-> decltype(op.of_row(nx), void())
{
	using XF = typename Mixed<P>::XF;

	const auto line = op.of_row(natural(outer, blockIdx.x));

	if (!line.empty()) {

		mixed_block<P>(B, nx, apart, l, outer, line, smem);
		return;
	}

	for (size_t j = threadIdx.x; j < nx; j += XF::block_dim.x)
		B[threadIdx.y * apart + blockIdx.x * nx + j] = czero();
}

template <unsigned P, class Op>
__device__ __forceinline__ void mixed_row(cplx* B, size_t nx, size_t apart, Length l, Outer outer, Op op, unsigned char* smem, long)
{
	mixed_block<P>(B, nx, apart, l, outer, op, smem);
}

template <unsigned P, class Op>
__global__ void __launch_bounds__(Mixed<P>::XF::max_threads_per_block) mixed(cplx* B, size_t nx, size_t apart, Length l, Outer outer, Op op)
{
	extern __shared__ __align__(16) unsigned char smem[];

	mixed_row<P>(B, nx, apart, l, outer, op, smem, 0);
}

} // namespace dx

template <class Op>
bool pass(const Geom& m, Length l, Op op, cudaStream_t stream, size_t rows, bool fwd)
{
	switch (l.P) {
#define MRLANG_LINES_DX_CASE(N) \
	case N: { \
		using S = dx::Shape<N>; \
		dim3 grid((unsigned)((m.nx + S::tile - 1) / S::tile), (unsigned)rows); \
		if (fwd) \
			dx::strided<N, typename S::LF, Op><<<grid, S::LF::block_dim, S::lines_smem, stream>>>(m, op); \
		else \
			dx::strided<N, typename S::LI, Op><<<grid, S::LI::block_dim, S::lines_smem, stream>>>(m, op); \
		return true; \
	}
	MRLANG_LINES_DX_SIZES(MRLANG_LINES_DX_CASE)
#undef MRLANG_LINES_DX_CASE
	default:
		return false;
	}
}

/* The two passes: here one after the other. */
template <class In, class Out>
bool pass_turned(const Geom& m, Length l, In in, Out out, cudaStream_t stream, size_t rows)
{
	return pass(m, l, in, stream, rows, true) && pass(m, l, out, stream, rows, false);
}

template <class Op>
bool dx_row(size_t rows, size_t plane, Length l, Op op, cudaStream_t stream, bool fwd, unsigned centred)
{
	switch (l.P) {
#define MRLANG_LINES_DX_CASE(N) \
	case N: { \
		using S = dx::Shape<N>; \
		const unsigned blocks = (unsigned)((rows + dx::rows_per_block - 1) / dx::rows_per_block); \
		if (fwd) \
			dx::row<N, typename S::RF, Op><<<blocks, S::RF::block_dim, S::rows_smem, stream>>>(rows, plane, centred, op); \
		else \
			dx::row<N, typename S::RI, Op><<<blocks, S::RI::block_dim, S::rows_smem, stream>>>(rows, plane, centred, op); \
		return true; \
	}
	MRLANG_LINES_DX_SIZES(MRLANG_LINES_DX_CASE)
#undef MRLANG_LINES_DX_CASE
	default:
		return false;
	}
}

template <class Op>
bool pass_inner(cplx* B, size_t rows, size_t nx, Length l, const Outer& outer, Op op, cudaStream_t stream)
{
	switch (l.P) {
#define MRLANG_LINES_DX_CASE(N) \
	case N: { \
		using S = dx::Shape<N>; \
		dx::inner<N, Op><<<(unsigned)((rows + dx::rows_per_block - 1) / dx::rows_per_block), S::RF::block_dim, S::rows_smem, stream>>>(B, rows, nx, l, outer, op); \
		return true; \
	}
	MRLANG_LINES_DX_SIZES(MRLANG_LINES_DX_CASE)
#undef MRLANG_LINES_DX_CASE
	default:
		return false;
	}
}

template <class Op>
bool pass_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Length l, const Outer& outer, Op op, cudaStream_t stream)
{
	if (dx::R != count)
		return false;

	switch (l.P) {
#define MRLANG_LINES_DX_CASE(N) \
	case N: { \
		using S = dx::Mixed<N>; \
		static const bool sized = (cudaSuccess == cudaFuncSetAttribute(dx::mixed<N, Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)S::smem)); \
		if (!sized) \
			return false; \
		dx::mixed<N, Op><<<(unsigned)rows, S::XF::block_dim, S::smem, stream>>>(B, nx, apart, l, outer, op); \
		return true; \
	}
	MRLANG_LINES_DX_SIZES(MRLANG_LINES_DX_CASE)
#undef MRLANG_LINES_DX_CASE
	default:
		return false;
	}
}

#else /* mrlang's own transform */

/* The launch of a pass for one kind of length: a function of its own, so that a unit can
 * be compiled in parts (MRLANG_KINDS below). */

template <class Op, class L>
bool launch_strided(const Geom& m, L l, Op op, cudaStream_t stream, size_t rows, bool fwd)
{
	static const Room room = room_of(strided_kernel<Op, L>);
	const Launch b(MRLANG_WHO, { l.P, m.nx, rows, m.S_in, m.n_in, m.n_out, fwd }, PASS_STRIDED, l.P, 1, m.nx * rows, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	dim3 grid((unsigned)((m.nx + T - 1) / T), (unsigned)rows);
	strided_kernel<Op, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(m, l, table, op, fwd ? 1 : 0, T);
	return true;
}

template <class Op>
bool pass(const Geom& m, Length l, Op op, cudaStream_t stream, size_t rows, bool fwd)
{
	return by_length(l, [&] (auto l) { return launch_strided<Op>(m, l, op, stream, rows, fwd); });
}

template <class Op, class L>
bool launch_inner(cplx* B, size_t rows, size_t nx, L l, const Outer& outer, Op op, cudaStream_t stream)
{
	static const Room room = room_of(inner_kernel<Op, L>);
	const Launch b(MRLANG_WHO, { l.P, rows, nx }, PASS_INNER, l.P, 1, rows, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;
	inner_kernel<Op, L><<<(unsigned)((rows + T - 1) / T), b.threads, shared_of(l.P, T, b.threads), stream>>>(B, rows, nx, l, outer, table, op, T);
	return true;
}

template <class Two, class L>
bool launch_turned(const Geom& m, L l, typename Two::In in, typename Two::Out out, cudaStream_t stream, size_t rows)
{
	static const Room room = room_of(turned_kernel<typename Two::In, typename Two::Out, L>);
	const Launch b(MRLANG_WHO, { l.P, m.nx, rows, m.S_in }, PASS_STRIDED, l.P, 1, m.nx * rows, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	dim3 grid((unsigned)((m.nx + T - 1) / T), (unsigned)rows);
	turned_kernel<typename Two::In, typename Two::Out, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(m, l, table, in, out, T);
	return true;
}

template <class In, class Out>
bool pass_turned(const Geom& m, Length l, In in, Out out, cudaStream_t stream, size_t rows)
{
	return by_length(l, [&] (auto l) { return launch_turned<Both<In, Out>>(m, l, in, out, stream, rows); });
}

template <class Op>
bool pass_inner(cplx* B, size_t rows, size_t nx, Length l, const Outer& outer, Op op, cudaStream_t stream)
{
	return by_length(l, [&] (auto l) { return launch_inner<Op>(B, rows, nx, l, outer, op, stream); });
}

template <class Op, class L>
bool launch_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, L l, const Outer& outer, Op op, cudaStream_t stream)
{
	const cplx* table = twiddles(l.P);
	static const Room room = room_of(mixed_kernel<Op, L>);

	const Launch b(MRLANG_WHO, { l.P, rows, nx, count }, PASS_MIXED, l.P, count, rows * count, room, stream);

	l.bare = tune().bare;
	mixed_kernel<Op, L><<<(unsigned)rows, b.threads, shared_of(l.P, count, b.threads), stream>>>(B, nx, count, apart, l, outer, table, op);
	return true;
}

template <class Op>
bool pass_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Length l, const Outer& outer, Op op, cudaStream_t stream)
{
	if ((nullptr == twiddles(l.P)) || (count > MRLANG_LINES_MOST) || (shared_of(l.P, count) > MRLANG_LINES_SHARED))
		return false;

	return by_length(l, [&] (auto l) { return launch_mixed<Op>(B, rows, nx, count, apart, l, outer, op, stream); });
}

template <class Ops, class L>
bool launch_strided_many(const Geom& m, L l, Ops ops, cudaStream_t stream, Images all)
{
	static const Room room = room_of(strided_many_kernel<Ops, L>);
	const size_t many = (size_t)all.count * all.items * all.coils;
	const Launch b(MRLANG_WHO, { l.P, m.nx, many, m.S_in, m.n_in, m.n_out, 1 }, PASS_STRIDED, l.P, 1, m.nx * many, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	dim3 grid(all.count * all.coils, (unsigned)((m.nx + T - 1) / T), all.items);
	strided_many_kernel<Ops, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(m, l, table, ops, all, T);
	return true;
}

template <class Ops>
bool pass_many(const Geom& m, Length l, Ops ops, cudaStream_t stream, Images all)
{
	return by_length(l, [&] (auto l) { return launch_strided_many<Ops>(m, l, ops, stream, all); });
}

template <class Ops, class L>
bool launch_strided_added(const Geom& m, L l, Ops ops, cudaStream_t stream, Images all)
{
	static const Room room = room_of(strided_added_kernel<Ops, L>);
	const size_t many = (size_t)all.count * all.items;
	const Launch b(MRLANG_WHO, { l.P, m.nx, many, m.S_in, m.n_in, m.n_out, all.coils }, PASS_STRIDED, l.P, 1, m.nx * many, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	dim3 grid(all.count, (unsigned)((m.nx + T - 1) / T), all.items);
	strided_added_kernel<Ops, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(m, l, table, ops, all, T);
	return true;
}

template <class Ops>
bool pass_added(const Geom& m, Length l, Ops ops, cudaStream_t stream, Images all)
{
	return by_length(l, [&] (auto l) { return launch_strided_added<Ops>(m, l, ops, stream, all); });
}

template <class Ops, class L>
bool launch_inner_many(size_t rows, size_t nx, L l, const Outer& outer, Ops ops, cudaStream_t stream, size_t many)
{
	static const Room room = room_of(inner_many_kernel<Ops, L>);
	const Launch b(MRLANG_WHO, { l.P, rows, many, nx }, PASS_INNER, l.P, 1, rows * many, room, stream);
	const unsigned T = b.lines;
	const cplx* table = twiddles(l.P);

	if ((0 == T) || (nullptr == table))
		return false;

	l.bare = tune().bare;

	dim3 grid((unsigned)many, (unsigned)((rows + T - 1) / T));
	inner_many_kernel<Ops, L><<<grid, b.threads, shared_of(l.P, T, b.threads), stream>>>(rows, nx, l, outer, table, ops, T);
	return true;
}

template <class Ops>
bool pass_inner_many(size_t rows, size_t nx, Length l, const Outer& outer, Ops ops, cudaStream_t stream, size_t many)
{
	return by_length(l, [&] (auto l) { return launch_inner_many<Ops>(rows, nx, l, outer, ops, stream, many); });
}

template <class Ops, class L>
bool launch_mixed_many(size_t rows, size_t nx, unsigned count, size_t apart, L l, const Outer& outer, Ops ops, cudaStream_t stream, size_t many)
{
	const cplx* table = twiddles(l.P);
	static const Room room = room_of(mixed_many_kernel<Ops, L>);

	l.bare = tune().bare;

	dim3 grid((unsigned)many, (unsigned)rows);
	const Launch b(MRLANG_WHO, { l.P, rows, many, nx, count }, PASS_MIXED, l.P, count, rows * many * count, room, stream);
	mixed_many_kernel<Ops, L><<<grid, b.threads, shared_of(l.P, count, b.threads), stream>>>(nx, count, apart, l, outer, table, ops);
	return true;
}

template <class Ops>
bool pass_mixed_many(size_t rows, size_t nx, unsigned count, size_t apart, Length l, const Outer& outer, Ops ops, cudaStream_t stream, size_t many)
{
	if ((nullptr == twiddles(l.P)) || (count > MRLANG_LINES_MOST) || (shared_of(l.P, count) > MRLANG_LINES_SHARED))
		return false;

	return by_length(l, [&] (auto l) { return launch_mixed_many<Ops>(rows, nx, count, apart, l, outer, ops, stream, many); });
}

#endif /* MRLANG_LINES_DX */

/* The scratch volumes of the kernels of this library, kept between calls
 * and grown as needed; mrlang_lines_release frees them. */
void* scratch(int slot, size_t bytes);

/* The stream the kernels run on: PyTorch's current one, set by the caller. */
cudaStream_t stream(void);
void before_middle(cudaStream_t s);
void after_middle(cudaStream_t s);

/* What a kernel answers when its passes are on their way: 0, or 4 where the card's driver
 * refused one.  `<<< >>>` does not say so, the error waits here: a kernel that the driver
 * cannot translate for this card would otherwise leave an image of zeros. */
inline int ran(bool ok) { return ((cudaSuccess == cudaGetLastError()) && ok) ? 0 : 4; }

#else /* the host: the same blocks, one after the other, as one thread */

/* What a kernel answers: 0, or 4 where a pass could not be launched. */
inline int ran(bool ok) { return ok ? 0 : 4; }


#ifdef MRLANG_LINES_LIBRARY

/* The host as a target of its own: the same passes with the same load,
 * middle and store, but a panel of lines gathered into a buffer that fits
 * the cache, transformed by the CPU's library a batch at a time
 * (runtime/cpu/fft.cpp), and the panels spread over the threads.  The
 * schedule of Anderson, Tamir et al., "Clinically Deployed Distributed MRI
 * Reconstruction" (arXiv 1809.04195, Algorithm 1): coils outermost, maps
 * fused into the first transforms and the function into the innermost.
 * The card's blocks run as one thread are 6 to 10 times slower than the
 * plain kernels; these panels are what a CPU wants. */

extern "C" MRLANG_SHARED void mrlang_cpu_fft_strided_f32(void* data, int64_t rank, const int64_t* shape, const int64_t* strides,
		int64_t axes_mask, int64_t forward, double scale, int64_t threads);
extern "C" MRLANG_SHARED void mrlang_parallel_for(void (*body)(void*, int64_t, int64_t), void* context, int64_t count);
extern "C" MRLANG_SHARED void mrlang_parallel_items(void (*body)(void*, int64_t, int64_t), void* context, int64_t count);
/* Working memory that is kept from call to call (runtime/cpu/scratch.cpp). */
extern "C" MRLANG_SHARED void* mrlang_take(uint64_t bytes);
extern "C" MRLANG_SHARED void mrlang_give(void* data);

/* Working memory of a thread, of the kind that is kept from call to call: what is taken anew
 * costs a fault for each of its pages. */
struct Lent {

	cplx* const p;

	explicit Lent(size_t n, bool zero = false) : p((cplx*)mrlang_take(sizeof(cplx) * n)) { if (nullptr == p) throw std::bad_alloc(); if (zero) memset((void*)p, 0, sizeof(cplx) * n); }
	~Lent() { mrlang_give(p); }
	Lent(const Lent&) = delete;
};

/* What a panel may take of the cache. */
#ifndef MRLANG_LINES_PANEL
#define MRLANG_LINES_PANEL (256 * 1024)
#endif

inline size_t panel_of(unsigned P, size_t most)
{
	size_t fit = MRLANG_LINES_PANEL / (sizeof(cplx) * P);

	if (fit < 1)
		fit = 1;

	return (fit < most) ? fit : most;
}

/* `count` lines of P side by side, each transformed. */
inline void transformed(cplx* lines, size_t count, unsigned P, bool fwd)
{
	const int64_t shape[2] = { (int64_t)count, (int64_t)P };
	const int64_t strides[2] = { (int64_t)P, 1 };

	mrlang_cpu_fft_strided_f32(lines, 2, shape, strides, 2, fwd ? 1 : 0, 1.0, 1);
}

/* An array that a thread works in, from the border of a cache line on.  A register as wide
 * as a line would else be read from two of them, every time. */
template <class T>
struct AtBorder {

	typedef T value_type;

	AtBorder(void) = default;
	template <class U>
	AtBorder(const AtBorder<U>&) {}

	T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
	void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }

	bool operator==(const AtBorder&) const { return true; }
	bool operator!=(const AtBorder&) const { return false; }
};

template <class T>
using Working = std::vector<T, AtBorder<T>>;

/* The same for what is written before it is read: nobody fills it with zeros first. */
template <class T>
struct Unset : AtBorder<T> {

	template <class U>
	struct rebind { typedef Unset<U> other; };

	Unset(void) = default;
	template <class U>
	Unset(const Unset<U>&) {}

	template <class U>
	void construct(U* p) { ::new ((void*)p) U; }
	template <class U, class... A>
	void construct(U* p, A&&... a) { ::new ((void*)p) U(std::forward<A>(a)...); }
};

/* The arrays of the run that a thread is in, in place of those that the passes keep: so several
 * threads run the same passes, each on arrays of its own (`mrlang_lines_any_places`). */
inline const std::vector<const char*>*& arrays_here(void)
{
	static thread_local const std::vector<const char*>* here = nullptr;
	return here;
}

/* f(begin, end) for parts of the items, which threads take as they get
 * through them; `once`: one part for each thread. */
template <class F>
void over_threads(size_t count, F f, bool once = false)
{
	struct Run { F& f; const std::vector<const char*>* here; } run = { f, arrays_here() };

	(once ? mrlang_parallel_for : mrlang_parallel_items)([](void* context, int64_t begin, int64_t end) {

		const Run& run = *static_cast<const Run*>(context);
		const std::vector<const char*>* const before = arrays_here();

		arrays_here() = run.here;
		run.f((size_t)begin, (size_t)end);
		arrays_here() = before;

	}, &run, (int64_t)count);
}

extern "C" MRLANG_SHARED int mrlang_max_threads(void);

/* The neighbours a panel holds of `most`, in each of `rows` rows: the panels
 * come out alike, and where they are few there is the same number for every
 * thread.  Panels of 51 columns of 320 are seven, so that two threads of four
 * wait half of the time for the others. */
inline size_t shared_panel(unsigned P, size_t most, size_t rows)
{
	const size_t threads = (size_t)mrlang_max_threads();
	const size_t fit = panel_of(P, most);
	size_t across = (most + fit - 1) / fit;

	if (rows * across < 8 * threads)
		across = ((rows * across + threads - 1) / threads * threads + rows - 1) / rows;

	const size_t even = (most + across - 1) / across;

	const size_t whole = (even + 7) / 8 * 8; /* `turned` goes 8 at a time */

	return (even >= 8 && whole <= fit) ? whole : even;
}

/* Whether `count` planes, each with `many` volumes of `held` entries, are worth
 * a thread each: they fit its cache, and none waits for the others longer than
 * a third of the time. */
inline bool side_by_side(size_t count, size_t held, size_t many, bool flat)
{
	const size_t threads = (size_t)mrlang_max_threads();

	if ((int64_t)(sizeof(cplx) * held * many) > mrlang::own_volume((int64_t)threads, (int64_t)many))
		return false;

	if (1 >= threads) /* nobody to share with: a plane at once is still faster */
		return flat;

	return 3 * count >= 2 * threads * ((count + threads - 1) / threads);
}

/* Flat images fit the cache of one core, and a pass over one is over
 * sooner than the threads have met for the next: each thread takes images
 * (of a coil, of an item) from the first pass to the last.  `f(i, dst,
 * first)` is the i-th, `first` a volume of `held` entries for its passes.
 * Where they `sum` into the same `out` entries every thread but the first
 * has some of its own, added in the order of the threads, so that the
 * answer is the same every time.
 * T1 mapping, 12 images of 192^2, 3 coils, 4 cores: 9.3 ms, against 27.5
 * with the threads inside the passes and 34 with one thread. */
template <class F>
bool planes_apart(size_t count, size_t held, cplx* dst, size_t out, bool sum, F f)
{
	std::map<size_t, std::unique_ptr<Lent>> parts;
	std::mutex guard;
	std::atomic<bool> ok{ true };

	over_threads(count, [&](size_t begin, size_t end) {

		const Lent first(held);
		cplx* to = dst;

		if (sum && (0 != begin)) {

			std::unique_ptr<Lent> mine(new Lent(out, true));

			to = mine->p;

			std::lock_guard<std::mutex> lock(guard);
			parts[begin] = std::move(mine);
		}

		for (size_t i = begin; ok && (i < end); i++)
			if (!f(i, to, first.p))
				ok = false;
	}, sum);

	if (!parts.empty())
		over_threads(out, [&](size_t begin, size_t end) {

			for (const auto& part : parts)
				for (size_t g = begin; g < end; g++)
					dst[g] = cadd(dst[g], part.second->p[g]);
		});

	return ok;
}

/* Images at their own size, a plane for each thread as above, whose answers
 * add up: into one sum, which every place receives in the order of the coils,
 * so that no thread needs a sum of its own and the answer is that of one
 * thread.  Each adds a few rows and then waits, if at all, for the coil before
 * it to have passed the next ones.  Planes are taken in order, so the one
 * waited for is at work or done, however many threads there are.
 *
 * The plain kernel, the other choice for these, holds a plane for every coil
 * it takes, no fewer than there are threads, and goes over the memory between
 * its steps: so this one is taken for images beyond a core's cache, too, and
 * where some threads find no plane.  4 cores, 4 coefficients, 512^2: 8 coils
 * 81 ms against 28, 5 coils 55 against 30, 3 coils 35 against 17. */
inline bool worth_turns(size_t planes)
{
	return 2 * planes >= (size_t)mrlang_max_threads();
}

struct Turns
{
	std::vector<std::atomic<size_t>> passed; /* coils, for each group of rows of an item */
	std::atomic<size_t> next{ 0 };
	std::atomic<bool> stop{ false };

	explicit Turns(size_t groups) : passed(groups) {}
};

struct MyTurn
{
	Turns* turns = nullptr;
	size_t coil = 0;
	size_t group = 0;

	bool wait() const
	{
		for (unsigned tries = 0; turns->passed[group].load(std::memory_order_acquire) != coil; tries++) {

			if (turns->stop.load(std::memory_order_relaxed))
				return false;

			if (tries > 1000)
				std::this_thread::yield();
		}

		return true;
	}

	void done() { turns->passed[group++].store(coil + 1, std::memory_order_release); }
};

/* One for all units of a library: they share the passes that touch it, of which the linker
 * keeps one unit's copy. */
inline thread_local MyTurn my_turn;

#ifndef MRLANG_LINES_GROUP
#define MRLANG_LINES_GROUP 32 /* rows added at a time */
#endif

/* `f(i, first)` is plane i, of coil i % coils of item i / coils, which ends in
 * `count` calls of `flat_out` for images of `rows` rows. */
template <class F>
bool planes_in_turn(size_t items, size_t coils, size_t count, size_t rows, size_t held, F f)
{
	const size_t groups = count * ((rows + MRLANG_LINES_GROUP - 1) / MRLANG_LINES_GROUP);
	const size_t threads = (size_t)mrlang_max_threads();
	const size_t planes = items * coils;
	Turns turns(items * groups);

	over_threads((planes < threads) ? planes : threads, [&](size_t, size_t) {

		Working<cplx> first(held);

		for (size_t i; !turns.stop && ((i = turns.next++) < planes);) {

			my_turn = MyTurn{ &turns, i % coils, i / coils * groups };

			if (!f(i, first.data()))
				turns.stop = true;
		}

		my_turn = MyTurn{};
	});

	return !turns.stop;
}

template <class Op>
bool pass_each(size_t count, Op op, cudaStream_t)
{
	for (size_t g = 0; g < count; g++)
		op.store(g, op.load(g));

	return true;
}

/* What a loop over neighbours does at one place touches no other place, and
 * the compiler cannot see it through the pointers of a kernel's arguments. */
#if defined(__clang__)
#define MRLANG_APART _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define MRLANG_APART _Pragma("GCC ivdep")
#else
#define MRLANG_APART
#endif

/* Lanes of a register: GCC does not take loops this short for them unasked
 * (2.1 against 0.4 ns a value).  Needs -fopenmp-simd, no OpenMP. */
#define MRLANG_LANES _Pragma("omp simd")

/* `n` neighbours from place g on, loaded or stored in one loop.  By value:
 * a copy whose address goes nowhere keeps its pointers in registers, so the
 * choices that depend on them alone are made once, before the loop. */
template <class Op>
auto load_run_of(const Op& op, size_t g, size_t n, cplx* v, int) -> decltype(op.load_many(g, n, v))
{
	op.load_many(g, n, v); /* sums over several images, an image at a time */
}

template <class Op>
void load_run_of(const Op op, size_t g, size_t n, cplx* __restrict v, long)
{
	MRLANG_APART
	for (size_t c = 0; c < n; c++)
		v[c] = op.load(g + c);
}

template <class Op>
void load_run(const Op& op, size_t g, size_t n, cplx* v)
{
	load_run_of(op, g, n, v, 0);
}

template <class Op>
auto store_run_of(const Op& op, size_t g, size_t n, const cplx* v, int) -> decltype(op.store_many(g, n, v))
{
	op.store_many(g, n, v);
}

template <class Op>
void store_run_of(const Op op, size_t g, size_t n, const cplx* __restrict v, long)
{
	MRLANG_APART
	for (size_t c = 0; c < n; c++)
		op.store(g + c, v[c]);
}

template <class Op>
void store_run(const Op& op, size_t g, size_t n, const cplx* v)
{
	store_run_of(op, g, n, v, 0);
}

/* rows x cols (lines `A` and `B` apart) turned over, a few at a time so
 * that the lines of the cache in use are few. */
inline void turned(const cplx* __restrict a, size_t A, cplx* __restrict b, size_t B, size_t rows, size_t cols)
{
	const size_t few = 8;

	for (size_t j0 = 0; j0 < rows; j0 += few)
		for (size_t c0 = 0; c0 < cols; c0 += few) {

			const size_t j1 = (j0 + few < rows) ? j0 + few : rows;
			const size_t c1 = (c0 + few < cols) ? c0 + few : cols;

			for (size_t c = c0; c < c1; c++)
				for (size_t j = j0; j < j1; j++)
					b[c * B + j] = a[j * A + c];
		}
}

/* Lines along an outer axis: a panel is some neighbouring columns of one
 * row, its lines gathered to lie one after the other. */
template <class Op>
bool pass(const Geom& m, Length l, Op op, cudaStream_t, size_t rows, bool fwd)
{
	const unsigned P = l.P;
	const size_t T = shared_panel(P, m.nx, rows);
	const size_t across = (m.nx + T - 1) / T;
	const unsigned filled = (m.n_in < P) ? m.n_in : P;

	over_threads(rows * across, [&](size_t begin, size_t end) {

		const size_t few = 8;
		Working<cplx> buf(T * P), rows8(few * T);

		for (size_t u = begin; u < end; u++) {

			const size_t by = u / across;
			const size_t x0 = (u % across) * T;
			const size_t wide = (m.nx - x0 < T) ? (m.nx - x0) : T;
			const size_t in = x0 + by * m.O_in;
			const size_t out = x0 + by * m.O_out;

			for (size_t j0 = 0; j0 < filled; j0 += few) {

				const size_t high = (filled - j0 < few) ? (filled - j0) : few;

				for (size_t j = 0; j < high; j++) {

					cplx* row = rows8.data() + j * T;

					load_run(op, in + (j0 + j) * m.S_in, wide, row);

					if (m.centred && (0 != ((j0 + j) & 1)))
						for (size_t c = 0; c < wide; c++)
							row[c] = signed_at(row[c], 1, m.centred);
				}

				turned(rows8.data(), T, buf.data() + j0, P, high, wide);
			}

			for (size_t c = 0; c < wide; c++)
				memset((void*)(buf.data() + c * P + filled), 0, sizeof(cplx) * (P - filled));

			transformed(buf.data(), wide, P, fwd);

			for (size_t j0 = 0; j0 < m.n_out; j0 += few) {

				const size_t high = (m.n_out - j0 < few) ? (m.n_out - j0) : few;

				turned(buf.data() + j0, P, rows8.data(), T, wide, high);

				for (size_t j = 0; j < high; j++) {

					cplx* row = rows8.data() + j * T;

					if (m.centred && (0 != ((j0 + j) & 1)))
						for (size_t c = 0; c < wide; c++)
							row[c] = signed_at(row[c], 1, m.centred);

					store_run(op, out + (j0 + j) * m.S_out, wide, row);
				}
			}
		}
	});

	return true;
}

/* The middle at the places `from` .. `to` of a row, which read the
 * function from `g` on.  One coefficient: a plain loop. */
template <class Op>
auto middle_run(const Op op, cplx* row, size_t, unsigned, size_t g, unsigned from, unsigned to) -> decltype(op.mid(g, row[0]), void())
{
	cplx* __restrict restrict_row = row + from;
	const unsigned n = to - from;

	MRLANG_APART
	for (unsigned e = 0; e < n; e++)
		restrict_row[e] = op.mid(g + e, restrict_row[e]);
}

/* A matrix in the middle, a sample after the other. */
template <class Op>
void mix_places(const Op& op, cplx* row, size_t S, unsigned count, size_t g, unsigned from, unsigned to, long)
{
	for (unsigned e = from; e < to; e++) {

		cplx v[MRLANG_LINES_MOST];

		for (unsigned c = 0; c < count; c++)
			v[c] = row[c * S + e];

		op.mix(g + (e - from), v);

		for (unsigned c = 0; c < count; c++)
			row[c * S + e] = v[c];
	}
}

/* Neighbours together, an entry of the matrix at a time: loops which the
 * compiler vectorizes, over runs that stay in the first cache. */
template <class Op>
auto mix_places(const Op& op, cplx* row, size_t S, unsigned, size_t g, unsigned from, unsigned to, int) -> decltype(op.mix_run(g, row, S, 1))
{
	for (unsigned e = from; e < to; e += MRLANG_LINES_RUN)
		op.mix_run(g + (e - from), row + e, S, (to - e < MRLANG_LINES_RUN) ? to - e : MRLANG_LINES_RUN);
}

template <class Op>
auto middle_run(const Op& op, cplx* row, size_t S, unsigned count, size_t g, unsigned from, unsigned to) -> decltype(op.mix(g, row), void())
{
	mix_places(op, row, S, count, g, from, to, 0);
}

/* The innermost axis: a panel is some neighbouring rows, zero-filled,
 * transformed, through the middle and back. */
template <class Op>
bool pass_inner(cplx* B, size_t rows, size_t nx, Length l, const Outer& outer, Op op, cudaStream_t)
{
	const unsigned P = l.P;
	const size_t T = panel_of(P, rows);
	const unsigned filled = (nx < P) ? (unsigned)nx : P;

	over_threads((rows + T - 1) / T, [&](size_t begin, size_t end) {

		Working<cplx> buf(T * P);

		for (size_t u = begin; u < end; u++) {

			const size_t r0 = u * T;
			const size_t high = (rows - r0 < T) ? (rows - r0) : T;

			for (size_t c = 0; c < high; c++) {

				memcpy(buf.data() + c * P, B + (r0 + c) * nx, sizeof(cplx) * filled);
				memset((void*)(buf.data() + c * P + filled), 0, sizeof(cplx) * (P - filled));
			}

			transformed(buf.data(), high, P, true);

			for (size_t c = 0; c < high; c++) {

				const size_t g0 = natural(outer, r0 + c) * P;

				/* One run, or two where the function is read half a
				 * period on, as in `pass_planes`. */
				const unsigned half = outer.centred ? P / 2 : 0;

				middle_run(op, buf.data() + c * P, 0, 1, g0 + half, 0, P - half);
				middle_run(op, buf.data() + c * P, 0, 1, g0, P - half, P);
			}

			transformed(buf.data(), high, P, false);

			for (size_t c = 0; c < high; c++)
				memcpy(B + (r0 + c) * nx, buf.data() + c * P, sizeof(cplx) * filled);
		}
	});

	return true;
}

/* The two inner axes of a volume a plane at a time: plane `z` of
 * (P0, n1, n2) is zero-filled to (P1, P2), transformed along both, through
 * the middle and back, and its corner returned, in a buffer of its own.
 * What the passes along y, the innermost pass and the passes back do in
 * three trips over the volume, in one.  With a matrix in the middle the
 * plane of every coefficient is held, `apart` from one to the next. */
template <class Op>
auto middle(const Op& op, size_t g, cplx* v, unsigned, int) -> decltype(op.mix(g, v), void())
{
	op.mix(g, v);
}

template <class Op>
void middle(const Op& op, size_t g, cplx* v, unsigned, long)
{
	v[0] = op.mid(g, v[0]);
}

/* The middle over a plane of frequencies, whose first row is row `g0` of
 * the function; that of every coefficient, `S` from one to the next.
 *
 * The frequencies of a row lie in the function as one run, or as two where
 * the transform is centred (the function is read half a period on): loops
 * over neighbours in memory, which the compiler vectorizes. */
template <class Op>
void middle_plane(const Op& op, cplx* planes, size_t S, unsigned count, size_t g0, Length l1, unsigned P2, unsigned centred)
{
	const unsigned half = centred ? P2 / 2 : 0;

	for (unsigned y = 0; y < l1.P; y++) {

		const size_t g1 = (g0 + place(l1, y, centred)) * P2;

		middle_run(op, planes + (size_t)y * P2, S, count, g1 + half, 0, P2 - half);
		middle_run(op, planes + (size_t)y * P2, S, count, g1, P2 - half, P2);
	}
}

/* A flat image whose plane is a core's own (`planes_apart`): loaded,
 * transformed along both axes by one call of the library, and the way back,
 * by the thread that called.  No line is gathered or turned over here.
 * One place of a readout after the other of 192^3 with 8 coils, 4 cores:
 * 73 ms, against 172 a line at a time. */
template <class Op>
bool flat_in(const Op& op, cplx* plane, const size_t* n)
{
	const int64_t shape[2] = { (int64_t)n[0], (int64_t)n[1] };
	const int64_t strides[2] = { (int64_t)n[1], 1 };

	load_run(op, 0, n[0] * n[1], plane);
	mrlang_cpu_fft_strided_f32(plane, 2, shape, strides, 3, 1, 1.0, 1);
	return true;
}

template <class Op>
bool flat_out(const Op& op, cplx* plane, const size_t* n)
{
	const int64_t shape[2] = { (int64_t)n[0], (int64_t)n[1] };
	const int64_t strides[2] = { (int64_t)n[1], 1 };

	mrlang_cpu_fft_strided_f32(plane, 2, shape, strides, 3, 0, 1.0, 1);

	if (nullptr == my_turn.turns) {

		store_run(op, 0, n[0] * n[1], plane);
		return true;
	}

	for (size_t y = 0; y < n[0]; y += MRLANG_LINES_GROUP) {

		const size_t rows = (n[0] - y < MRLANG_LINES_GROUP) ? n[0] - y : MRLANG_LINES_GROUP;

		if (!my_turn.wait())
			return false;

		store_run(op, y * n[1], rows * n[1], plane + y * n[1]);
		my_turn.done();
	}

	return true;
}

template <class Op>
bool pass_planes(cplx* B, unsigned P0, size_t n1, size_t n2, Length l0, Length l1, Length l2, unsigned centred, unsigned count, size_t apart, Op op, cudaStream_t)
{
	const unsigned P1 = l1.P, P2 = l2.P;
	const size_t S = (size_t)P1 * P2;

	if (count > MRLANG_LINES_MOST)
		return false;

	over_threads(P0, [&](size_t begin, size_t end) {

		std::vector<cplx> planes(S * count);
		const int64_t shape[2] = { (int64_t)P1, (int64_t)P2 };
		const int64_t strides[2] = { (int64_t)P2, 1 };

		for (size_t z = begin; z < end; z++) {

			for (unsigned c = 0; c < count; c++) {

				cplx* plane = planes.data() + c * S;
				const cplx* w = B + c * apart + z * n1 * n2;

				for (size_t y = 0; y < n1; y++) {

					memcpy(plane + y * P2, w + y * n2, sizeof(cplx) * n2);
					memset((void*)(plane + y * P2 + n2), 0, sizeof(cplx) * (P2 - n2));
				}

				memset((void*)(plane + n1 * P2), 0, sizeof(cplx) * (P1 - n1) * P2);

				mrlang_cpu_fft_strided_f32(plane, 2, shape, strides, 3, 1, 1.0, 1);
			}

			middle_plane(op, planes.data(), S, count, (size_t)place(l0, (unsigned)z, centred) * P1, l1, P2, centred);

			for (unsigned c = 0; c < count; c++) {

				cplx* plane = planes.data() + c * S;
				cplx* w = B + c * apart + z * n1 * n2;

				mrlang_cpu_fft_strided_f32(plane, 2, shape, strides, 3, 0, 1.0, 1);

				for (size_t y = 0; y < n1; y++)
					memcpy(w + y * n2, plane + y * P2, sizeof(cplx) * n2);
			}
		}
	});

	return true;
}

/* The innermost axis with a matrix in the middle: a panel is some
 * neighbouring rows of every coefficient, `apart` from one to the next. */
template <class Op>
bool pass_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Length l, const Outer& outer, Op op, cudaStream_t)
{
	const unsigned P = l.P;
	const size_t T = panel_of(P * count, rows);
	const size_t S = T * P;
	const unsigned filled = (nx < P) ? (unsigned)nx : P;
	const unsigned half = outer.centred ? P / 2 : 0;

	if (count > MRLANG_LINES_MOST)
		return false;

	over_threads((rows + T - 1) / T, [&](size_t begin, size_t end) {

		std::vector<cplx> buf(S * count);

		for (size_t u = begin; u < end; u++) {

			const size_t r0 = u * T;
			const size_t high = (rows - r0 < T) ? (rows - r0) : T;

			for (unsigned b = 0; b < count; b++) {

				cplx* lines = buf.data() + b * S;

				for (size_t c = 0; c < high; c++) {

					memcpy(lines + c * P, B + b * apart + (r0 + c) * nx, sizeof(cplx) * filled);
					memset((void*)(lines + c * P + filled), 0, sizeof(cplx) * (P - filled));
				}

				transformed(lines, high, P, true);
			}

			for (size_t c = 0; c < high; c++) {

				const size_t g0 = natural(outer, r0 + c) * P;

				middle_run(op, buf.data() + c * P, S, count, g0 + half, 0, P - half);
				middle_run(op, buf.data() + c * P, S, count, g0, P - half, P);
			}

			for (unsigned b = 0; b < count; b++) {

				cplx* lines = buf.data() + b * S;

				transformed(lines, high, P, false);

				for (size_t c = 0; c < high; c++)
					memcpy(B + b * apart + (r0 + c) * nx, lines + c * P, sizeof(cplx) * filled);
			}
		}
	});

	return true;
}

/* The two passes: here one after the other. */
template <class In, class Out>
bool pass_turned(const Geom& m, Length l, In in, Out out, cudaStream_t stream, size_t rows)
{
	return pass(m, l, in, stream, rows, true) && pass(m, l, out, stream, rows, false);
}

/* Not yet written for the host: the kernel answers that it does not take
 * the product, and the plain kernels run. */
template <class Op>
bool pass_whole(size_t, Length, unsigned, Op, cudaStream_t) { return false; }

/* The signs of a centred transform over a row. */
inline void row_signed(cplx* row, unsigned P, unsigned centred)
{
	for (unsigned j = 1; (0 != centred) && (j < P); j += 2)
		row[j] = signed_at(row[j], 1, 1);
}

/* A row of `pass_row`, at once where the operation can. */
template <class Op>
auto row_loaded(const Op& op, size_t row, size_t, unsigned P, unsigned centred, cplx* v, int) -> decltype(op.load_many(row, P, v))
{
	op.load_many(row * P, P, v);
	row_signed(v, P, centred);
}

template <class Op>
void row_loaded(const Op& op, size_t row, size_t plane, unsigned P, unsigned centred, cplx* v, long)
{
	const RowAt at(row, plane);

	for (unsigned j = 0; j < P; j++)
		v[j] = signed_at(load_at(op, at.row * P + j, at.z, at.y, j, 0), j, centred);
}

template <class Op>
auto row_stored(const Op& op, size_t row, size_t, unsigned P, unsigned centred, cplx* v, int) -> decltype(op.store_many(row, P, v))
{
	row_signed(v, P, centred);
	op.store_many(row * P, P, v);
}

template <class Op>
void row_stored(const Op& op, size_t row, size_t plane, unsigned P, unsigned centred, cplx* v, long)
{
	const RowAt at(row, plane);

	for (unsigned j = 0; j < P; j++)
		(void)store_at(op, at.row * P + j, signed_at(v[j], j, centred), at.z, at.y, j, 0);
}

/* A standalone transform along the innermost axis. The library produces
 * natural frequency order in both directions. As in row_block, the functor
 * handles padding/crop and weights, with the centering signs at each end.
 * Hold only a cache-sized panel per worker, never a full bank of rows. */
template <class Op>
bool pass_row(size_t rows, size_t plane, Length l, Op op, cudaStream_t, bool fwd, unsigned centred)
{
	const unsigned P = l.P;
	if (!P || !plane || rows > (size_t)unsigned(-1) || plane > (size_t)unsigned(-1) || rows > size_t(-1) / P)
		return false;
	if (!rows)
		return true;

	const size_t T = shared_panel(P, rows, 1);
	const size_t panels = (rows - 1) / T + 1;

	over_threads(panels, [&](size_t begin, size_t end) {

		Working<cplx> buf(T * P);

		for (size_t u = begin; u < end; u++) {

			const size_t r0 = u * T;
			const size_t high = (rows - r0 < T) ? rows - r0 : T;

			for (size_t c = 0; c < high; c++)
				row_loaded(op, r0 + c, plane, P, centred, buf.data() + c * P, 0);

			transformed(buf.data(), high, P, fwd);

			for (size_t c = 0; c < high; c++)
				row_stored(op, r0 + c, plane, P, centred, buf.data() + c * P, 0);
		}
	});

	return true;
}


#else /* the card's blocks, one after the other, as one thread: for tests */

template <class Op>
bool pass_each(size_t count, Op op, cudaStream_t)
{
	for (size_t g = 0; g < count; g++)
		op.store(g, op.load(g));

	return true;
}

template <class Op>
bool pass(const Geom& m, Length l, Op op, cudaStream_t, size_t rows, bool fwd)
{
	const unsigned T = tile_of(l.P);
	const cplx* table = twiddles(l.P);

	if (0 == T)
		return false;

	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t by = 0; by < rows; by++)
		for (size_t bx = 0; bx < (m.nx + T - 1) / T; bx++)
			strided_block(m, l, table, op, fwd, T, smem.data(), bx, by, 0, 1);

	return true;
}

template <class In, class Out>
bool pass_turned(const Geom& m, Length l, In in, Out out, cudaStream_t, size_t rows)
{
	const unsigned T = tile_of(l.P);
	const cplx* table = twiddles(l.P);

	if (0 == T)
		return false;

	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t by = 0; by < rows; by++)
		for (size_t bx = 0; bx < (m.nx + T - 1) / T; bx++)
			turned_block(m, l, table, in, out, T, smem.data(), bx, by, 0, 1);

	return true;
}

template <class Op>
bool pass_inner(cplx* B, size_t rows, size_t nx, Length l, const Outer& outer, Op op, cudaStream_t)
{
	const unsigned T = row_tile_of(l.P);
	const cplx* table = twiddles(l.P);

	if (0 == T)
		return false;

	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t bx = 0; bx < (rows + T - 1) / T; bx++)
		inner_block(B, rows, nx, l, outer, table, op, T, smem.data(), bx, 0, 1);

	return true;
}

template <class Op>
bool pass_whole(size_t n, Length l, unsigned centred, Op op, cudaStream_t)
{
	const cplx* table = twiddles(l.P);

	if (shared_of(l.P, 1) > MRLANG_LINES_SHARED)
		return false;

	std::vector<cplx> smem(shared_of(l.P, 1) / sizeof(cplx));

	whole_block(n, l, centred, table, op, smem.data(), 0, 1);
	return true;
}

template <class Op>
bool pass_row(size_t rows, size_t plane, Length l, Op op, cudaStream_t, bool fwd, unsigned centred)
{
	const unsigned T = row_tile_of(l.P);
	const cplx* table = twiddles(l.P);

	if (0 == T)
		return false;

	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t bx = 0; bx < (rows + T - 1) / T; bx++)
		row_block(rows, plane, l, table, op, fwd, centred, T, smem.data(), bx, 0, 1);

	return true;
}

template <class Op>
bool pass_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Length l, const Outer& outer, Op op, cudaStream_t)
{
	const cplx* table = twiddles(l.P);

	if ((count > MRLANG_LINES_MOST) || (shared_of(l.P, count) > MRLANG_LINES_SHARED))
		return false;

	std::vector<cplx> smem(shared_of(l.P, count) / sizeof(cplx));

	for (size_t row = 0; row < rows; row++)
		mixed_row(B, nx, count, apart, l, outer, table, op, smem.data(), row, 0, 1, 0);

	return true;
}

/* Coil after coil of every image, there (`fwd`) and back. */
template <class Ops>
bool many_blocks(const Geom& m, Length l, Ops ops, Images all, bool fwd)
{
	const unsigned T = tile_of(l.P);
	const cplx* table = twiddles(l.P);

	if (0 == T)
		return false;

	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));
	const size_t blocks = (m.nx + T - 1) / T, each = (size_t)all.items * all.count;

	for (size_t i = 0; i < each; i++)
		for (size_t bx = 0; bx < blocks; bx++)
			for (size_t c = 0; c < all.coils; c++)
				strided_block(m, l, table, ops.item(i + c * each, c + 1 == all.coils), fwd, T, smem.data(), bx, 0, 0, 1, i * blocks);

	return true;
}

template <class Ops>
bool pass_many(const Geom& m, Length l, Ops ops, cudaStream_t, Images all)
{
	return many_blocks(m, l, ops, all, true);
}

template <class Ops>
bool pass_added(const Geom& m, Length l, Ops ops, cudaStream_t, Images all)
{
	return many_blocks(m, l, ops, all, false);
}

template <class Ops>
bool pass_inner_many(size_t rows, size_t nx, Length l, const Outer& outer, Ops ops, cudaStream_t s, size_t many)
{
	bool ok = true;

	for (size_t i = 0; ok && (i < many); i++)
		ok = pass_inner(ops.item(i).r.buf[0], rows, nx, l, outer, ops.item(i), s);

	return ok;
}

template <class Ops>
bool pass_mixed_many(size_t rows, size_t nx, unsigned count, size_t apart, Length l, const Outer& outer, Ops ops, cudaStream_t s, size_t many)
{
	bool ok = true;

	for (size_t i = 0; ok && (i < many); i++)
		ok = pass_mixed(ops.item(i).r.buf[0], rows, nx, count, apart, l, outer, ops.item(i), s);

	return ok;
}

#endif /* MRLANG_LINES_LIBRARY */

/* One caller at a time on a thread: the volumes are the thread's own. */
inline void* scratch(int slot, size_t bytes)
{
	static thread_local void* held[4] = {};
	held[slot] = realloc(held[slot], bytes);
	return held[slot];
}

inline cudaStream_t stream(void) { return nullptr; }
inline void before_middle(cudaStream_t) {}
inline void after_middle(cudaStream_t) {}

inline Tune& tune(void)
{
	static thread_local Tune t = { 1, 0, 0, 0, 0, 0, 0, 0 };
	return t;
}

inline unsigned& spending(void)
{
	static thread_local unsigned on = 0;
	return on;
}

inline unsigned& query(void)
{
	static thread_local unsigned on = 0;
	return on;
}

#endif

} // namespace mrlang_lines

/* The parts of a unit that hold a kernel each, or a few that run together: MRLANG_KINDS(pass,
 * what it runs) for each of its passes, before their first use.  Part 0 says that their
 * launches are elsewhere, parts 1 to 3 hold those of one kind of length. */
#define MRLANG_KIND_strided(OP, L) template bool mrlang_lines::launch_strided<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, OP, cudaStream_t, size_t, bool);
#define MRLANG_KIND_row(OP, L) template bool mrlang_lines::launch_row<OP, mrlang_lines::L>(size_t, size_t, mrlang_lines::L, OP, cudaStream_t, bool, unsigned);
#define MRLANG_KIND_turned(OP, L) template bool mrlang_lines::launch_turned<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, typename OP::In, typename OP::Out, cudaStream_t, size_t);
#define MRLANG_KIND_inner(OP, L) template bool mrlang_lines::launch_inner<OP, mrlang_lines::L>(mrlang_lines::cplx*, size_t, size_t, mrlang_lines::L, const mrlang_lines::Outer&, OP, cudaStream_t);
#define MRLANG_KIND_mixed(OP, L) template bool mrlang_lines::launch_mixed<OP, mrlang_lines::L>(mrlang_lines::cplx*, size_t, size_t, unsigned, size_t, mrlang_lines::L, const mrlang_lines::Outer&, OP, cudaStream_t);
#define MRLANG_KIND_strided_many(OP, L) template bool mrlang_lines::launch_strided_many<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, OP, cudaStream_t, mrlang_lines::Images);
#define MRLANG_KIND_strided_added(OP, L) template bool mrlang_lines::launch_strided_added<OP, mrlang_lines::L>(const mrlang_lines::Geom&, mrlang_lines::L, OP, cudaStream_t, mrlang_lines::Images);
#define MRLANG_KIND_inner_many(OP, L) template bool mrlang_lines::launch_inner_many<OP, mrlang_lines::L>(size_t, size_t, mrlang_lines::L, const mrlang_lines::Outer&, OP, cudaStream_t, size_t);
#define MRLANG_KIND_mixed_many(OP, L) template bool mrlang_lines::launch_mixed_many<OP, mrlang_lines::L>(size_t, size_t, unsigned, size_t, mrlang_lines::L, const mrlang_lines::Outer&, OP, cudaStream_t, size_t);

#ifndef MRLANG_PART
#define MRLANG_KINDS(PASS, OP)
#elif 0 == MRLANG_PART
#define MRLANG_KINDS(PASS, OP) extern MRLANG_KIND_##PASS(OP, Light) extern MRLANG_KIND_##PASS(OP, Wide) extern MRLANG_KIND_##PASS(OP, Heavy)
#elif 1 == MRLANG_PART
#define MRLANG_KINDS(PASS, OP) MRLANG_KIND_##PASS(OP, Light)
#elif 2 == MRLANG_PART
#define MRLANG_KINDS(PASS, OP) MRLANG_KIND_##PASS(OP, Wide)
#elif 3 == MRLANG_PART
#define MRLANG_KINDS(PASS, OP) MRLANG_KIND_##PASS(OP, Heavy)
#else
#define MRLANG_KINDS(PASS, OP)
#endif

#include "plane.cuh"

#ifndef MRLANG_PLANES_OF	/* no such launches here */
#define MRLANG_PLANES_OF(MANY, KIND)
#endif
