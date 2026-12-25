/* One pass on zeros with given blocks, to be timed: how the threads and the
 * lines of a block are chosen on the card at hand (support.cu, `found`;
 * src/mrlang/_choices.py, `blocks`). */
#include "lines.cuh"

namespace mrlang_lines MRLANG_LOCAL {

/* The middle of a trial.  By itself, about what a weight costs.  Between
 * coefficients, the symmetric matrix as the kernels apply it (EmitLines.cpp,
 * `Mid`): an entry is read a volume's part away from the next, `step` values,
 * and all are in registers with the lines.  A lighter one chose 320 threads
 * where the kernel with its matrix is 6 % slower with them. */
struct Tried {

	const float* w;
	const __nv_bfloat16* m;
	unsigned count;
	size_t step;

	MRLANG_DEVICE cplx mid(size_t g, cplx v) const { return cscale(v, w[g]); }

	template <unsigned R>
	MRLANG_DEVICE void mixed(size_t g, cplx* v) const
	{
		const unsigned many = (0 != R) ? R : count;
		cplx o[(0 != R) ? R : MRLANG_LINES_MOST];

		MRLANG_UNROLL
		for (unsigned c = 0; c < many; c++)
			o[c] = czero();

		MRLANG_UNROLL
		for (unsigned hi = 0; hi < many; hi++)
			MRLANG_UNROLL
			for (unsigned lo = 0; lo <= hi; lo++) {

				const float x = widen(m[(size_t)(lo + hi * (hi + 1) / 2) * step + g]);

				o[lo] = cadd(o[lo], cscale(v[hi], x));

				if (lo != hi)
					o[hi] = cadd(o[hi], cscale(v[lo], x));
			}

		MRLANG_UNROLL
		for (unsigned c = 0; c < many; c++)
			v[c] = o[c];
	}
};

/* A volume passes through the card's memory: a trial that its second-level
 * cache holds (6 MiB of an A40, 50 of an H100) found 256 threads 5 % faster,
 * and the operator was 2 % slower with them.  So a trial has this much of
 * lines, if the scratch has. */
static const size_t PAST_CACHES = (size_t)96 << 20;

} // namespace mrlang_lines

/* One launch of this kind, on zeros, with the blocks now set for it.  Its
 * data are the first scratch volume, which holds nothing between kernels
 * and has the room, as a launch as large has run.  1: no room, 4: the card
 * refused.  Needs nothing of the caller but the stream. */
extern "C" int mrlang_lines_try(int kind, int P, int count, int few)
{
	using namespace mrlang_lines;

	Length l;

	if (!length_of((unsigned)P, &l) || (count < 1) || (few < 0))
		return 1;

	/* As many lines as the launch, or as the smallest that is full. */
	const size_t lines = (0 != few) ? (size_t)few : (size_t)MRLANG_LINES_FULL * processors();
	size_t rows = (0 != few) ? (lines / count) : ((lines / count + 15) / 16 * 16);

	if (0 == rows)
		return 1;

	/* What the middle multiplies by lies behind the lines, as it does not
	 * share their memory in a kernel, unless there is no room for it. */
	const size_t entries = (size_t)count * (count + 1) / 2, room = scratch_held(0);
	const size_t line = sizeof(cplx) * count * P;
	const size_t more = (PASS_MIXED == kind) ? (sizeof(__nv_bfloat16) * entries * P) : ((PASS_INNER == kind) ? (sizeof(float) * P) : 0);

	if (0 == few) {

		const size_t wanted = PAST_CACHES / line, fits = room / (line + more);
		const size_t taken = ((wanted < fits) ? wanted : fits) / 16 * 16;

		rows = (taken > rows) ? taken : rows;
	}

	const size_t size = rows * count * P;
	cplx* const v = (cplx*)scratch(0, sizeof(cplx) * size);
	cudaStream_t s = stream();

	if (nullptr == v)
		return 1;

	const bool apart = rows * (line + more) <= room;
	const void* const behind = apart ? (const void*)(v + size) : (const void*)v;

	/* Once for the ways of a launch, not in the time of each. */
	static unsigned long long zeroed = 0;
	const unsigned long long now = ((unsigned long long)kind << 56) ^ ((unsigned long long)count << 48) ^ ((unsigned long long)few << 16) ^ (unsigned)P;

	if ((zeroed != now) && (cudaSuccess != cudaMemsetAsync(v, 0, apart ? rows * (line + more) : rows * line, s))) {

		cudaGetLastError();
		return 1;
	}

	zeroed = now;

	bool ok = false;

	trial((unsigned)kind, (unsigned)P, (unsigned)count, (unsigned)few, true);

	if (PASS_STRIDED == kind) {

		/* Lines across a volume's first axis, as the first pass has them. */
		const size_t by = (0 != few) ? 1 : (rows / 256 + (rows < 256)), nx = rows / by;
		Geom m = { nx, nx * by, nx, nx * by, nx, (unsigned)P, (unsigned)P, 0, 0, 0 };

		ok = pass(m, l, Plain{ v, v }, s, by, true);

	} else {

		Outer outer;
		outer.l[0] = outer.l[1] = l;
		outer.count = 0;
		outer.centred = 0;
		outer.first = 0;

		/* The entries of a matrix that shares the scratch lie over one another
		 * from eight coefficients on. */
		const size_t entry = rows * P, held = 4 * size;
		const size_t between = (1 < entries) ? ((held - entry) / (entries - 1)) : 0;
		const size_t step = (apart || (between >= entry)) ? entry : between;
		const Tried op = { reinterpret_cast<const float*>(behind), reinterpret_cast<const __nv_bfloat16*>(behind), (unsigned)count, step };

		ok = (PASS_INNER == kind) ? pass_inner(v, rows, (size_t)P, l, outer, op, s)
			: pass_mixed(v, rows, (size_t)P, (unsigned)count, rows * P, l, outer, op, s);
	}

	trial(0, 0, 0, 0, false);
	return (ok && (cudaSuccess == cudaGetLastError())) ? 0 : 4;
}
