/* A grid to samples, its transpose, or a gather followed by a spread.
 * The fine grids belong to the caller. A product needs one coil's samples
 * as scratch, irrespective of how many coefficients either side has. */
#ifndef MRLANG_SAMPLE_PASS_CUH
#define MRLANG_SAMPLE_PASS_CUH

#include "grid.cuh"

#ifdef MRLANG_LINES_CUBE
namespace mrlang_lines MRLANG_LOCAL {

/* Byte intervals of the views the callbacks access. The caller still owns
 * the allocations and must supply at least count complex values of scratch.
 * Reject overlap before even the first output clear. Read-only views may alias. */
struct SampleSpan {
	uintptr_t begin = 0, end = 0;

	bool set(const void* data, int64_t elements)
	{
		begin = (uintptr_t)data;
		if (!begin || (begin % alignof(cplx)) || ((uint64_t)elements > (UINTPTR_MAX - begin) / sizeof(cplx)))
			return false;
		end = begin + elements * sizeof(cplx);
		return true;
	}

	bool overlaps(SampleSpan other) const { return (begin < other.end) && (other.begin < end); }
};

struct SampleArray {
	cplx* data;
	int rank;
	int64_t n[5], stride[5];

	bool packed(SampleSpan& span) const
	{
		if ((rank < 1) || (rank > 5))
			return false;

		int64_t elements = 1;
		for (int i = rank - 1; i >= 0; --i) {

			if ((n[i] <= 0) || ((n[i] > 1) && (stride[i] != elements)) || (INT64_MAX / elements < n[i]))
				return false;

			elements *= n[i];
		}
		return span.set(data, elements);
	}

	bool samples(const MrlangSamples& s, SampleSpan& span) const
	{
		return (2 == rank) && (n[1] == s.count) && packed(span);
	}
};

struct SampleSide {
	SampleArray weights, rows;

	struct Reads {
		SampleSpan weights, rows;
		bool overlaps(SampleSpan out) const { return weights.overlaps(out) || rows.overlaps(out); }
	};

	int64_t count() const { return rows.rank ? rows.n[0] : 1; }
	const cplx* weight() const { return weights.stride[0] ? weights.data : nullptr; }
	const cplx* row(int64_t b) const { return rows.rank ? rows.data + b * rows.stride[0] : nullptr; }
	int64_t each(int64_t samples) const { return rows.rank ? samples / rows.n[1] : 1; }

	bool accepts(const MrlangSamples& s, const SampleArray& grid, SampleSpan& span, Reads& reads) const
	{
		if ((weights.rank != 1) || (weights.n[0] != s.count) || (weights.stride[0] && !weights.packed(reads.weights)))
			return false;
		if (rows.rank && ((rows.rank != 2) || !rows.packed(reads.rows) || (s.count % rows.n[1]) || (grid.n[1] != count())))
			return false;
		if ((grid.rank != (rows.rank ? 5 : 4)) || !grid.packed(span))
			return false;
		for (int i = 0; i < 3; ++i)
			if (grid.n[grid.rank - 3 + i] != s.size[i])
				return false;
		return true;
	}
};

template <bool gather, bool spread>
inline int sample_pass(SampleArray from, SampleArray to, SampleSide first, SampleSide last)
{
	const MrlangSamples* s = samples_given();
	if (!s || (s->count <= 0) || (s->count > INT32_MAX) || (from.n[0] != to.n[0]) || (gather && spread && !s->between))
		return 1;

	SampleSpan input, output, scratch;
	SampleSide::Reads left, right;
	if (gather ? (!s->gather || !first.accepts(*s, from, input, left)) : !from.samples(*s, input))
		return 1;
	if (spread ? (!s->spread || !last.accepts(*s, to, output, right)) : !to.samples(*s, output))
		return 1;

	if (input.overlaps(output) || left.overlaps(output) || right.overlaps(output))
		return 1;
	if (gather && spread && (!scratch.set(s->between, s->count) || input.overlaps(scratch) || output.overlaps(scratch)
		|| left.overlaps(scratch) || right.overlaps(scratch)))
		return 1;

	/* Packed checks the int64 product. The point callbacks flatten their
	 * grid to signed int cells and round up 128-wide touched rows. */
	const int64_t volume = s->size[0] * s->size[1] * s->size[2];
	if ((volume > INT32_MAX) || (s->size[2] > INT32_MAX - 127))
		return 1;
	auto stream_ = stream();
	const bool add = keeps();
	for (int64_t c = 0; c < from.n[0]; ++c) {

		cplx* samples = gather && spread ? (cplx*)s->between : (gather ? to.data : from.data) + c * s->count;

		if constexpr (gather)
			for (int64_t b = 0; b < first.count(); ++b) {

				const cplx* grid = from.data + (c * first.count() + b) * volume;
				if (s->gather(s->self, first.weight(), first.row(b), first.each(s->count), grid, samples,
					(b > 0) || (!spread && add), stream_))
					return ran(false);
			}

		if constexpr (spread)
			for (int64_t b = 0; b < last.count(); ++b) {

				cplx* grid = to.data + (c * last.count() + b) * volume;
				if (!add && (cudaSuccess != cudaMemsetAsync(grid, 0, volume * sizeof(cplx), stream_)))
					return ran(false);
				if (s->spread(s->self, last.weight(), last.row(b), last.each(s->count), samples, grid, stream_))
					return ran(false);
			}
	}
	return ran(true);
}

} // namespace mrlang_lines
#endif
#endif
