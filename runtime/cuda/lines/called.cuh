/* A pass whose samples a function reads off a grid or spreads on it (`compose::Pass::CALL`,
 * samples.h): FINUFFT's kernels on a processor, cuFINUFFT's with nufft_points.cuh on a card.
 * The function takes one image without gaps; all else about it is here, in the terms of any
 * other pass: weights, the scale and sums at the samples, and sums at the grid.  On a card the
 * function also takes a weight for every sample and adds to what is there, so mostly nothing is
 * left to do beside it; on a processor it only writes, without weights. */
#ifndef MRLANG_LINES_CALLED_CUH
#define MRLANG_LINES_CALLED_CUH

#include "any.cuh"
#include "samples.h"

namespace mrlang_lines {

static inline int64_t samples_of(const compose::Pass& p)
{
	return p.samples[2] * ((p.table.begin < 2) ? p.samples[1] : 1) * ((p.table.begin < 1) ? p.samples[0] : 1);
}

/* The weights that the function puts on by itself, on a card: complex numbers, as they are
 * when samples are read and their conjugates when they are spread, one for each sample and one
 * for `each` samples in a row (`MrlangSamples`), such as those of a basis for each of its
 * frames.  `ok`: there are no others, and no scale. */
struct Itself {

	bool ok = false;
	const void* weights = nullptr;
	const void* row = nullptr;
	int64_t each = 1;
};

static inline Itself weighs_itself(const compose::Pass& p)
{
	Itself to;
#ifndef MRLANG_LINES_LIBRARY
	if ((1.f != p.scale[0]) || (0.f != p.scale[1]) || (p.count != 1) || !p.matrices.empty())
		return to;

	for (const compose::Weight& w : (p.forward ? p.store : p.load).weights) {

		if (compose::told_as(w.data) || (w.number != (p.forward ? compose::COMPLEX : compose::conjugate(compose::COMPLEX))))
			return {};

		/* The same for `each` along the last axes, and one after the other along the others. */
		int64_t each = 1, step = 0;

		for (int d = 2; d >= p.table.begin; d--) {

			const int64_t n = p.samples[(size_t)d], s = w.s[(size_t)d];

			if (1 == n)
				continue;

			if ((0 == step) && (0 == s)) {

				each *= n;
				continue;
			}

			if (s != std::max(step, (int64_t)1))
				return {};

			step = s * n;
		}

		if ((1 == each) && (nullptr == to.weights)) {

			to.weights = w.data;

		} else if (nullptr == to.row) {

			to.row = w.data;
			to.each = each;

		} else {

			return {};
		}
	}

	to.ok = true;
#endif
	return to;
}

/* Entries that `call` holds beside the arrays of the plan, where those have no gaps: samples
 * with their weights, or before they are added to others. */
static inline int64_t held_by_call(const compose::Pass& p)
{
	const bool itself = weighs_itself(p).ok;
	const bool weighs = !itself && (!(p.forward ? p.store : p.load).weights.empty() || (1.f != p.scale[0]) || (0.f != p.scale[1]));
#ifdef MRLANG_LINES_LIBRARY
	const bool adds = p.forward && p.store.adds;
#else
	const bool adds = false;	/* by the function, but for samples that are weighed first */
#endif

	return (adds || (weighs && (!p.forward || p.store.adds))) ? samples_of(p) : 0;
}

/* `side` of one image (`Any::sides`).  `copy(in, out, n, whole)`: from one side to the other,
 * `whole` with the weights and the scale of the pass.  What does not lie as the function has it,
 * or is added to where that does not, goes through an image of its own, from `room(entries)`. */
template <class Copy, class Room>
bool call(const compose::Pass& p, const Side* side, const Copy& copy, const Room& room)
{
	const compose::Table& t = p.table;
	const MrlangSamples& to = *(const MrlangSamples*)t.called;
	compose::Triple grid = p.grid, samples = p.samples;

	for (int d = 0; d < t.begin; d++)
		grid[d] = samples[d] = 1;

	const auto size = [](const compose::Triple& n) { return (size_t)(n[0] * n[1] * n[2]); };

	if ((size(samples) != (size_t)to.count) || (grid != compose::Triple{ to.size[0], to.size[1], to.size[2] }))
		return false;

	const compose::Triple& in = p.forward ? grid : samples;
	const compose::Triple& out = p.forward ? samples : grid;
	const auto gaps = [](const Side& s, const compose::Triple& n) {

		return ((n[0] * n[1] > 1) && (s.e2 != n[2])) || ((n[0] > 1) && (s.e1 != n[1]));
	};
	const Itself itself = weighs_itself(p);
	const bool weighs = !itself.ok && ((side[0].w.n + side[1].w.n > 0) || (1.f != p.scale[0]) || (0.f != p.scale[1]));
	const bool adds = 0 != side[1].adds;
	const bool reads = gaps(side[0], in) || (!p.forward && weighs);
#ifdef MRLANG_LINES_LIBRARY
	const bool writes = gaps(side[1], out) || adds;
#else
	const bool writes = gaps(side[1], out) || (adds && p.forward && weighs);
#endif
	const size_t first = reads ? size(in) : 0;
	cplx* const held = (reads || writes) ? room(first + (writes ? size(out) : 0)) : nullptr;

	if ((reads || writes) && (nullptr == held))
		return false;

	/* A side without the weights that the function puts on. */
	const auto bare = [&](Side s) {

		if (itself.ok)
			s.w = {};

		return s;
	};
	const auto lies = [](cplx* at, const compose::Triple& n) {

		Side s = {};

		s.p = at;
		s.e1 = (unsigned)n[1];
		s.e2 = (unsigned)n[2];
		return s;
	};

	cplx* const from = reads ? held : side[0].p;
	cplx* const onto = writes ? held + first : side[1].p;

	if (reads && !copy(bare(side[0]), lies(from, in), in, !p.forward && weighs))
		return false;

	int failed = 0;
#ifdef MRLANG_LINES_LIBRARY
	failed = p.forward ? to.gather(to.self, nullptr, nullptr, 1, from, onto, 0, nullptr)
			   : to.spread(to.self, nullptr, nullptr, 1, from, onto, nullptr);
#else
	if (p.forward) {

		failed = to.gather(to.self, itself.weights, itself.row, itself.each, from, onto, adds && !writes, stream());

	} else {

		/* It adds to the grid, whether that is wanted or not. */
		if ((writes || !adds) && (cudaSuccess != cudaMemsetAsync((void*)onto, 0, sizeof(cplx) * size(out), stream())))
			return false;

		failed = to.spread(to.self, itself.weights, itself.row, itself.each, from, onto, stream());
	}
#endif

	return (0 == failed) && (!(writes || (p.forward && weighs)) || copy(lies(onto, out), bare(side[1]), out, p.forward && weighs));
}

} // namespace mrlang_lines

#endif
