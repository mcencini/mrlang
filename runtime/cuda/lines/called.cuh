/* A pass whose samples a function reads off a grid or spreads on it (`compose::Pass::CALL`,
 * samples.h): FINUFFT's kernels on a processor.  The function takes one image without gaps;
 * all else about it is here, in the terms of any other pass: weights, the scale and sums at the
 * samples, and sums at the grid. */
#ifndef MRLANG_LINES_CALLED_CUH
#define MRLANG_LINES_CALLED_CUH

#include "any.cuh"
#include "samples.h"

namespace mrlang_lines {

/* Entries that `call` holds beside the arrays of the plan, where those have no gaps: samples
 * with their weights, or before they are added to others. */
static inline int64_t held_by_call(const compose::Pass& p)
{
	const bool weighs = !p.load.weights.empty() || (1.f != p.scale[0]) || (0.f != p.scale[1]);

	return (p.forward ? p.store.adds : weighs) ? p.samples[2] * ((p.table.begin < 2) ? p.samples[1] : 1) * ((p.table.begin < 1) ? p.samples[0] : 1) : 0;
}

/* `side` of one image (`Any::sides`).  `copy(in, out, n, whole)`: from one side to the other,
 * `whole` with the weights and the scale of the pass.  What does not lie as the function has it,
 * or is added to, goes through an image of its own. */
template <class Copy>
bool call(const compose::Pass& p, const Side* side, const Copy& copy)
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
	const bool weighs = (side[0].w.n + side[1].w.n > 0) || (1.f != p.scale[0]) || (0.f != p.scale[1]);
	const bool reads = gaps(side[0], in) || (!p.forward && weighs);
	const bool writes = gaps(side[1], out) || (0 != side[1].adds);
	const size_t first = reads ? size(in) : 0;
	const Lent held(first + (writes ? size(out) : 0));
	const auto lies = [](cplx* at, const compose::Triple& n) {

		Side s = {};

		s.p = at;
		s.e1 = (unsigned)n[1];
		s.e2 = (unsigned)n[2];
		return s;
	};

	cplx* const from = reads ? held.p : side[0].p;
	cplx* const onto = writes ? held.p + first : side[1].p;

	if (reads && !copy(side[0], lies(from, in), in, !p.forward))
		return false;

	const int failed = p.forward ? to.gather(to.self, nullptr, nullptr, 1, from, onto, 0, nullptr)
				     : to.spread(to.self, nullptr, nullptr, 1, from, onto, nullptr);

	return (0 == failed) && (!(writes || (p.forward && weighs)) || copy(lies(onto, out), side[1], out, p.forward));
}

} // namespace mrlang_lines

#endif
