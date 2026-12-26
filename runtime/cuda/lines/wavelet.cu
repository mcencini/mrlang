/* Wavelet transforms for the generated kernels (wavelet.cuh). */
#include "wavelet.cuh"

#include "../levels.cuh"

#include <algorithm>
#include <vector>

namespace mrlang_lines MRLANG_LOCAL {

namespace waves = mrlang_wavelet;

int waved(const Waves& w)
{
	if ((w.rank > waves::MAX_RANK) || (w.levels > 32) || (2 > w.axes) || (3 < w.axes))
		return 1;

	/* Whole levels of one transform, each on the low band of the one before. */
	std::vector<waves::Step> steps;

	for (unsigned l = 0; l < w.levels; l++) {

		for (unsigned a = 0; a < w.axes; a++) {

			const int64_t* const row = w.extents + (l * w.axes + a) * w.rank;

			for (unsigned d = 0; d < w.rank; d++) {

				const bool found = std::find(w.along, w.along + w.axes, d) != w.along + w.axes;

				if (row[d] != (found ? w.shape[d] >> l : w.shape[d]))
					return 1;
			}
		}

		for (unsigned a = w.axes; 0 < a--;) {

			waves::Step s = {};

			s.axis = w.along[a];
			s.n = w.shape[s.axis] >> l;
			s.high = s.n / 2;

			/* A filter goes round a line once at most. */
			if ((0 != s.n % 2) || (s.n < w.taps))
				return 1;

			steps.push_back(s);
		}
	}

	waves::Levels all;

	if (!all.take((int)w.rank, w.shape, w.shape, steps.data(), (int64_t)steps.size(), (int)w.taps, waves::PERIODIC)
			|| (all.here != all.count))
		return 1;

	if (!waves::with_taps((int)w.taps, [](auto) {}))
		return 1;

	if (queried())	/* the bands are not written where the image lies */
		return ABLE;

	waves::cx* const src = (waves::cx*)w.src;
	waves::cx* const dst = (waves::cx*)w.dst;
	waves::cx* const room = (1 < all.levels) ? (waves::cx*)scratch(0, all.between() * sizeof(cplx)) : dst;

	if (nullptr == room)
		return 1;

	all.aligned = true;
	all.place(w.back ? src : dst, w.back ? dst : src, room);

	const waves::Kept filters = { w.filters, w.apart };

	waves::with_taps((int)w.taps, [&](auto taps) {

		if (w.back)
			all.template back<decltype(taps)::value>(waves::Plain{ src }, waves::Plain{ dst }, filters, waves::PERIODIC | waves::SYNTHESIS, stream());
		else
			all.template there<decltype(taps)::value>(waves::Plain{ src }, waves::Plain{ dst }, filters, stream());
	});

	return (cudaSuccess == cudaGetLastError()) ? 0 : 4;
}

} // namespace mrlang_lines
