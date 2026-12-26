/* What lies between a transform and the one back, for `there_and_back` (transform.h): it is done
 * within the last butterflies there and the first back, so that a thread asks the card's memory
 * for the weights of 16 (or 8) frequencies at once.  With a loop of its own, one weight after
 * the other, they were waited for one by one, longer than the transforms took (cube.cuh). */
#ifndef MRLANG_BETWEEN_H
#define MRLANG_BETWEEN_H

#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

/* Frequency f of a line beside others, at q of the cut axis and x of the rows. */
struct BesideAt {

	unsigned f, q, x;

	MRLANG_DEVICE BesideAt operator+(unsigned k) const { return { f + k, q, x }; }
};

template <class F>
struct Middle_of {

	const F& f;
	MRLANG_DEVICE cplx mid(BesideAt a, cplx v) const { return f(a, v); }
};

template <class F>
MRLANG_DEVICE Middle_of<F> middle_of(const F& f) { return { f }; }

} // namespace mrlang_lines

#endif /* MRLANG_BETWEEN_H */
