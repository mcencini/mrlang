/* The samples' side of a product off the grid, as a kernel of the compiler calls it
 * between its transforms: spreading and reading off, which are written by hand
 * (runtime/cuda/nufft_points.cuh).  Shared by the two libraries and by Python
 * (_nufft.py, `_Between`). */
#ifndef MRLANG_SAMPLES_H
#define MRLANG_SAMPLES_H

#include <stdint.h>

struct MrlangSamples {

	void* self;
	/* samples (+)= w times the grid about them; the grid += the samples times conj(w) about
	 * them.  Of one image; w is weights[j] row[j / each] of sample j, either null: one.
	 * 0 where launched. */
	int (*gather)(void* self, const void* weights, const void* row, int64_t each, const void* grid, void* samples, int add, void* stream);
	int (*spread)(void* self, const void* weights, const void* row, int64_t each, const void* samples, void* grid, void* stream);
	int64_t count;		/* samples of an image */
	int64_t size[3];	/* of the grid, z, y and x */
	const unsigned* touched; /* which parts of it they touch, or null (grid.cuh) */
	void* grid;		/* its memory, */
	void* between;		/* and for the samples of one image, where a product goes there and back */
};

#endif /* MRLANG_SAMPLES_H */
