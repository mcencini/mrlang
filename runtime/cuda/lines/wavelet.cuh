/* Periodic wavelet transforms, all axes of a level in one pass (../levels.cuh):
 * what `mri-emit-lines` calls for a product of `mri.dwt` steps that make whole
 * levels (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitLevels`).
 */
#ifndef MRLANG_WAVELET_CUH
#define MRLANG_WAVELET_CUH

#include "lines.cuh"

namespace mrlang_lines MRLANG_LOCAL {

/* `extents`: a row for every step, as many as `levels` times `axes`, those of
 * a level by the axis they go along, which `along` has. */
struct Waves {

	unsigned rank, axes, levels;
	const unsigned* along;
	const int64_t* shape;
	const int64_t* extents;
	const float* filters;	/* (2, taps) */
	int64_t taps, apart;
	const cplx* src;
	cplx* dst;
	bool back;
};

int waved(const Waves& w);

} // namespace mrlang_lines

#endif
