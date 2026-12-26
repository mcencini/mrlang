/* The table of exp(-2 pi i k / P) for the host: included once, by the
 * translation unit that defines mrlang_lines::twiddles there. */
#pragma once

#include <cmath>
#include <map>
#include <vector>

#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

inline std::vector<cplx> table_of(unsigned P)
{
	std::vector<cplx> t(P);

	for (unsigned k = 0; k < P; k++) {

		const double a = -2. * 3.14159265358979323846 * (double)k / (double)P;
		t[k].x = (float)cos(a);
		t[k].y = (float)sin(a);
	}

	return t;
}

} // namespace mrlang_lines
