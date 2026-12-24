/* What crosses the boundary: a product as numbers, the same for both
 * libraries.  A product is a count and then WORDS values for each factor,
 * in the order of the product (the last is applied first):
 *
 *   kind, adjoint, a, b, axis, flag, rank in, rank out, rank of a
 *
 * `a` and `b` name weights (their place in the caller's list, or -1).
 * The answer is a list of made weights and a list of factors:
 *
 *   made, then for each: recipe, a, b, set        (its name: MADE + place)
 *   factors, then for each: kind, adjoint, a, b, axis, flag
 *
 * where a Sum is followed by its terms, each a list of factors.
 */
#pragma once
#include <cstdint>

enum { WORDS = 9, MADE = 1000 };
enum Kind : int64_t { Multiply = 1, FFT = 2, Pad = 3, Mix = 4, Nufft = 7, Sum = 8 };
enum Recipe : int64_t { Energy = 1, Gram = 2, Transfer = 3, Ramp = 4 };
/* Nufft: axis = spatial axes, flag = sets + (real basis ? 256 : 0)
 * Mix: flag 1 = packed.  Pad: flag 1 = corner.  FFT: axis = transformed
 * axes from the end, flag 1 = centred. */
