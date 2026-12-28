/* The deciding rules (runtime/common/rules.h) for the run time: asked
 * about the product the user wrote, on a machine without a compiler. */
#include <cstdint>
#include <vector>

#include "../common/rules.h"

using namespace mrlang::rules;

/* What the line-kernel rules make of a product.
 *
 * `in`: the number of factors, then eight values for each in the order of
 * application: kind, adjoint, flags (1 corner, 2 centred, 4 inverse,
 * 8 packed, 16 wraps), the number of axes (at most four), the axes.
 * `out`: the state (1 forward, 2 adjoint, 3 a transform and its adjoint
 * around a middle), the number of stages, then for each factor its part
 * (rules.h, `Part`) and its stage.
 * Returns 1 if the rules take the product, 0 if not.
 */
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_rules(const int64_t* in, int32_t* out)
{
	const int count = (int)in[0];
	std::vector<Factor> all(count);

	for (int i = 0; i < count; i++) {

		const int64_t* f = in + 1 + 8 * i;

		all[i].kind = (Kind)f[0];
		all[i].adjoint = 0 != f[1];
		all[i].corner = 0 != (f[2] & 1);
		all[i].centred = 0 != (f[2] & 2);
		all[i].inverse = 0 != (f[2] & 4);
		all[i].packed = 0 != (f[2] & 8);
		all[i].wraps = 0 != (f[2] & 16);

		if ((f[3] < 0) || (f[3] > 4))
			return 0;

		all[i].axes.assign(f + 4, f + 4 + f[3]);
	}

	Lines lines;

	if (!lines.take(all))
		return 0;

	out[0] = (int32_t)lines.lines;
	out[1] = (int32_t)lines.stages.size();

	std::vector<int32_t> part(count), stage(count);

	describe(lines, count, part.data(), stage.data());

	for (int i = 0; i < count; i++) {

		out[2 + 2 * i] = part[i];
		out[3 + 2 * i] = stage[i];
	}

	return 1;
}

/* Along which axes of its output a product can run in pieces.
 *
 * `in`: the number of factors and the rank of the product's output, then
 * for each factor in the order of application: `lead` (its output's rank
 * less its input's), the rank of its output (at most eight) and eight
 * labels (rules.h, `Along`), first axis first.
 * `out`: one value for each axis of the output, 1 where it can.
 * Returns the number of such axes, or -1 for a description it cannot read.
 */
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_rules_separable(const int64_t* in, int32_t* out)
{
	const int count = (int)in[0];
	const int rank = (int)in[1];
	std::vector<Factor> all(count);

	for (int i = 0; i < count; i++) {

		const int64_t* f = in + 2 + 10 * i;

		if ((f[1] < 0) || (f[1] > 8))
			return -1;

		all[i].lead = (int)f[0];

		for (int k = 0; k < f[1]; k++)
			all[i].along.push_back((Along)f[2 + k]);
	}

	int64_t found = 0;
	const std::vector<bool> free = separable(all, rank);

	for (int k = 0; k < rank; k++) {

		out[k] = free[k] ? 1 : 0;
		found += out[k];
	}

	return found;
}

/* The readout rule: transforms that move to the data.
 *
 * `in`: as for `mrlang_cpu_rules_separable`, with two more values for each
 * factor (twelve in all): its kind (rules.h, `Kind`) and whether it is an
 * adjoint.
 * `out`: for each axis of the output, the factor (in the order of
 * application) whose transform along it moves to the data, or -1.
 * Returns the number of such axes, or -1 for a description it cannot read.
 */
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cpu_rules_readout(const int64_t* in, int32_t* out)
{
	const int count = (int)in[0];
	const int rank = (int)in[1];
	std::vector<Factor> all(count);

	for (int i = 0; i < count; i++) {

		const int64_t* f = in + 2 + 12 * i;

		if ((f[1] < 0) || (f[1] > 8))
			return -1;

		all[i].lead = (int)f[0];

		for (int a = 0; a < (int)f[1]; a++)
			all[i].along.push_back((Along)f[2 + a]);

		all[i].kind = (Kind)f[10];
		all[i].adjoint = 0 != f[11];
	}

	const std::vector<int> found = readout(all, rank);
	int64_t n = 0;

	for (int k = 0; k < rank; k++) {

		out[k] = found[k];
		n += found[k] >= 0;
	}

	return n;
}
