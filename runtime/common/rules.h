/* The rules that decide, without MLIR: the description of a product and
 * what each of its factors becomes.
 *
 * This header is compiled twice.  The compiler (compiler/lib/Dialect/MRI/
 * EmitLines.cpp) reads the factors out of `mri.compose` and writes the
 * kernels of the passes these rules ask for, when the wheel is built.  The
 * run time (runtime/cpu/rules.cpp, rules_cpu_*.so in the wheel) is asked
 * the same question about the product the user wrote, on a machine that
 * has no compiler.  One source, so that what is asked for at run time is
 * what was written at build time.
 *
 * Nothing here may include MLIR, LLVM, CUDA or Python headers.
 */
#ifndef MRLANG_COMMON_RULES_H
#define MRLANG_COMMON_RULES_H

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace mrlang {
namespace rules {

enum class Kind : int32_t { Other = 0, Multiply = 1, FFT = 2, Pad = 3, Mix = 4, RealPart = 5, Joint = 6, Ramp = 7, Grid = 8 };

/* What a factor does along one axis of its output.  The three first are
 * the terms of Liberman and Poser (Sci Rep 2019), who describe every
 * linear layer of a reconstruction axis by axis: fully connected, shared
 * weights, independent weights.  Everything a rule needs to know about an
 * axis (may a product run in pieces along it, is a weight stored once for
 * it, must a pass hold its whole length) is read off these, whatever the
 * operator is called. */
enum class Along : int32_t {
	Same = 0,    /* shared: every place along the axis is treated alike */
	Each = 1,    /* independent: a weight of its own at every place */
	Mixes = 2,   /* fully connected: an output place needs the whole axis */
	Resizes = 3, /* the axis changes length (zero-fill, crop) */
	Unknown = 4, /* an operator that does not say: nothing may be assumed */
};

/* One factor of a product, in the order of application. */
struct Factor {
	/* One label for each axis of the output, first axis first.  `lead` is
	 * the output's rank less the input's: +1 for a factor that makes a
	 * leading axis (coil maps), -1 for one that sums it away. */
	std::vector<Along> along;
	int lead = 0;
	Kind kind = Kind::Other;
	bool adjoint = false;
	bool corner = false;  /* Pad: the zeros follow the data */
	bool wraps = false;   /* Pad: the data's middle at the start */
	bool centred = false; /* FFT */
	bool inverse = false; /* FFT */
	bool packed = false;  /* Mix: the upper triangle only */
	std::vector<int64_t> axes; /* FFT */
};

/* A transform that stands alone, and the factors its last pass stores. */
struct Stage {
	int fft = -1;
	std::vector<int> after;

	/* What takes the images behind the transform together before the
	 * chain turns back: a packed matrix, or a matrix onto the samples,
	 * the multiplications `after` there, and its adjoint. */
	int mix = -1, down = -1, up = -1;
};

/* What a product becomes as passes of line transforms, built by taking
 * its factors one at a time in the order they are applied.  Each factor is
 * absorbed by a rule, or the product is not one for line kernels.  Factors
 * are named by their place in the product.
 *
 *  - a multiplication before any transform joins what the first pass
 *    loads; after the last transform, what the last pass stores; after a
 *    forward transform it waits, and becomes the middle of one kernel if
 *    the transform back follows, or part of the store if nothing does;
 *  - a zero-fill at the end of the axes joins the forward transform that
 *    follows it (lines are read short), a crop the transform back before
 *    it (lines are written short);
 *  - a transform over several axes is a line transform along each; one
 *    followed by its own adjoint, with only waiting factors between,
 *    shares the pass along the innermost axis with it;
 *  - a packed matrix after a forward transform waits as the
 *    multiplications do, alone;
 *  - a full matrix after a forward transform, multiplications, and its
 *    adjoint wait too: the images behind the transform are added up at
 *    every sample, weighted there, and spread again (segments along the
 *    readout, simultaneous slices);
 *  - a transform along other axes after one that stands alone is a stage
 *    of its own: what waited is stored by the stage before (wave
 *    encoding: along the readout, the wave's phase, along the phase
 *    encodes);
 *  - a transform back in such a chain turns it: from there on every
 *    transform is a stage, along whatever axes, and the chain may end in
 *    the crop that undoes its zero-fill (the normal of the wave encoding:
 *    readout, phase, phase encodes, mask, and the same back).  Where it
 *    turns, a matrix may take several images together (a subspace, or
 *    segments);
 *  - a centred zero-fill before the first transform is part of what the
 *    first pass loads, a centred crop after the last of what the last
 *    stores, and multiplications after the crop follow it there;
 *  - a full matrix before everything else (the Jacobian of a signal model,
 *    from its parameters to the images) is part of what the first pass
 *    loads, with the real part taken before it, and its adjoint after a
 *    transform and its adjoint is part of what the last one stores: the
 *    images themselves are in no volume;
 *  - so is the derivative of coil images by a model's parameters and by the
 *    coil maps together, which makes the coil axis itself.
 */
struct Lines {
	enum State : int32_t { None = 0, Forward = 1, Inverse = 2, Both = 3 };

	std::vector<int> load, waiting, store, tail;
	std::vector<Stage> stages;
	int resize = -1, crop = -1; /* centred */
	int fill = -1;              /* at the end of the axes */
	int fft = -1, back = -1, mix = -1;
	int uncrop = -1;            /* the crop after the transform back */
	int into = -1, from = -1;   /* the matrix loaded through, and stored through */
	int real_in = -1, real_out = -1;
	int down = -1, up = -1;     /* the matrix onto the samples, and its adjoint */
	State lines = None;
	bool cropped = false;
	bool turned = false;        /* stages that go both ways */

	bool absorb(const std::vector<Factor>& all, int at)
	{
		const Factor& f = all[at];

		if ((from >= 0) && ((Kind::RealPart != f.kind) || (Kind::Joint == all[from].kind)))
			return false; /* stored through the matrix: the end */

		if ((real_in >= 0) && (into < 0) && (Kind::Mix != f.kind))
			return false;

		switch (f.kind) {

		case Kind::Pad:
			if (f.wraps)
				return false; /* see `Gridded` */

			if (!f.corner) {

				if (!f.adjoint) {

					if ((lines != None) || (fill >= 0) || (resize >= 0))
						return false;

					resize = at;
					return true;
				}

				if (((lines != Forward) && (lines != Inverse)) || (crop >= 0) || ((resize >= 0) && !turned) || (mix >= 0) || (down >= 0))
					return false;

				crop = at;
				return true;
			}

			if (resize >= 0)
				return false;

			if (!f.adjoint) {

				if ((lines != None) || (fill >= 0))
					return false;

				fill = at;
				return true;
			}

			if ((lines != Both) || (fill < 0) || cropped || !store.empty())
				return false;

			cropped = true;
			uncrop = at;
			return true;

		case Kind::FFT:
			if (f.inverse)
				return false;

			if (lines == None) {

				/* Zero-filled lines are transformed uncentred, there and back. */
				if ((fill >= 0) && (f.adjoint || f.centred))
					return false;

				fft = at;
				lines = f.adjoint ? Inverse : Forward;
				stages.push_back({ at, {} });
				return true;
			}

			if ((down >= 0) != (up >= 0))
				return false;

			if ((lines == Forward) && f.adjoint && (1 == stages.size()) && (resize < 0) && (crop < 0)
			    && (f.axes == all[fft].axes) && (f.centred == all[fft].centred)) {

				lines = Both;
				back = at;
				return true;
			}

			/* A transform back in a chain of stages, and whatever
			 * follows it. */
			if ((lines == Forward) && (f.adjoint || turned)) {

				if ((fill >= 0) || (crop >= 0))
					return false;

				/* The turn is where a matrix can act, once. */
				if (turned && ((mix >= 0) || (down >= 0)))
					return false;

				stages.back().mix = mix;
				stages.back().down = down;
				stages.back().up = up;
				mix = down = up = -1;
				turned = true;
				stages.back().after = std::move(waiting);
				waiting.clear();
				stages.push_back({ at, {} });
				return true;
			}

			/* Another transform in the same direction, along axes none
			 * before it took: a stage of its own. */
			if (((lines == Forward) && !f.adjoint) || ((lines == Inverse) && f.adjoint)) {

				if ((fill >= 0) || (mix >= 0) || (down >= 0) || (crop >= 0))
					return false;

				for (const Stage& st : stages)
					for (int64_t a : all[st.fft].axes)
						if (f.axes.end() != std::find(f.axes.begin(), f.axes.end(), a))
							return false;

				std::vector<int>& held = (lines == Forward) ? waiting : store;

				stages.back().after = std::move(held);
				held.clear();
				stages.push_back({ at, {} });
				return true;
			}

			return false;

		case Kind::RealPart:
			if ((lines == None) && (into < 0) && (real_in < 0) && load.empty() && (fill < 0) && (resize < 0)) {

				real_in = at;
				return true;
			}

			if ((from < 0) || (real_out >= 0))
				return false;

			real_out = at;
			return true;

		case Kind::Joint:
			if (!f.adjoint && (lines == None) && (into < 0) && (real_in < 0) && load.empty() && (fill < 0) && (resize < 0)) {

				into = at;
				return true;
			}

			if (f.adjoint && (lines == Both) && (into >= 0) && (Kind::Joint == all[into].kind) && ((fill < 0) || cropped)) {

				from = at;
				return true;
			}

			return false;

		case Kind::Mix:
			if (!f.packed && !f.adjoint && (lines == None) && (into < 0) && load.empty() && (fill < 0) && (resize < 0)) {

				into = at;
				return true;
			}

			if (!f.packed && f.adjoint && (lines == Both) && (into >= 0) && (Kind::Mix == all[into].kind) && ((fill < 0) || cropped)) {

				from = at;
				return true;
			}

			/* A dense boundary on the adjoint of a multistage chain, or
			 * the end of a chain that turns. The emitter checks the dense
			 * matrix ABI and its spatial axes; not a sample-space mix. */
			if (!f.packed && f.adjoint && (fill < 0) && ((resize < 0) || (crop >= 0))
			    && ((lines == Inverse) || ((lines == Forward) && turned && (into >= 0) && (Kind::Mix == all[into].kind)))) {

				from = at;
				return true;
			}

			if ((lines != Forward) || (mix >= 0) || (up >= 0))
				return false;

			if (!f.packed) {

				if ((down >= 0) != f.adjoint)
					return false;

				if (f.adjoint) {

					up = at;
					return true;
				}

				if (!waiting.empty())
					return false;

				down = at;
				return true;
			}

			if ((down >= 0) || !waiting.empty())
				return false;

			mix = at;
			return true;

		case Kind::Multiply:
			if (crop >= 0) {

				tail.push_back(at);
				return true;
			}

			switch (lines) {

			case None:
				if ((fill >= 0) || (resize >= 0))
					return false;

				load.push_back(at);
				return true;

			case Forward:
				if ((mix >= 0) || (up >= 0))
					return false;

				waiting.push_back(at);
				return true;

			case Inverse:
				store.push_back(at);
				return true;

			case Both:
				if ((fill >= 0) && !cropped)
					return false;

				store.push_back(at);
				return true;
			}

			return false;

		case Kind::Ramp: /* see `Legs` */
		case Kind::Grid:
		case Kind::Other:
			break;
		}

		return false;
	}

	/* Nothing follows: what waited after a transform that stands alone is
	 * stored with it. */
	bool finish(const std::vector<Factor>& all)
	{
		if ((lines == None) || ((fill >= 0) && !((lines == Both) && cropped)))
			return false;

		if ((real_in >= 0) != (real_out >= 0))
			return false;

		if ((into >= 0) || (from >= 0)) {
			if (lines == Both) {
				if ((into >= 0) != (from >= 0))
					return false;
			} else {
				/* The first boundary-chain lowering covers dense Mix at
				 * an end of two or more spatial stages, with no middle
				 * matrix, real projection or joint derivative. */
				if ((stages.size() < 2) || (real_in >= 0) || (real_out >= 0)
				    || ((into >= 0) && (Kind::Mix != all[into].kind))
				    || ((from >= 0) && (Kind::Mix != all[from].kind)))
					return false;
				for (const Stage& st : stages)
					if ((st.mix >= 0) || (st.down >= 0) || (st.up >= 0))
						return false;
				if (turned ? ((into < 0) || (from < 0))
				           : ((lines == Forward) ? ((into < 0) || (from >= 0)) : ((from < 0) || (into >= 0))))
					return false;
			}
		}

		if (lines == Forward) {

			if ((mix >= 0) || (down >= 0))
				return false;

			store = std::move(waiting);
			waiting.clear();
		}

		if (lines != Both) {

			stages.back().after = std::move(store);
			store.clear();
		}

		return true;
	}

	bool take(const std::vector<Factor>& all)
	{
		for (int i = 0; i < (int)all.size(); i++)
			if (!absorb(all, i))
				return false;

		return finish(all);
	}
};

/* A transform along one axis, phases that follow from the place (`Ramp`),
 * and the same transform back is one pass over the lines along that axis: a
 * leg.  Legs follow each other along any axes, each on what the one before
 * left (a rotation is five shears), and one volume takes them all.  What
 * comes before the first is part of what it loads, what follows the last
 * part of what it stores.
 *
 * Consecutive legs along the outer axes have the places along the innermost
 * one in common, so a few of these are taken through all of them at once: a
 * trip.  A leg along the innermost axis is a trip of its own. */
struct Legs {
	struct Leg {
		int fft = -1, back = -1;
		int64_t axis = 0;
		std::vector<int> ramps;
	};

	std::vector<int> load, store;
	std::vector<Leg> legs;

	bool take(const std::vector<Factor>& all)
	{
		bool open = false;

		for (int i = 0; i < (int)all.size(); i++) {

			const Factor& f = all[i];

			switch (f.kind) {

			case Kind::Multiply:
				if (open)
					return false;

				(legs.empty() ? load : store).push_back(i);
				break;

			case Kind::Ramp:
				if (!open || (f.axes != std::vector<int64_t>{ legs.back().axis }))
					return false;

				legs.back().ramps.push_back(i);
				break;

			case Kind::FFT:
				if ((1 != f.axes.size()) || f.inverse || f.centred || !store.empty())
					return false;

				if (f.adjoint != open)
					return false;

				if (open) {

					if (legs.back().ramps.empty() || (legs.back().axis != f.axes[0]))
						return false;

					legs.back().back = i;

				} else {

					legs.push_back({ i, -1, f.axes[0], {} });
				}

				open = !open;
				break;

			default:
				return false;
			}
		}

		return !open && !legs.empty();
	}

	/* The first leg of every trip, and the number of legs behind them. */
	std::vector<int> trips(int64_t innermost) const
	{
		std::vector<int> out;

		for (int i = 0; i < (int)legs.size(); i++)
			if ((0 == i) || (innermost == legs[i].axis) || (innermost == legs[i - 1].axis))
				out.push_back(i);

		out.push_back((int)legs.size());
		return out;
	}
};

/* Samples off the grid: multiplications, a zero-fill that wraps, the transform along
 * all axes and the samples read off the grid; the same backwards; or the one after
 * the other, for a coil at a time, whose samples alone lie between them.  The
 * multiplications are part of what the first pass loads and the last one stores. */
struct Gridded {
	std::vector<int> load, store;
	int grid = -1, back = -1; /* the samples read, and spread */

	bool take(const std::vector<Factor>& all)
	{
		const int count = (int)all.size();
		int i = 0;

		const auto is = [&](int at, Kind kind, bool adjoint) {

			return (at < count) && (kind == all[at].kind) && (adjoint == all[at].adjoint);
		};

		const auto transform = [&](int at) { return !all[at].inverse && !all[at].centred; };

		for (; (i < count) && (Kind::Multiply == all[i].kind); i++)
			load.push_back(i);

		if (is(i, Kind::Pad, false)) {

			if (!all[i].wraps || !is(i + 1, Kind::FFT, false) || !transform(i + 1) || !is(i + 2, Kind::Grid, false))
				return false;

			grid = i + 2;
			i += 3;

			if (i == count)
				return true;

		} else if (!load.empty()) {

			return false;
		}

		if (!is(i, Kind::Grid, true) || !is(i + 1, Kind::FFT, true) || !transform(i + 1) || !is(i + 2, Kind::Pad, true) || !all[i + 2].wraps)
			return false;

		back = i;

		for (i += 3; (i < count) && (Kind::Multiply == all[i].kind); i++)
			store.push_back(i);

		return i == count;
	}
};

/* Along which axes of its output a product can be applied in pieces: an
 * axis no factor mixes or resizes, back to the input or to the factor
 * that makes it.  This is the rule behind slabs over coils, frames or
 * items, read off the labels alone.  `rank`: of the product's output. */
inline std::vector<bool> separable(const std::vector<Factor>& all, int rank)
{
	std::vector<bool> out(rank, false);

	for (int k = 0; k < rank; k++) {

		int a = k;
		bool ok = true;

		for (int i = (int)all.size() - 1; ok && (i >= 0); i--) {

			const Factor& f = all[i];

			if ((a < 0) || (a >= (int)f.along.size())) {

				ok = false;
				break;
			}

			const Along l = f.along[a];

			if ((Along::Mixes == l) || (Along::Resizes == l) || (Along::Unknown == l))
				ok = false;

			if ((f.lead > 0) && (a < f.lead))
				break; /* made here: nothing before it has the axis */

			a -= f.lead;
		}

		out[k] = ok;
	}

	return out;
}

/* The readout rule (Anderson, Tamir et al., arXiv 1809.04195, section on
 * the fully sampled readout): along an axis that a transform mixes and
 * that everything applied after it treats alike at every place (a mask
 * that is the same along the readout), the transform commutes with what
 * follows and can be applied to the data once, F_x^H y.  If nothing before
 * the transform mixes the axis either, the product then runs in pieces
 * along it: one problem for each place along the readout, independent of
 * the others.
 *
 * For each axis of the output: the factor whose transform along it moves
 * to the data, or -1. */
inline std::vector<int> readout(const std::vector<Factor>& all, int rank)
{
	std::vector<int> out(rank, -1);

	for (int k = 0; k < rank; k++) {

		int a = k;
		int found = -1;
		bool ok = true;

		for (int i = (int)all.size() - 1; ok && (i >= 0); i--) {

			const Factor& f = all[i];

			if ((a < 0) || (a >= (int)f.along.size())) {

				ok = false;
				break;
			}

			const Along l = f.along[a];

			if (found < 0) {

				/* after the transform: alike at every place */
				if ((Along::Mixes == l) && (Kind::FFT == f.kind) && (0 == f.lead))
					found = i;
				else if (Along::Same != l)
					ok = false;

			} else if ((Along::Same != l) && (Along::Each != l)) {

				ok = false; /* before it: in pieces */
			}

			if ((f.lead > 0) && (a < f.lead))
				break;

			a -= f.lead;
		}

		if (ok && (found >= 0))
			out[k] = found;
	}

	return out;
}

/* What a factor became, for whoever asks from outside (Python, a plan's
 * text): its part and, for a part of a stage, which stage. */
enum class Part : int32_t {
	Load = 1,     /* in what the first pass loads */
	Middle = 2,   /* between a transform and its adjoint, in one kernel */
	Store = 3,    /* in what a stage's last pass stores */
	Tail = 4,     /* after the crop, in the last store */
	Transform = 5,
	Back = 6,     /* the adjoint that shares the innermost pass */
	Fill = 7,
	Crop = 8,
};

inline void describe(const Lines& l, int count, int32_t* part, int32_t* stage)
{
	std::fill(part, part + count, 0);
	std::fill(stage, stage + count, -1);

	auto all = [&](const std::vector<int>& v, Part p, int s) {
		for (int i : v) {
			part[i] = (int32_t)p;
			stage[i] = s;
		}
	};
	auto one = [&](int i, Part p, int s) {
		if (i >= 0) {
			part[i] = (int32_t)p;
			stage[i] = s;
		}
	};
	const int last = (int)l.stages.size() - 1;

	all(l.load, Part::Load, 0);
	all(l.waiting, Part::Middle, 0);
	all(l.store, Part::Store, last);
	all(l.tail, Part::Tail, last);
	one(l.mix, Part::Middle, 0);
	one(l.fill, Part::Fill, 0);
	one(l.resize, Part::Fill, 0);
	one(l.crop, Part::Crop, last);
	one(l.uncrop, Part::Crop, last);
	one(l.back, Part::Back, 0);
	if (l.lines != Lines::Both) {
		one(l.into, Part::Load, 0);
		one(l.from, l.crop >= 0 ? Part::Tail : Part::Store, last);
	}

	for (int s = 0; s <= last; s++) {
		one(l.stages[s].fft, Part::Transform, s);
		all(l.stages[s].after, Part::Store, s);
	}
}

} // namespace rules
} // namespace mrlang

#endif
