/* The normals of regular patterns, by the number of places that fall on each
 * other (fold.cuh). */
#include "fold.cuh"

namespace mrlang_lines MRLANG_LOCAL {

/* What there is a kernel of its own for.  Places that fall at once: */
#define MRLANG_FOLDS_AT_ONCE(X) X(2) X(3) X(4) X(5) X(6) X(8) X(9) X(10) X(12) X(16)

/* and one axis after the other: the lines (M), then the sets of them (B). */
#define MRLANG_FOLDS_BY_PART(X) \
	X(2, 1) X(2, 2) X(2, 3) X(2, 4) X(3, 1) X(3, 2) X(3, 3) X(3, 4) \
	X(4, 1) X(4, 2) X(4, 3) X(5, 1) X(5, 2) X(5, 3) X(6, 2) X(8, 1) X(8, 2)

/* The longest short line of the one pass: a thread for every place, four side
 * by side. */
static const unsigned longest = 256;

static bool taken(unsigned B, unsigned M, unsigned P, bool transformed)
{
	Length l;

	if (transformed && (!length_of(P, &l) || (0 == tile_of(P))))
		return false;

	if (1 == B)	/* more than the last of them, or a number between: `in_three_any` */
		return (M >= 2) && (M <= 4096);

	if (!transformed || (P > longest))
		return false;

#define X(b, m) if ((b == B) && (m == M)) return true;
	MRLANG_FOLDS_BY_PART(X)
#undef X

	return false;
}

/* Whether the places that fall at once are taken together by a thread. */
static bool at_once(unsigned M)
{
#define X(m) if (m == M) return true;
	MRLANG_FOLDS_AT_ONCE(X)
#undef X

	return false;
}

/* Whether there is a way through all of it: the convolution is a pass between two
 * others, in place. */
static bool takes(const Folded& f)
{
	Length l;

	return taken(f.second.many, f.first.many, f.P, f.transformed) &&
		((nullptr == f.along_x) || ((f.filled >= f.nx) && length_of(f.filled, &l) && (0 != tile_of(f.filled))));
}

/* A place of the image is read and written by the same thread, or by the passes for the
 * same short lines: the answer can lie there where these are for all coils. */
int fold_able(const Folded& f)
{
	const unsigned M = f.first.many;
	bool in_place = true;

	if (!takes(f))
		return 1;

	if (1 < f.second.many)
		in_place = (nullptr == f.along_x);
	else if (!at_once(M) || (!f.transformed && (nullptr != f.along_x)))
		in_place = shared_in_place(f, at_a_time_any(f), least_places());
	else if (f.transformed)
		in_place = shared_in_place(f, at_a_time(f, M), least_places());

	return ABLE | ADDS | (in_place ? IN_PLACE : 0);
}

template <class Map>
static int among(const Folded& f, const Map& map)
{
	const unsigned B = f.second.many, M = f.first.many;

	if (!takes(f))
		return 1;

	Length l = {};

	if (!f.transformed && (nullptr != f.along_x))
		return in_three_any(f, l, nullptr, map, stream());

	if (!f.transformed)
		switch (M) {
#define X(m) case m: return directly<m>(f, map, stream());
		MRLANG_FOLDS_AT_ONCE(X)
#undef X
		default: return in_three_any(f, l, nullptr, map, stream());
		}

	const cplx* const table = twiddles(f.P);

	if (nullptr == table)
		return 1;

	length_of(f.P, &l);
	l.bare = tune().bare;

	if (1 == B)
		switch (M) {
#define X(m) case m: return in_three<m>(f, l, table, map, stream());
		MRLANG_FOLDS_AT_ONCE(X)
#undef X
		default: return in_three_any(f, l, table, map, stream());
		}

#define X(b, m) \
	if ((b == B) && (m == M)) \
		return (nullptr == f.along_x) ? folded<b, m>(f, l, table, map, stream()) \
			: folded_and_along<b, m>(f, l, table, map, stream());

	MRLANG_FOLDS_BY_PART(X)
#undef X

	return 1;
}

int fold_normal(const Folded& f, const Maps& maps) { return among(f, maps); }
int fold_normal(const Folded& f, const PairMaps& maps) { return among(f, maps); }

} // namespace mrlang_lines

/* Whether such a normal has a kernel here: asked before a product with short
 * transforms is taken in place of one with whole ones. */
extern "C" int mrlang_lines_folds(int64_t sets, int64_t places, int64_t length, int64_t transformed)
{
	return mrlang_lines::taken((unsigned)sets, (unsigned)places, (unsigned)length, 0 != transformed) ? 1 : 0;
}
