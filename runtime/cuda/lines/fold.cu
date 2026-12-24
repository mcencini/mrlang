/* The one-pass normals of regular patterns, by the number of places that fall
 * on each other (fold.cuh). */
#include "fold.cuh"

#include <stdlib.h>

namespace mrlang_lines {

/* What there is a kernel for.  Both axes at once, or one alone: B is 1.  The
 * lines (M), then the other axis (B). */
#define MRLANG_FOLDS(X) \
	X(1, 2) X(1, 3) X(1, 4) X(1, 5) X(1, 6) X(1, 8) X(1, 9) X(1, 10) X(1, 12) X(1, 16) \
	X(2, 1) X(2, 2) X(2, 3) X(2, 4) X(3, 1) X(3, 2) X(3, 3) X(3, 4) \
	X(4, 1) X(4, 2) X(4, 3) X(5, 1) X(5, 2) X(5, 3) X(6, 2) X(8, 1) X(8, 2)

#define MRLANG_FOLDS_AT_ONCE(X) \
	X(1, 2) X(1, 3) X(1, 4) X(1, 5) X(1, 6) X(1, 8) X(1, 9) X(1, 10) X(1, 12) X(1, 16)

/* With twice the threads and half the registers, for the comparison. */
#define MRLANG_FOLDS_WIDE(X) X(1, 6) X(1, 8) X(3, 2) X(5, 2)

/* MRLANG_FOLD: 1, one pass; 2, one pass with wider tiles; 3, three passes.  For
 * the comparison on a card, until one of them is the choice. */
static int way(void)
{
	const char* asked = getenv("MRLANG_FOLD");
	return (nullptr == asked) ? 1 : atoi(asked);
}

/* The longest short line: a thread for every place, four side by side. */
static const unsigned longest = 256;

static bool taken(unsigned B, unsigned M, unsigned P, bool transformed)
{
	Length l;

	if ((P > longest) || (transformed && !length_of(P, &l)))
		return false;

#define X(b, m) if ((b == B) && (m == M)) return true;
	MRLANG_FOLDS(X)
#undef X

	return false;
}

template <class Map>
static int among(const Folded& f, const Map& map)
{
	Length l = {};
	const cplx* table = nullptr;

	if (!taken(f.second.many, f.first.many, f.P, f.transformed))
		return 1;

	if (f.transformed) {

		length_of(f.P, &l);
		table = twiddles(f.P);

		if (nullptr == table)
			return 1;

		l.bare = tune().bare;
	}

	/* Three passes, where all places fall at once. */
	if ((3 == way()) && f.transformed && (1 == f.second.many))
		switch (f.first.many) {
#define X(B, M) case M: return in_three<M>(f, l, table, map, stream());
		MRLANG_FOLDS_AT_ONCE(X)
#undef X
		}

#define X(B, M) \
	if ((2 == way()) && (B == f.second.many) && (M == f.first.many)) \
		return folded<896, B, M>(f, l, table, map, stream());

	MRLANG_FOLDS_WIDE(X)
#undef X

#define X(B, M) \
	if ((B == f.second.many) && (M == f.first.many)) \
		return folded<512, B, M>(f, l, table, map, stream());

	MRLANG_FOLDS(X)
#undef X

	return 1;
}

int fold_normal(const Folded& f, const Maps& maps) { return among(f, maps); }
int fold_normal(const Folded& f, const PairMaps& maps) { return among(f, maps); }

} // namespace mrlang_lines

/* Whether such a normal runs in one pass: asked before a product with short
 * transforms is taken in place of one with whole ones. */
extern "C" int mrlang_lines_folds(int64_t sets, int64_t places, int64_t length, int64_t transformed)
{
	return mrlang_lines::taken((unsigned)sets, (unsigned)places, (unsigned)length, 0 != transformed) ? 1 : 0;
}
