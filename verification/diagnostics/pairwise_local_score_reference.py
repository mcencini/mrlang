"""Small exact local pair-score/window reference, independent of #151 lowering.

Tests logical read offsets, validity, overlap reuse, real derivatives of complex
pair scores and a discrete candidate-selection convention. Not a runtime/DSL,
implementation of similar patches, or hardware/performance test.
"""

import itertools
import random
import unittest


def points(shape):
    return tuple(itertools.product(*(range(n) for n in shape)))


def plus(a, b):
    return tuple(i + j for i, j in zip(a, b, strict=True))


def abs2(x):
    return x.real * x.real + x.imag * x.imag


def real_inner(a, b):
    return (a.conjugate() * b).real


def squared(a, b):
    return abs2(a - b), 2 * (a - b), 2 * (b - a)


def product(a, b):
    # A second nonlinear pair expression, not a proposed search metric.
    return abs2(a) * abs2(b), 2 * a * abs2(b), 2 * b * abs2(a)


def read_index(p, c, shape, modes, allowed):
    """Return (valid, physical_key); a valid None key is constant zero exterior.

    A masked interior read or a rejected exterior read is invalid, distinct
    from reading a zero. This reference rejects a candidate on any invalid read.
    The ordering of mixed-axis validity is explicitly: reject beats zero.
    """
    q, exterior = [], False
    for i, n, mode in zip(p, shape, modes, strict=True):
        if mode == "reject" and not 0 <= i < n:
            return False, None
        if mode == "zero":
            exterior |= not 0 <= i < n
            q.append(i)
        elif mode == "periodic":
            q.append(i % n)
        elif mode == "clamp":
            q.append(max(0, min(n - 1, i)))
        elif mode == "reject":
            q.append(i)
        else:
            raise ValueError(mode)
    if exterior:
        return True, None
    key = tuple(q), c
    return key in allowed, key


def direct_scores(shape, modes, refs, window, offsets, channels, allowed, x, expr):
    """Independent written-out evaluation (no source-index or pair cache)."""
    scores = []
    for r, enabled in refs:
        for d in offsets:
            if not enabled:
                scores.append(None)
                continue
            total, valid = 0, True
            for w in window:
                p = plus(r, w)
                for c in range(channels):
                    values = []
                    for where in (p, plus(p, d)):
                        q = list(where)
                        zero, good = False, True
                        for axis, (n, mode) in enumerate(zip(shape, modes, strict=True)):
                            v = q[axis]
                            if mode == "periodic":
                                q[axis] = v % n
                            elif mode == "clamp":
                                q[axis] = min(n - 1, max(v, 0))
                            elif mode == "zero":
                                zero |= v < 0 or v >= n
                            elif mode == "reject":
                                good &= 0 <= v < n
                            else:
                                raise ValueError(mode)
                        key = tuple(q), c
                        if not good or (not zero and key not in allowed):
                            valid = False
                            break
                        values.append(0j if zero else x[key])
                    if len(values) == 2:
                        total += expr(*values)[0]
            scores.append(total if valid else None)
    return scores


def pair_rows(shape, modes, refs, window, offsets, channels, allowed, x, expr):
    """One local expression at (p,d,c), then a window multiset over these pairs.

    When an occurrence refers to a cached pair, it is still an occurrence;
    neither repeated window offsets nor aliased reads are deduplicated.
    Each row contains (score, first column, first gradient, second ...).
    """
    rows, cache = [], {}
    for r, enabled in refs:
        for d in offsets:
            if not enabled:
                rows.append(None)
                continue
            terms, valid = [], True
            for w in window:
                p = plus(r, w)
                for c in range(channels):
                    key = p, d, c
                    if key not in cache:
                        va, ka = read_index(p, c, shape, modes, allowed)
                        vb, kb = read_index(plus(p, d), c, shape, modes, allowed)
                        if not va or not vb:
                            cache[key] = None
                        else:
                            a = x[ka] if ka is not None else 0j
                            b = x[kb] if kb is not None else 0j
                            value, ga, gb = expr(a, b)
                            cache[key] = value, ka, ga, kb, gb
                    pair = cache[key]
                    if pair is None:
                        valid = False
                    else:
                        terms.append(pair)
            rows.append(terms if valid else None)
    return rows, cache


def scores(rows):
    return [None if row is None else sum(term[0] for term in row) for row in rows]


def jvp(rows, h):
    # Real derivatives of complex input and real score.
    return [
        None
        if row is None
        else sum(
            real_inner(ga, h.get(a, 0j)) + real_inner(gb, h.get(b, 0j))
            for _, a, ga, b, gb in row
        )
        for row in rows
    ]


def vjp(rows, keys, y):
    result = dict.fromkeys(keys, 0j)
    for row, weight in zip(rows, y, strict=True):
        if row is None:
            continue
        for _, a, ga, b, gb in row:
            # Even a==b is two arithmetic contributions. Exterior constants
            # have no input column and hence no derivative with respect to x.
            if a is not None:
                result[a] += ga * weight
            if b is not None:
                result[b] += gb * weight
    return result


def unshifted_reach(window, offsets):
    """Logical offsets relative to the reference, before boundary folding."""
    return set(window) | {plus(w, d) for w in window for d in offsets}


def patch_starts(shape, side, step):
    axes = [
        [min(i * step, n - w) for i in range((n - w + step - 1) // step + 1)]
        for n, w in zip(shape, side, strict=True)
    ]
    return tuple(itertools.product(*axes))


def select_k(values, offsets, k):
    """Finite exact scores; invalid candidates excluded, tie by norm then index.

    This mirrors the current finite/no-NaN similar patch order. Exact ties
    are distinct from near ties in any finite-precision distance algorithm.
    """
    if k < 1 or len(values) != len(offsets):
        raise ValueError("invalid selection shape or K")
    valid = [i for i, val in enumerate(values) if val is not None]
    order = sorted(valid, key=lambda i: (values[i], sum(d * d for d in offsets[i]), i))
    if len(order) < k:
        raise ValueError("not enough valid candidates")
    return order[:k]


class LocalPairReference(unittest.TestCase):
    def test_exact_random_scores_jvp_vjp_and_row_partitions(self):
        rng = random.Random(287328)
        valid_rows = nonzero_tangents = 0
        for _ in range(128):
            shape = tuple(rng.randrange(1, 5) for _ in range(rng.randrange(1, 4)))
            dims = len(shape)
            modes = tuple(
                rng.choice(("periodic", "clamp", "zero", "reject")) for _ in shape
            )
            channels = rng.randrange(1, 3)
            keys = [(p, c) for p in points(shape) for c in range(channels)]
            allowed = {key for key in keys if rng.randrange(5)}
            refs = [(p, bool(rng.randrange(4))) for p in points(shape)]
            # Repeated references and window terms are real occurrences.
            refs.append(refs[0])
            window = [(0,) * dims, (0,) * dims, tuple(rng.randrange(-1, 2) for _ in shape)]
            offsets = [(0,) * dims, tuple(rng.randrange(-2, 3) for _ in shape)]
            x = {key: complex(rng.randrange(-2, 3), rng.randrange(-2, 3)) for key in keys}
            h = {key: complex(rng.randrange(-2, 3), rng.randrange(-2, 3)) for key in keys}
            y = [rng.randrange(-2, 3) for _ in range(len(refs) * len(offsets))]
            for expr in (squared, product):
                def direct(field):
                    return direct_scores(
                        shape, modes, refs, window, offsets, channels, allowed, field, expr
                    )

                rows, cache = pair_rows(
                    shape, modes, refs, window, offsets, channels, allowed, x, expr
                )
                self.assertEqual(scores(rows), direct(x))
                self.assertLessEqual(len(cache), len(refs) * len(offsets) * len(window) * channels)

                # Scores are degree <=4 polynomials along this real line.
                # The symmetric five-point identity is exact in this finite
                # integer-valued example, not numerical finite-difference evidence.
                samples = [
                    direct({key: x[key] + t * h[key] for key in keys})
                    for t in (-2, -1, 1, 2)
                ]
                want = [
                    None if a is None else (a - 8 * b + 8 * c - d) / 12
                    for a, b, c, d in zip(*samples, strict=True)
                ]
                tangents = jvp(rows, h)
                self.assertEqual(tangents, want)
                valid_rows += sum(t is not None for t in tangents)
                nonzero_tangents += sum(t is not None and t != 0 for t in tangents)

                back = vjp(rows, keys, y)
                self.assertEqual(
                    sum(w*t for w, t in zip(y, tangents, strict=True) if t is not None),
                    sum(real_inner(h[k], back[k]) for k in keys),
                )
                halves = [
                    vjp(
                        [row if i % 2 == side else None for i, row in enumerate(rows)],
                        keys, y,
                    )
                    for side in (0, 1)
                ]
                self.assertEqual(back, {k: halves[0][k] + halves[1][k] for k in keys})

        self.assertGreater(valid_rows, 0)
        self.assertGreater(nonzero_tangents, 0)

    def test_periodic_aliases_duplicate_window_and_real_gradient(self):
        # Both reads of offset +1 alias on size one. Product's two leaves
        # and two window occurrences all contribute; squared difference cancels.
        shape, modes = (1,), ("periodic",)
        key = ((0,), 0)
        x = {key: 1 + 1j}
        args = shape, modes, [((0,), True)], [(0,), (0,)], [(1,)], 1, {key}, x
        rows, cache = pair_rows(*args, product)
        self.assertEqual(len(cache), 1)
        self.assertEqual(scores(rows), [8])
        self.assertEqual(vjp(rows, x, [1]), {key: 16 + 16j})
        rows, _ = pair_rows(*args, squared)
        self.assertEqual(scores(rows), [0])
        self.assertEqual(vjp(rows, x, [1]), {key: 0j})

    def test_zero_is_not_invalid_and_masks_do_not_renormalize(self):
        x = {((0,), 0): 2 + 0j, ((1,), 0): 3 + 0j}
        args = [((0,), True), ((0,), False)], [(0,)], [(-1,), (1,)], 1
        modes = ("zero",)
        allowed = {((0,), 0)}  # mask interior +1, but not zero exterior
        rows, _ = pair_rows((2,), modes, *args, allowed, x, squared)
        self.assertEqual(scores(rows), [4, None, None, None])
        self.assertEqual(vjp(rows, x, [1, 1, 1, 1]), {((0,), 0): 4 + 0j, ((1,), 0): 0j})
        rows, _ = pair_rows((2,), ("reject",), *args, allowed, x, squared)
        self.assertEqual(scores(rows), [None] * 4)

    def test_native_like_window_fit_overlap_and_ties(self):
        shape, side = (5,), (2,)
        refs = [(p, True) for p in patch_starts(shape, side, step=2)]
        self.assertEqual(refs, [((0,), True), ((2,), True), ((3,), True)])
        window, offsets = [(0,), (1,)], [(-1,), (0,), (1,)]
        x = {(p, 0): 1 + 2j for p in points(shape)}
        rows, cache = pair_rows(shape, ("reject",), refs, window, offsets, 1, set(x), x, squared)
        values = scores(rows)
        self.assertEqual(values, [None, 0, 0, 0, 0, 0, 0, 0, None])
        self.assertLess(len(cache), len(refs) * len(window) * len(offsets))
        chosen = [select_k(values[i : i + 3], offsets, 2) for i in (0, 3, 6)]
        self.assertEqual(chosen, [[1, 2], [1, 0], [1, 0]])
        self.assertEqual(unshifted_reach(window, offsets), {(-1,), (0,), (1,), (2,)})
        self.assertRaises(ValueError, select_k, values[:3], offsets, 3)

        # A hard ranking is a discrete output; an arbitrarily small
        # perturbation at this tie switches the selected index. No JVP/VJP
        # for the indices is asserted by the smooth score tests above.
        offsets = [(-1,), (1,)]
        self.assertEqual(select_k([1, 1], offsets, 1), [0])
        for epsilon in (2**-10, 2**-20, 2**-30):
            self.assertEqual(select_k([(1 + epsilon) ** 2, 1], offsets, 1), [1])


if __name__ == "__main__":
    unittest.main()
