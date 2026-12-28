"""Exact rational oracle for #254 guarded dictionary candidate selection.

No torch, MRLang, NumPy, low-precision hardware or FP32 scoring is involved.
The small oracle's certified bounds enclose the mathematical score evaluated
with exact rational decoded components. They do NOT certify rounding of the
production exhaustive floating-point scorer; that is a separate obligation.
"""

import itertools
import random
import unittest
from fractions import Fraction


def square(z):
    return z[0] ** 2 + z[1] ** 2


def conj_dot(atom, signal):
    assert len(atom) == len(signal)
    re, im = Fraction(0), Fraction(0)
    for (a, b), (x, y) in zip(atom, signal, strict=True):
        re += a * x + b * y
        im += a * y - b * x
    return re, im


def score(atom, signal):
    # This works for non-unit atoms too. Quantization fixtures construct
    # unit atoms exactly, so the denominator is exactly one for those.
    norm2 = sum(square(z) for z in atom)
    if norm2 == 0:
        raise ValueError("zero atom")
    return square(conj_dot(atom, signal)) / norm2


def scale(atom, signal):
    norm2 = sum(square(z) for z in atom)
    re, im = conj_dot(atom, signal)
    return re / norm2, im / norm2


def project(atom, gain):
    x, y = gain
    return tuple((a * x - b * y, a * y + b * x) for a, b in atom)


def first_winner(indices, exact_score):
    """Streaming reference scan with original-index tie break."""
    answer = None
    best = None
    for i in indices:
        value = exact_score(i)
        if answer is None or value > best or (value == best and i < answer):
            answer, best = i, value
    if answer is None:
        raise ValueError("empty candidate set")
    return answer, best


def valid_interval(interval):
    if not isinstance(interval, tuple) or len(interval) != 2:
        return False
    lo, hi = interval
    # Only certified exact finite values are accepted by this oracle.
    # An external caller is responsible for certificate provenance.
    return (
        isinstance(lo, (int, Fraction))
        and isinstance(hi, (int, Fraction))
        and lo <= hi
    )


def guarded_rerank(count, interval_at, exact_score, *, capacity=None):
    """Two-pass bounded reference logic; no stored score or candidate matrix.

    interval_at(i) may be recomputed and must denote the same immutable
    certified interval in both passes. If a valid certificate is unavailable
    or a candidate cap would be exceeded, exhaustively use the same reference
    scorer rather than silently truncating. A streamed implementation need
    not cap the number of candidates; a capped one must preserve this policy.
    """
    if count <= 0:
        raise ValueError("empty dictionary")
    if exact_score is None:
        raise ValueError("exact reference scorer is required")

    def fallback(reason):
        return (*first_winner(range(count), exact_score), reason, count)

    threshold = None
    for i in range(count):
        interval = interval_at(i)
        if not valid_interval(interval):
            return fallback("uncertified")
        lo, _ = interval
        if threshold is None or lo > threshold:
            threshold = lo

    # Only the threshold, current winning score and atom index, and a count
    # are state beyond the original data. No candidate list is materialized.
    candidates = 0

    def retained():
        nonlocal candidates
        for i in range(count):
            interval = interval_at(i)
            if not valid_interval(interval):
                raise InvalidCertificate
            _, hi = interval
            if hi >= threshold:
                candidates += 1
                if capacity is not None and candidates > capacity:
                    raise CandidateOverflow
                yield i

    try:
        index, best = first_winner(retained(), exact_score)
    except CandidateOverflow:
        return fallback("capacity")
    except InvalidCertificate:
        return fallback("uncertified")

    return index, best, "guarded", candidates


class CandidateOverflow(Exception):
    pass


class InvalidCertificate(Exception):
    pass


def retained_indices(intervals, *, strict=False):
    """Tiny list-based independent threshold oracle (test only)."""
    threshold = max(lo for lo, _ in intervals)
    if strict:
        return [i for i, (_, hi) in enumerate(intervals) if hi > threshold]
    return [i for i, (_, hi) in enumerate(intervals) if hi >= threshold]


def unit_vector(parts):
    """Exact stereographic parameterization of a Euclidean unit sphere."""
    t2 = sum((x * x for x in parts), Fraction(0))
    denominator = 1 + t2
    return [(1 - t2) / denominator] + [2 * x / denominator for x in parts]


def random_atom(rng, length, complex_atom):
    dimensions = length * (2 if complex_atom else 1)
    t = [Fraction(rng.randrange(-7, 8), 8) for _ in range(dimensions - 1)]
    values = unit_vector(t)
    if complex_atom:
        return tuple(zip(values[::2], values[1::2], strict=True))
    return tuple((value, Fraction(0)) for value in values)


def quantize(atom, step):
    """Nearest rational-grid rounding of finite values without saturation."""
    return tuple((round(a / step) * step, round(b / step) * step) for a, b in atom)


def quantized_interval(atom, signal, step, *, complex_atom):
    """Exact componentwise rounding envelope using only a half-step bound.

    The stored full-precision atom is unit norm in these fixtures. This
    bound assumes exact accumulation after grid decoding, no voxel
    quantization and no saturation/overflow. It is not a float error bound.
    """
    decoded = quantize(atom, step)
    re, im = conj_dot(decoded, signal)
    delta = step / 2
    # If atoms are real, the imaginary coefficients remain exactly zero.
    xsum = sum(abs(x) for x, _ in signal)
    ysum = sum(abs(y) for _, y in signal)
    re_error = delta * (xsum + (ysum if complex_atom else 0))
    im_error = delta * (ysum + (xsum if complex_atom else 0))
    low = max(0, abs(re) - re_error) ** 2 + max(0, abs(im) - im_error) ** 2
    high = (abs(re) + re_error) ** 2 + (abs(im) + im_error) ** 2
    return (re * re + im * im), (low, high)


class TestIntervals(unittest.TestCase):
    def test_exhaustive_small_intervals(self):
        cases = 0
        # All three-atom scores in {0, 1, 2}, with independently chosen
        # exact (zero width) or width-one deviations on either side.
        for scores in itertools.product(range(3), repeat=3):
            for widths in itertools.product((0, 1), repeat=6):
                intervals = [
                    (s - widths[2 * i], s + widths[2 * i + 1])
                    for i, s in enumerate(scores)
                ]
                keep = retained_indices(intervals)
                winners = [i for i, s in enumerate(scores) if s == max(scores)]
                self.assertTrue(set(winners).issubset(keep))
                # Rescoring in reversed physical order must still choose
                # the smallest ORIGINAL index among reference-max scorers.
                exhaustive = first_winner(reversed(range(3)), scores.__getitem__)
                rerank = first_winner(reversed(keep), scores.__getitem__)
                self.assertEqual(rerank, exhaustive)
                got = guarded_rerank(3, intervals.__getitem__, scores.__getitem__)
                self.assertEqual(got[:2], exhaustive)
                self.assertEqual(got[2:], ("guarded", len(keep)))
                cases += 1
        print(f"{cases:,} exhaustive exact interval cases")

    def test_equality_and_fallback(self):
        # Equality is decisive when the original first index is at the
        # threshold exactly, while a later equal atom has a loose bound.
        intervals, exact = [(0, 1), (1, 2)], [1, 1]
        self.assertEqual(
            guarded_rerank(2, intervals.__getitem__, exact.__getitem__)[:2],
            (0, 1),
        )
        strict = retained_indices(intervals, strict=True)
        self.assertEqual(first_winner(strict, exact.__getitem__)[0], 1)
        for missing in (None, (2, 1), (0, float("inf")), (float("nan"), 1)):
            malformed = [missing, (1, 2)]
            got = guarded_rerank(2, malformed.__getitem__, exact.__getitem__)
            self.assertEqual(got, (0, 1, "uncertified", 2))
        got = guarded_rerank(2, intervals.__getitem__, exact.__getitem__, capacity=1)
        self.assertEqual(got, (0, 1, "capacity", 2))
        with self.assertRaises(ValueError):
            guarded_rerank(2, intervals.__getitem__, None)

    def test_strict_top_k_can_miss_for_any_fixed_k(self):
        # Both are exact unit real atoms; these fractions are a constructive
        # counterexample even to *strict* ordering, not merely quantized ties.
        decoy = tuple((v, Fraction(0)) for v in (Fraction(-3, 5), Fraction(-4, 5)))
        winner = tuple(
            (v, Fraction(0)) for v in (Fraction(207, 305), Fraction(224, 305))
        )
        signal = ((Fraction(1), Fraction(0)),) * 2
        step = Fraction(1, 2)
        self.assertEqual(sum(square(z) for z in decoy), 1)
        self.assertEqual(sum(square(z) for z in winner), 1)
        self.assertEqual(score(decoy, signal), Fraction(49, 25))
        self.assertEqual(score(winner, signal), Fraction(185761, 93025))
        low_decoy, _ = quantized_interval(decoy, signal, step, complex_atom=False)
        low_winner, _ = quantized_interval(winner, signal, step, complex_atom=False)
        self.assertEqual(low_decoy, Fraction(9, 4))
        self.assertEqual(low_winner, 1)
        for k in (1, 2, 4, 8, 16, 64):
            atoms = [decoy] * k + [winner]
            approx = [
                quantized_interval(a, signal, step, complex_atom=False)
                for a in atoms
            ]
            fixed = sorted(range(k + 1), key=lambda i: (-approx[i][0], i))[:k]
            exact = [score(a, signal) for a in atoms]
            self.assertNotEqual(first_winner(fixed, exact.__getitem__)[0], k)
            intervals = [item[1] for item in approx]
            found = guarded_rerank(k + 1, intervals.__getitem__, exact.__getitem__)
            self.assertEqual(found[:2], (k, exact[k]))
        print("strict low-precision top-k inversion for k=1,2,4,8,16,64")

    def test_exact_complex_quantization_bounds(self):
        rng = random.Random(254173)
        cases, scores_checked, ties, capacity_fallbacks = 0, 0, 0, 0
        for complex_atom, complex_signal in (
            (False, False),
            (False, True),
            (True, True),
        ):
            for _ in range(160):
                length = rng.randrange(1, 7)
                atoms = [
                    random_atom(rng, length, complex_atom)
                    for _ in range(rng.randrange(1, 17))
                ]
                if rng.randrange(4) == 0:
                    # Include exact duplicates with different original indices.
                    atoms.append(atoms[0])
                signal = tuple(
                    (
                        Fraction(rng.randrange(-8, 9), 4),
                        (
                            Fraction(rng.randrange(-8, 9), 4)
                            if complex_signal
                            else Fraction(0)
                        ),
                    )
                    for _ in range(length)
                )
                step = Fraction(1, rng.choice((2, 4, 8, 16, 32)))
                exact, intervals = [], []
                for atom in atoms:
                    self.assertTrue(
                        all(isinstance(part, Fraction) for z in atom for part in z)
                    )
                    self.assertEqual(sum(square(z) for z in atom), 1)
                    value = score(atom, signal)
                    _, interval = quantized_interval(
                        atom, signal, step, complex_atom=complex_atom
                    )
                    self.assertIsInstance(value, Fraction)
                    self.assertTrue(
                        all(isinstance(part, (int, Fraction)) for part in interval)
                    )
                    self.assertLessEqual(interval[0], value)
                    self.assertLessEqual(value, interval[1])
                    exact.append(value)
                    intervals.append(interval)
                    scores_checked += 1

                best, value = first_winner(range(len(exact)), exact.__getitem__)
                keep = retained_indices(intervals)
                winners = [i for i, v in enumerate(exact) if v == value]
                self.assertTrue(set(winners).issubset(keep))
                ties += len(winners) > 1

                got = guarded_rerank(
                    len(exact), intervals.__getitem__, exact.__getitem__
                )
                self.assertEqual(got[:2], (best, value))
                self.assertEqual(got[3], len(keep))

                cap_result = guarded_rerank(
                    len(exact),
                    intervals.__getitem__,
                    exact.__getitem__,
                    capacity=2,
                )
                self.assertEqual(cap_result[:2], (best, value))
                capacity_fallbacks += cap_result[2] == "capacity"

                # Output scale/projection uses the full reference atom,
                # never the quantized decoded atom. Exact oracle projection.
                reference = project(atoms[best], scale(atoms[best], signal))
                retained = project(atoms[got[0]], scale(atoms[got[0]], signal))
                self.assertEqual(reference, retained)
                self.assertEqual(
                    project(atoms[best], scale(atoms[best], reference)), reference
                )
                # Global phase rotation by i must preserve all correlations'
                # squared magnitudes (and therefore the first-index tie).
                if complex_signal:
                    rotated = tuple((-y, x) for x, y in signal)
                    self.assertEqual([score(a, rotated) for a in atoms], exact)
                cases += 1
        print(
            f"{cases} exact unit-atom fixtures, {scores_checked} scores bounded, "
            f"{ties} ties, {capacity_fallbacks} capacity fallbacks"
        )

    def test_zero_and_mutation_discriminators(self):
        # Unambiguous zero semantics: all original scores are zero.
        atoms = [((Fraction(1), Fraction(0)),), ((Fraction(-1), Fraction(0)),)]
        signal = ((Fraction(0), Fraction(0)),)
        intervals = [
            quantized_interval(a, signal, Fraction(1, 4), complex_atom=False)[1]
            for a in atoms
        ]
        self.assertEqual(intervals, [(0, 0)] * 2)
        exact = [score(a, signal) for a in atoms]
        result = guarded_rerank(2, intervals.__getitem__, exact.__getitem__)
        self.assertEqual(result, (0, 0, "guarded", 2))
        self.assertEqual(scale(atoms[result[0]], signal), (0, 0))
        self.assertEqual(retained_indices(intervals, strict=True), [])

        # Explicitly under-widened component envelope fails exact arithmetic
        # on a rational, non-grid atom. This demonstrates that the envelope
        # assumptions, not the ranking rule alone, carry the guarantee.
        a = ((Fraction(3, 5), 0), (Fraction(4, 5), 0))
        s = ((Fraction(1), 0), (Fraction(1), 0))
        approx, certified = quantized_interval(
            a, s, Fraction(1, 2), complex_atom=False
        )
        exact_value = score(a, s)
        self.assertLessEqual(certified[0], exact_value)
        self.assertLessEqual(exact_value, certified[1])
        self.assertFalse(approx <= exact_value <= approx)


if __name__ == "__main__":
    unittest.main()
