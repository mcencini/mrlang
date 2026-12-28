"""Independent finite oracle and mutation checks for proposed #173 statements.

This tests the abstract statements with explicit events and integers. It does
not execute Lean, the planner, actual generated memory accesses, or the allocator.
"""

import itertools
import unittest


def scan(events, array, *, first_only=False, initial=0, step_start=1):
    """Match the native loop after shifting zero-based indices by one."""
    last = initial
    for step, touched in enumerate(events, step_start):
        if array in touched and (not first_only or last == 0):
            last = step
    return last


def retire(last, end, keep, *, ignore_retention=False):
    return end if keep and not ignore_retention else last


def ordinary_fits(old_from, old_to, new_from, new_to, inside, mutant=None):
    exception = inside and old_from < old_to and old_to == new_from
    if mutant == "always_inplace":
        exception = old_from < old_to and old_to == new_from
    elif mutant == "non_strict_span":
        exception = inside and old_from <= old_to and old_to == new_from
    elif mutant == "early_handoff":
        exception = inside and old_from < old_to and old_to >= new_from
    return old_to < new_from or new_to < old_from or exception


def spent_fits(old_to, new_from, is_sum, mutant=False):
    return old_to < new_from or (old_to == new_from and (is_sum or mutant))


def check_spans(mutant=None):
    """Enumerate inclusive integer intervals, including empty-duration spans."""
    spans = [(a, b) for a in range(-1, 5) for b in range(a, 5)]
    count = 0
    for (a, b), (c, d), inside in itertools.product(spans, spans, (False, True)):
        accept = ordinary_fits(a, b, c, d, inside, mutant)
        if accept:
            # Enumerate actual shared locations instead of recoding the rule.
            shared = set(range(a, b + 1)) & set(range(c, d + 1))
            if shared:
                assert inside and a < b and shared == {b} == {c}, (
                    (a, b), (c, d), inside, shared
                )
        count += 1
    return count


def check_spent(mutant=False):
    count = 0
    for old_to, new_from, is_sum in itertools.product(
        range(-1, 5), range(-1, 5), (False, True)
    ):
        for new_to in range(new_from, 5):
            if spent_fits(old_to, new_from, is_sum, mutant):
                shared = set(range(-1, old_to + 1)) & set(
                    range(new_from, new_to + 1)
                )
                if shared:
                    assert is_sum and shared == {old_to} == {new_from}
            count += 1
    return count


def check_scratch(mutant=None):
    count = 0
    for limit in (0, 1, 7, 63, 64, 65, 127, 255, 511):
        for header in range(min(limit, 64) + 1):
            for payload in range(limit + 2):
                allowed = payload <= limit - header
                if mutant == "omit_header":
                    allowed = payload <= limit
                elif mutant == "strict_bound":
                    allowed = payload < limit - header
                assert allowed == (payload + header <= limit)
                if allowed and payload:
                    for byte in (0, payload // 2, payload - 1):
                        assert header + byte < payload + header <= limit
                count += 1
    return count


def check_alignment(mutant=False):
    count = 0
    for alignment in (1, 2, 4, 8, 16, 32, 63, 64, 65, 128, 4096):
        for base_multiple in (0, 1, 3, 99):
            for header_multiple in (0, 1, 3, 12):
                base = base_multiple * alignment
                header = header_multiple * alignment
                actual_header = header + (1 if mutant else 0)
                assert (base + actual_header) % alignment == 0
                count += 1
    return count


class TestFormalContracts(unittest.TestCase):
    def test_scan_exact_and_end(self):
        subsets = [
            tuple(i for i in range(3) if mask & (1 << i)) for mask in range(8)
        ]
        # Duplicate mentions are semantically irrelevant.
        alphabet = subsets + [(0, 0), (1, 1, 2)]
        count = 0
        for n in range(5):
            for events in itertools.product(alphabet, repeat=n):
                for array, kept in itertools.product(range(3), (False, True)):
                    offset = 1
                    end = offset + len(events)
                    actual = scan(events, array, step_start=offset)
                    # Independent exact enumeration of access timestamps.
                    expected = max(
                        [
                            offset + k
                            for k, event in enumerate(events)
                            if array in event
                        ],
                        default=0,
                    )
                    self.assertEqual(actual, expected)
                    self.assertLess(actual, end)
                    final = retire(actual, end, kept)
                    self.assertEqual(final == end, kept)
                    self.assertTrue(
                        all(
                            offset + k <= final
                            for k, event in enumerate(events)
                            if array in event
                        )
                    )
                    count += 1
        print(f"{count:,} abstract scan/retention cases")

    def test_incoming_prefix_bound(self):
        # The scan proof permits an earlier nonzero last timestamp as well.
        count = 0
        events = [(0,), (), (0, 1), (1,), (1, 1)]
        for start, n, array in itertools.product(range(1, 10), range(6), range(3)):
            for initial in range(start):
                suffix = events[:n]
                result = scan(suffix, array, initial=initial, step_start=start)
                expected = max(
                    [initial]
                    + [
                        start + k
                        for k, event in enumerate(suffix)
                        if array in event
                    ]
                )
                self.assertEqual(result, expected)
                self.assertLess(result, start + n)
                count += 1
        print(f"{count:,} scan prefix cases")

    def test_endpoint_rules(self):
        print(f"{check_spans():,} interval fits cases")
        print(f"{check_spent():,} spent-input fits cases")

    def test_scratch_bounds(self):
        print(f"{check_scratch():,} integer scratch bounds cases")
        print(f"{check_alignment():,} alignment cases")

    def test_mutation_discriminators(self):
        # Explicit minimal witnesses for two incorrect scan semantics.
        self.assertNotEqual(scan([(0,), (0,)], 0, first_only=True), 2)
        self.assertNotEqual(retire(1, 2, True, ignore_retention=True), 2)
        # Each of these modified predicates changes an exact contract and must
        # be rejected by the same oracle, not simply return a plausible result.
        for mutant in ("always_inplace", "non_strict_span", "early_handoff"):
            with self.assertRaises(AssertionError):
                check_spans(mutant)
        with self.assertRaises(AssertionError):
            check_spent(mutant=True)
        for mutant in ("omit_header", "strict_bound"):
            with self.assertRaises(AssertionError):
                check_scratch(mutant)
        with self.assertRaises(AssertionError):
            check_alignment(mutant=True)
        print("9 deliberately incorrect variants detected")


if __name__ == "__main__":
    unittest.main()
