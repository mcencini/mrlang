"""Synthetic plan projections. No captured GPU or native planner observations."""

import unittest
from itertools import product

from bench.schedule_oracle import Group, Reduction, coverage, partitions


class ReductionOracle(unittest.TestCase):
    def test_longest_prefix_cannot_enumerate_every_legal_cut(self):
        # Model only the while loop in compose::beside. With three uniform
        # pairs and room for two, it always joins the first two. Sweeping
        # the capacity cannot produce the mirror cut at the same launch count.
        rows = [Reduction(i, (2 * i, 2 * i + 1)) for i in range(3)]
        greedy = ((0, 2, 2), (4, 2, 1))
        mirror = ((0, 2, 1), (2, 2, 2))
        serial = ((0, 2, 1), (2, 2, 1), (4, 2, 1))
        report = coverage(rows, 4, [greedy, serial])
        self.assertEqual(report["missing"], [mirror])
        self.assertFalse(report["unexpected"])

    def test_all_cuts_and_exact_capacity(self):
        rows = [Reduction(3 + 2 * i, (6 * i, 6 * i + 2)) for i in range(4)]
        for cap, count in [(2, 1), (3, 1), (4, 5), (6, 7), (8, 8)]:
            with self.subTest(cap=cap):
                plans = set(partitions(rows, cap))
                self.assertEqual(len(plans), count)
                self.assertIn(tuple(Group(i, 2) for i in range(0, 8, 2)), plans)
                self.assertEqual((Group(0, 2, 4),) in plans, cap >= 8)

    def test_broadcast_inputs_and_descending_outputs(self):
        rows = [Reduction(i, (4, 4, 4), True) for i in (4, 2, 0)]
        self.assertIn((Group(0, 3, 3),), set(partitions(rows, 9)))

    def test_independent_guards(self):
        a = Reduction(0, (0, 1))
        for b in (
            Reduction(0, (2, 3)),
            Reduction(1, (2, 3), True),
            Reduction(1, (2, 3, 4)),
        ):
            with self.subTest(second=b):
                self.assertEqual(
                    list(partitions([a, b], 6)),
                    [(Group(0, 2), Group(2, len(b.inputs)))],
                )

    def test_later_group_changes_stride(self):
        for c in (Reduction(2, (5, 6)), Reduction(3, (4, 5)), Reduction(2, (4, 7))):
            rows = [Reduction(0, (0, 1)), Reduction(1, (2, 3)), c]
            plans = set(partitions(rows, 6))
            self.assertNotIn((Group(0, 2, 3),), plans)
            self.assertIn((Group(0, 2, 2), Group(4, 2)), plans)

    def test_distinct_outputs_are_not_enough(self):
        # Native comparison fixture: four one-pass LINE parts, axis 1, equal
        # lengths, load.image 0,1,2,4, store.image 0,0,1,1, store.adds F,T,F,T.
        # Pass groups {(0,2,1),(2,2,1)} and most=4 to compose::beside.
        # A fused Group(0,2,2) would read image 3 instead of image 4.
        rows = [Reduction(0, (0, 1)), Reduction(1, (2, 4))]
        single = ((0, 2, 2),)
        serial = ((0, 2, 1), (2, 2, 1))
        report = coverage(rows, 4, [single])
        self.assertEqual(
            report, {"covered": [], "missing": [serial], "unexpected": [single]}
        )
        rows[1] = Reduction(1, (2, 3))
        self.assertEqual(coverage(rows, 4, [serial])["missing"], [single])

    def test_all_two_by_two_addresses(self):
        # In a 2x2 rectangle a+b' = b+a' iff the mixed difference vanishes.
        for a, b, c, d in product(range(4), repeat=4):
            rows = [Reduction(0, (a, b)), Reduction(1, (c, d))]
            joined = (Group(0, 2, 2),) in partitions(rows, 4)
            self.assertEqual(joined, a + d == b + c)

    def test_bad_projection_or_incomplete_native_result(self):
        a = Reduction(0, (0, 1))
        for rows, cap in [
            ([], 4),
            ([a] * 13, 30),
            ([a], True),
            ([Reduction(0, (0, 1, 3))], 4),
            ([Reduction(-1, (0, 1))], 2),
            ([Reduction(0, (0, 1, 2))], 2),
        ]:
            with self.assertRaises(ValueError):
                list(partitions(rows, cap))
        self.assertEqual(coverage([a], 2, [()])["unexpected"], [()])
        with self.assertRaises(ValueError):
            coverage([a], 2, [[(False, 2, 1)]])
