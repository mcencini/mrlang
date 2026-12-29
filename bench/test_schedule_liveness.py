"""Synthetic allocation timelines. No device or operator required."""

import itertools
import unittest

from bench.schedule_liveness import Allocation, chain, peak


class LifetimeTests(unittest.TestCase):
    def test_consumption_overlaps_next_write_and_counts_the_output(self):
        parts = [
            Allocation("source copy", 0, 1, 24),
            Allocation("workspace", 1, 2, 40),
            Allocation("output", 2, 3, 32),
        ]
        self.assertEqual(peak(parts)["peak_bytes"], 72)
        self.assertEqual(peak(parts)["first_peak_of_known"], 2)
        self.assertTrue(peak(parts, budget=72)["fits"])
        self.assertFalse(peak(parts, budget=71)["fits"])

    def test_do_not_charge_reuse_twice_or_ignore_unknown_scratch(self):
        blocks = [Allocation("first", 0, 1, 8), Allocation("next", 2, 4, 8)]
        self.assertEqual(peak(blocks)["peak_bytes"], 8)
        blocks.append(Allocation("FFT", 0, 3, None))
        result = peak(blocks, budget=8)
        self.assertIsNone(result["fits"])
        self.assertIsNone(result["peak_bytes"])
        self.assertEqual(result["unknown"], ["FFT"])
        self.assertFalse(peak(blocks, budget=7)["fits"])
        with self.assertRaises(ValueError):
            peak(blocks + [blocks[0]])

    def test_bad_units_and_steps(self):
        for args in [(0, 1, -1), (2, 1, 8), (0, 0, True), (0.5, 1, 0)]:
            with self.assertRaises(ValueError):
                Allocation("bad", *args)
        for sizes in [[-8], [0], [1.0], [True]]:
            with self.assertRaises(ValueError):
                chain(sizes)
        self.assertEqual(chain([])["optimal_bytes"], 0)

    def test_hole_smaller_than_next_array(self):
        result = chain([8, 8, 16], offsets=[0, 8, 16])
        self.assertEqual(result["first_fit_bytes"], 32)
        self.assertEqual(result["observed_bytes"], 32)
        self.assertEqual(result["optimal_offsets"], [0, 16, 0])
        self.assertEqual(result["optimal_bytes"], 24)

    def test_alignment_and_overlap(self):
        self.assertEqual(chain([3, 3, 9], alignment=8)["optimal_bytes"], 24)
        for offsets in ([0, 0], [0, 9], [0], [-8, 0]):
            with self.assertRaises(ValueError):
                chain([3, 4], alignment=8, offsets=offsets)

    def test_against_all_small_placements(self):
        for sizes in itertools.product(range(1, 4), repeat=3):
            # Independent per-byte check over every placement up to a
            # disjoint allocation. Non-neighbouring arrays may overlap.
            def fits(n):
                choices = [range(n - size + 1) for size in sizes]
                for a, b, c in itertools.product(*choices):
                    middle = set(range(b, b + sizes[1]))
                    if middle.isdisjoint(range(a, a + sizes[0])) and (
                        middle.isdisjoint(range(c, c + sizes[2]))
                    ):
                        return True
                return False

            least = next(n for n in range(sum(sizes) + 1) if fits(n))
            self.assertEqual(chain(sizes)["optimal_bytes"], least)
