"""Envelope checks independent of archived schedules."""

import unittest
from itertools import product
from statistics import median

from bench.schedule_touch_bounds import bounds, combine, overlap


class Bounds(unittest.TestCase):
    def test_extremes(self):
        for n in (3, 9):
            values = list(range(1, n + 1))[::-1]
            for flags in product((False, True), repeat=n):

                def changed(replacement, flags=flags, values=values):
                    return median(
                        replacement if f else v
                        for f, v in zip(flags, values, strict=True)
                    )

                low, high = bounds(values, flags)
                self.assertEqual(low, changed(0))
                self.assertEqual(high if high is not None else 100, changed(100))

    def test_unknown_starts(self):
        self.assertEqual(combine([(0, None), (12, 12), (12, 14)]), (12, 14))
        self.assertEqual(combine([(0, None), (0, None), (4, 5)]), (0, None))
        with self.assertRaises(ValueError):
            combine([(0, None)])

    def test_open_end(self):
        spans = [dict(since=10, until=None)]
        self.assertFalse(overlap(9, 9, spans))
        self.assertTrue(overlap(9, 10, spans))
        with self.assertRaises(ValueError):
            overlap(11, 10, spans)
