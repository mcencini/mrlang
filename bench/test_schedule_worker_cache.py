"""Recompute the L1 footprint experiment from CPU development captures."""

import unittest

from bench.schedule_worker_cache import L1, cases, fits, read, study


class CacheTest(unittest.TestCase):
    def test_capacity(self):
        for shape in ((4, 12, 16, 32), (2, 2, 12, 16, 32)):
            self.assertTrue(fits(shape, L1))
            self.assertFalse(fits(shape, L1 - 1))
        self.assertEqual(sum(fits(shape, L1) for _, shape, _ in cases()), 12)

    def test_capture(self):
        result = study(read(0), read(1))
        self.assertEqual(result["repeated"]["guard"], dict(ratio=[], vs_automatic=[]))
        self.assertEqual(
            result["repeated"]["team"],
            dict(ratio=[80114, 80116, 80122, 80123], vs_automatic=[80116, 80121]),
        )
        for row, expected in zip(
            result["runs"], [(10, 12, 14), (9, 10, 10)], strict=True
        ):
            self.assertEqual(
                (row["before"], row["team"]["within"], row["guard"]["within"]), expected
            )
            self.assertEqual(row["guard"]["switches"], 12)
            self.assertTrue(row["guard"]["losses"]["ratio"])

    def test_reject_changed_shape_and_missing_times(self):
        first, second = read(0), read(1)
        first[0]["case"]["input"][-1] += 1
        with self.assertRaises(ValueError):
            study(first, second)
        second[0]["automatic"]["ms"].pop()
        with self.assertRaises(ValueError):
            study(read(0), second)
