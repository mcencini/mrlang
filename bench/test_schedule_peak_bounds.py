import unittest

from bench.schedule_group_trials import portfolios
from bench.schedule_peak_bounds import MIB, audit, feasible, interval, summarize
from bench.test_schedule_compact import fixture


class PeakBounds(unittest.TestCase):
    def test_equal_rounded_peaks_are_optional_except_rules(self):
        row = fixture()
        row["ways"][2]["peak_mib"] = 10
        pools = list(feasible(row, 0))
        self.assertEqual([len(p) for p in pools], [1, 2])
        self.assertTrue(all(row["ways"][0] in p for p in pools))
        row["left_out_over_3x"] = 0
        result = audit(row, 0)
        self.assertEqual(result["best_ms"], [2, 4])
        self.assertEqual(summarize([result])["rules_loss"], [0, 1])

    def test_percent_uses_one_common_reference(self):
        self.assertEqual(interval(0), (0, MIB // 2))
        self.assertEqual(interval(1), (MIB // 2 + 1, 3 * MIB // 2 - 1))
        row = fixture()
        for way, peak in zip(row["ways"], [100, 100, 102], strict=True):
            way["peak_mib"] = peak
        pools = list(feasible(row, "one_percent"))
        self.assertEqual([[w["n"] for w in p] for p in pools], [[1], [1, 2], [1, 2, 3]])

    def test_allowance_moves_boundary(self):
        row = fixture()
        self.assertEqual([len(p) for p in feasible(row, 0)], [2])
        self.assertEqual([len(p) for p in feasible(row, 2)], [2, 3])
        row["ways"][1]["peak_mib"] = 10.25
        with self.assertRaises(ValueError):
            list(feasible(row, 0))

    def test_censoring_in_one_possible_pool(self):
        row = fixture()
        row["ways"][2]["peak_mib"] = 10
        with self.assertRaises(ValueError):
            audit(row, 0)

    def test_reserve_keeps_ranked_challenger(self):
        names = [f"given / p / launches {i}" for i in [1, 2, 4]]
        other = "given / q / launches 1"
        result = portfolios(names[0], names + [other])
        self.assertEqual(result["reserve"], names[:2] + [other])
        for order in (names, names[:2], names[:1] + [other] + names[1:]):
            result = portfolios(names[0], order)
            self.assertEqual(result["ranked"], result["reserve"])
