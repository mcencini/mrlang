"""Offline checks for trial order, paired outcomes and fresh evaluation."""

import unittest
from copy import deepcopy

from bench.schedule_trial_order import block, compare, orders, read, validate


class TrialOrder(unittest.TestCase):
    def test_projected_order(self):
        rounds = list(orders("abcd", 412, 5))
        seen = []
        samples = block(seen.append, rounds, "acd")
        self.assertEqual(seen, [k for order in rounds for k in order if k != "b"])
        self.assertEqual(list(samples), list("acd"))
        self.assertTrue(all(len(v) == 3 for v in samples.values()))

    def test_archives(self):
        for n, count in ((1, 67), (4, 62)):
            one, two = read(n, 0), read(n, 1)
            for a, b in ((one, two), (two, one)):
                result = compare(a, b)
                self.assertEqual(result["products"], count)
                for rule in ("default", "oracle"):
                    self.assertEqual(result["rules"][rule]["changed"], 0)
            for seed, row in one.items():
                self.assertNotEqual(
                    next(iter(row["trials"])), next(iter(two[seed]["trials"]))
                )

    def test_trials_cannot_use_evaluation_or_extra_names(self):
        source = read(1, 0)
        seed = next(iter(source))
        a = {seed: source[seed]}
        b = {seed: read(1, 1)[seed]}
        expected = compare(a, b)
        for v in source[seed]["evaluation_ms"].values():
            v[:] = [999] * 11
        for arm in b[seed]["trials"].values():
            for v in arm.values():
                v[:] = [999] * 3
        self.assertEqual(compare(a, b), expected)
        with self.assertRaises(ValueError):
            compare(a, a)
        bad = deepcopy(a[seed])
        bad["trials"]["isolated"] = bad["trials"]["all"]
        with self.assertRaises(ValueError):
            validate(bad)
        bad = deepcopy(a[seed])
        bad["evaluation_ms"][bad["shortlist"][0]].pop()
        with self.assertRaises(ValueError):
            validate(bad)
