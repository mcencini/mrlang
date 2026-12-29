"""Run python -m unittest bench.test_schedule_portfolio."""

import itertools
import math
import random
import unittest

from bench.schedule_portfolio import select, stress


class Portfolio(unittest.TestCase):
    def setUp(self):
        self.costs = {
            "small": {"f": 10, "a": 5, "b": 10, "c": 7},
            "large": {"f": 10, "a": 10, "b": 5, "c": 7},
        }

    def test_complementary_variants(self):
        greedy = select(self.costs, fallback="f", max_variants=3)
        exact = select(self.costs, fallback="f", max_variants=3, exhaustive=True)
        self.assertEqual(exact["portfolio"], ["f", "a", "b"])
        self.assertEqual(exact["objective"], 0)
        self.assertGreater(greedy["objective"], exact["objective"])
        self.assertIsNone(greedy["bytes"])
        baseline = stress(self.costs, greedy["portfolio"], relative=0)
        self.assertEqual(baseline, greedy["losses"])

    def test_budgets_include_fallback(self):
        args = {
            "fallback": "f",
            "max_variants": 4,
            "sizes": {"f": 4, "a": 2, "b": 1, "c": 3},
            "builds": {"f": 1, "a": 1, "b": 2, "c": 1},
        }
        for exhaustive in (False, True):
            selection = select(
                self.costs,
                **args,
                max_bytes=6,
                max_build_ms=2,
                exhaustive=exhaustive,
            )
            self.assertEqual(selection["portfolio"], ["f", "a"])
            self.assertEqual(selection["bytes"], 6)
            self.assertEqual(selection["build_ms"], 2)
        with self.assertRaises(ValueError):
            select(self.costs, **args, max_bytes=3)

    def test_tail_and_missingness(self):
        costs = {
            "x": {"f": 10, "a": 5, "b": 8, "z": None},
            "w": {"f": 10, "a": 5, "b": 8},
            "y": {"f": 16, "a": math.inf, "b": 8},
        }
        mean = select(costs, fallback="f", max_variants=2, tail=0)
        robust = select(costs, fallback="f", max_variants=2, tail=2)
        self.assertEqual(mean["portfolio"], ["f", "a"])
        self.assertEqual(robust["unknown"], {"x": ["z"], "y": ["z"], "w": ["z"]})
        self.assertEqual(robust["portfolio"], ["f", "b"])
        self.assertLess(robust["worst_loss"], mean["worst_loss"])
        with self.assertRaises(ValueError):
            select(costs, fallback="a", max_variants=1)

    def test_stress_matches_all_corners(self):
        chosen = ["f", "a"]
        row = self.costs["large"]
        losses = []
        for factors in itertools.product((0.9, 1.1), repeat=len(row)):
            changed = {k: row[k] * f for k, f in zip(row, factors, strict=True)}
            losses.append(min(changed[k] for k in chosen) / min(changed.values()) - 1)
        self.assertAlmostEqual(stress(self.costs, chosen)["large"], max(losses))
        self.assertEqual(stress(self.costs, list(row)), {"large": 0, "small": 0})

    def test_exhaustive_matches_independent_reference(self):
        rng = random.Random(412)
        keys = "abcdef"
        for _ in range(50):
            rows = {p: {k: rng.randint(1, 15) for k in keys} for p in range(4)}
            sizes = {k: rng.randint(1, 5) for k in keys}
            builds = {k: rng.randint(1, 5) for k in keys}
            scores = []
            for mask in range(1, 64, 2):
                group = [k for i, k in enumerate(keys) if mask & (1 << i)]
                if len(group) > 4 or any(
                    sum(t[k] for k in group) > 10 for t in (sizes, builds)
                ):
                    continue
                losses = [
                    min(row[k] for k in group) / min(row.values()) - 1
                    for row in rows.values()
                ]
                scores.append(sum(losses) / len(losses) + 0.25 * max(losses))
            args = {
                "fallback": "a",
                "max_variants": 4,
                "sizes": sizes,
                "max_bytes": 10,
                "builds": builds,
                "max_build_ms": 10,
            }
            exact = select(rows, **args, exhaustive=True)
            self.assertAlmostEqual(exact["objective"], min(scores))
            self.assertLessEqual(exact["objective"], select(rows, **args)["objective"])

    def test_fail_closed(self):
        for invalid in (math.nan, -1, 0, False, "1"):
            with self.assertRaises(ValueError):
                select({"x": {"f": 1, "other": invalid}}, fallback="f", max_variants=1)
        for args in (dict(max_bytes=8), dict(sizes={"f": 1}), dict(tail=-1)):
            with self.assertRaises(ValueError):
                select(self.costs, fallback="f", max_variants=1, **args)
        with self.assertRaises(ValueError):
            select(
                {"x": {str(i): 1 for i in range(20)}},
                fallback="0",
                max_variants=20,
                exhaustive=True,
            )
