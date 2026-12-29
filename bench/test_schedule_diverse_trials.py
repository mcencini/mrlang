"""Structural retention, independence and spatial exclusion checks."""

import json
import unittest

from bench.schedule_diverse_trials import compare, diverse, reserve, retain
from bench.schedule_score import DATA
from bench.schedule_trial_order import read
from bench.schedule_way_score import prepare


class Diverse(unittest.TestCase):
    def test_strategies(self):
        a, b = "3d [round0] / passes", "3d [round0] / strips"
        c, d = "3d [round1] / passes", "3d [line0] / strips"
        names = [a, b, c, d]
        self.assertEqual(diverse(a, names, "sequence"), [a, c, d])
        self.assertEqual(diverse(a, names, "traversal"), [a, b, c])
        self.assertEqual(diverse(a, names), [a, d, c])
        self.assertEqual(reserve(a, names, names), [a, b, d])
        self.assertEqual(diverse(c, [a, c]), [c, a])
        for bad in ([a, a], [b], [a, "unknown"]):
            with self.assertRaises(ValueError):
                diverse(a, bad)

    def test_baseline_and_width(self):
        for row in read(4, 0).values():
            lists = retain(row, {})
            self.assertEqual(lists["traffic"], row["shortlist"])
            for keep in lists.values():
                self.assertEqual(keep[0], row["shortlist"][0])
                self.assertEqual(len(set(keep)), 3)
                self.assertTrue(set(keep) <= row["candidates"].keys())

    def test_independent_selection_and_exclusion(self):
        first, second = read(1, 0), read(1, 1)
        seed = next(iter(first))
        a, b = {seed: first[seed]}, {seed: second[seed]}
        with (DATA / "cpu-named-1.jsonl").open(encoding="utf-8") as file:
            data = prepare(map(json.loads, file))
        result = compare(a, b, data)
        for p in data.values():
            if p.group == data[seed].group:
                p.row["evaluation_ms"][p.row["selected"]][:] = [100] * 11
        for times in a[seed]["evaluation_ms"].values():
            times[:] = [999] * 11
        for arm in b[seed]["trials"].values():
            for times in arm.values():
                times[:] = [999] * 3
        self.assertEqual(result, compare(a, b, data))
        with self.assertRaises(ValueError):
            compare(a, a, data)
        data[seed].group = (1, 1, 1)
        with self.assertRaises(ValueError):
            compare(a, b, data)
