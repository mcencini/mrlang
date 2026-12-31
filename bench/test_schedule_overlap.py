"""Small discriminators for the three reasons an available slot is dropped."""

import unittest

from bench.schedule_overlap import isolated, lists, replay, study
from bench.test_schedule_leading import record


class Overlap(unittest.TestCase):
    def test_rules_already_represent_the_alternate(self):
        names = ["given / launches 1", "given / planes 16", "given / planes 8"]
        costs = dict(zip(names, [3, 1, 2], strict=True))
        result, reason = lists(costs)
        self.assertEqual(reason, "rules_alternate")
        self.assertEqual(result["leading"], names[:2])
        self.assertEqual(result["fill"], names)
        self.assertEqual(result["spill"], names)
        with self.assertRaises(ValueError):
            lists(costs, lambda _: names)

    def test_rules_first_or_one_traversal(self):
        names = ["given / launches 1", "given / launches 2", "given / images"]
        result, reason = lists(dict.fromkeys(names, 1))
        self.assertEqual(reason, "rules_first")
        self.assertEqual(result["leading"], [names[0], names[2]])
        self.assertEqual(result["fill"], names)
        row = record([2, 1, 3, 4, 5])
        row.update(name="matrix", case={"way": "N"})
        row["candidates"][-1]["peak_bytes"] = 11
        best = row["candidates"][2]["name"]
        row["evaluation_ms"][best] = [1] * 9
        out = replay(row, 10)
        self.assertEqual(out["reason"], "one_traversal")
        self.assertEqual(out["leading"]["oracle_loss"], 1)
        self.assertEqual(out["spill"]["minimum"]["loss"], 0)

    def test_fill_is_not_spill(self):
        names = ["a / launches 3", "a / launches 4", "a / images", "b / images"]
        result, reason = lists(dict(zip(names, [4, 3, 1, 2], strict=True)))
        self.assertEqual(reason, "full")
        self.assertEqual(result["leading"], result["fill"])
        self.assertEqual(result["fill"], names[:3])
        self.assertEqual(result["spill"], [names[0], *names[2:]])

    def test_pins(self):
        with self.assertRaises(ValueError):
            isolated(b"def leading(costs): return []")
        with self.assertRaises(ValueError):
            study(b"{}")
