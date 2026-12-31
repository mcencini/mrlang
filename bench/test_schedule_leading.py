"""Small synthetic controls for equal-width native-order policy comparisons."""

import unittest

from bench.schedule_leading import pools, replay, study


def record(scores):
    names = [
        "given / p / " + suffix
        for suffix in ("launches 1", "launches 2", "launches 4", "launches 8", "images")
    ]
    candidates = [
        dict(name=n, state="eligible", predicted_s=s, peak_bytes=10)
        for n, s in zip(names, scores, strict=True)
    ]
    return dict(
        candidates=candidates,
        selected=names[0],
        evaluation_ms={n: [2] * 9 for n in names},
    )


class Leading(unittest.TestCase):
    def test_equal_width_and_native_order(self):
        row = record([9, 3, 2, 1, 7])
        names, kept = pools(row, 10)
        self.assertEqual(kept["leading"], names[:4])
        self.assertEqual(kept["spill"], [names[i] for i in [0, 2, 3, 4]])
        # Rules in the top three cost no extra slot. Tied scores
        # and tied trial times both follow native order.
        row = record([1, 1, 1, 1, 1])
        _, kept = pools(row, 10)
        self.assertEqual(kept["leading"], names[:3])
        self.assertEqual(kept["spill"], [names[i] for i in [0, 1, 4]])
        self.assertEqual(replay(row, 10)["leading"]["minimum"]["name"], names[0])

    def test_filter_before_score_and_preserve_rules(self):
        row = record([1, None, 3, 4, 5])
        with self.assertRaises(ValueError):
            pools(row, 10)
        row["candidates"][1]["peak_bytes"] = 11
        row["candidates"][2]["state"] = "not_compiled"
        feasible, kept = pools(row, 10)
        self.assertEqual(len(feasible), 3)
        self.assertEqual(kept["leading"], feasible)
        with self.assertRaises(ValueError):
            pools(row, 9)

    def test_disjoint_rounds_and_pruned_winner(self):
        row = record([9, 3, 2, 1, 7])
        names = list(row["evaluation_ms"])
        row["evaluation_ms"][names[4]] = [0.2] * 3 + [1] * 6
        row["evaluation_ms"][names[2]] = [0.1, 3, 3] + [4] * 6
        result = replay(row, 10)
        self.assertEqual(result["leading"]["oracle_loss"], 1)
        self.assertEqual(result["spill"]["oracle_loss"], 0)
        self.assertEqual(result["spill"]["minimum"]["loss"], 3)
        self.assertEqual(result["spill"]["median"]["loss"], 0)
        self.assertEqual(result["leading"]["minimum"]["selection_loss"], 1)
        self.assertEqual(result["leading"]["minimum"]["loss"], 3)

    def test_reject_unknown_export(self):
        with self.assertRaises(ValueError):
            study(b"{}")
