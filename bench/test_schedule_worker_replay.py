"""Fixed-choice replay, normalized reference and attainable loss checks."""

import unittest

from bench.schedule_worker_replay import joint, references, select, study, summarize


class WorkerReplay(unittest.TestCase):
    def test_select_uses_trial_timers_only(self):
        row = dict(
            shortlist=["z", "y", "x"],
            trials={"test": {"z": [2, 2, 2], "y": [0.2, 5, 5], "x": [1, 2.5, 4]}},
        )
        self.assertEqual(
            select(row, "test"), dict(median="z", minimum="y", quartile="x")
        )
        row["trials"]["test"] = {n: [2] * 3 for n in row["shortlist"]}
        self.assertEqual(set(select(row, "test").values()), {"z"})

    def test_round_normalization(self):
        a = dict(a=[1, 1, 1], b=[2, 2, 2])
        b = dict(b=[20, 2, 4], a=[10, 1, 2])
        ref = references(a, b)
        self.assertEqual(ref["pooled"]["a"], 2 / 3)
        self.assertEqual(ref["pooled"]["b"], 4 / 3)
        with self.assertRaises(ValueError):
            references(a, dict(a=[1]))
        with self.assertRaises(ValueError):
            references(a, dict(a=[1], b=[1, 2]))

    def test_adaptive_oracle_differs_from_joint(self):
        a = dict(a=[1] * 3, b=[3] * 3, c=[1.125] * 3)
        b = dict(a=[3] * 3, b=[1] * 3, c=[1.125] * 3)
        refs = {1: references(a, b)}
        kept = {1: ["a", "b"]}
        self.assertEqual(joint(refs)["worst"], 0.125)
        self.assertEqual(joint(refs, kept)["worst"], 2)
        oracle = summarize(refs, kept)
        for k in ("zero", "one"):
            self.assertEqual(oracle[k]["worst"], 0)
        fixed = summarize(refs, kept, {1: "b"})
        self.assertEqual(fixed["severe_once"], [1])
        self.assertEqual(fixed["zero"]["harms"], 1)
        self.assertEqual(fixed["one"]["harms"], 0)

    def test_recorded_budgets_and_recurrence(self):
        result = study()
        self.assertEqual(result["products"], 62)
        self.assertEqual(result["joint_all"]["within"], 51)
        self.assertEqual(result["contrasts"]["median"]["comparisons"], 24)
        block = result["blocks"]["cycle_short"]
        self.assertEqual(block["timed_calls"], 9)
        self.assertIn(43284, block["runs"][0]["rules"]["median"]["severe_once"])
