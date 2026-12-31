"""Call budgets, cyclic balance and offline trial archive validation."""

import unittest
from copy import deepcopy

from bench.schedule_trial_batches import (
    ARMS,
    check,
    design,
    load,
    schedule,
    study,
    trial,
)


class TrialBatches(unittest.TestCase):
    def test_orders_and_calls(self):
        names = ["p", "q", "r"]
        for seed in range(10):
            self.assertEqual(design(seed, 0), design(seed, 1)[::-1])
            for arm, (order, count, width) in ARMS.items():
                calls = []
                samples = trial(calls.append, names, seed, arm)
                rows = list(schedule(names, seed, arm))
                self.assertEqual(len(calls), 6 + 3 * count * width)
                self.assertEqual(
                    calls[6:], [n for group, w in rows for n in group for _ in range(w)]
                )
                self.assertEqual([len(s) for s in samples.values()], [count] * 3)
                if order == "cycle":
                    for start in range(0, count, 3):
                        for pos in range(3):
                            self.assertCountEqual(
                                [group[pos] for group, w in rows[start : start + 3]],
                                names,
                            )

    def test_archives(self):
        for n, count in ((1, 67), (4, 62)):
            self.assertEqual(len(load(n, 0)[0]), count)
            result = study(n)
            self.assertEqual(set(result), set(ARMS))
            for arm in result.values():
                self.assertLessEqual(arm["changed"], count)
                for run in arm["runs"]:
                    self.assertLessEqual(run["within"], count)
                    self.assertGreater(run["milliseconds"], 0)

    def test_unmatched_and_partial(self):
        data, ref = load(1, 0)
        seed = next(iter(data))
        row = data[seed]
        with self.assertRaises(ValueError):
            check(row, next(v for k, v in ref.items() if k != seed))
        bad = deepcopy(row)
        bad["trials"]["cycle_long"][row["shortlist"][0]].pop()
        with self.assertRaises(ValueError):
            check(bad, ref[seed])
