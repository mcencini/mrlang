"""Synthetic trials and independent repeat controls."""

import unittest

from bench.schedule_reliable import choose, compare, picks
from bench.schedule_way_score import prepare
from bench.test_schedule_way_score import trace


def recording(order):
    row = trace(1)
    row["case"]["order_seed"] = order
    return row


class Reliable(unittest.TestCase):
    def test_tied_default_and_stable_gain(self):
        same = [1, 10, 5]
        self.assertEqual(set(choose({"a": same, "b": same}).values()), {"a"})
        result = choose({"a": same, "b": [0.8, 8, 4]})
        self.assertEqual(result["agreement"], "b")

    def test_scatter_and_disagreement(self):
        result = choose({"a": [10] * 3, "b": [2, 9, 13]})
        self.assertEqual(result["paired"], "b")
        self.assertEqual(result["guarded"], "a")
        # Paired ratios favor b yet raw median favors a.
        result = choose({"a": [1, 2, 100], "b": [0.5, 4, 50]})
        self.assertEqual(result["guarded"], "b")
        self.assertEqual(result["agreement"], "a")

    def test_budget_and_bad_samples(self):
        for trials in (
            {},
            {"a": [1] * 2},
            {"a": [1] * 4},
            {"a": [0] * 3},
            {n: [1] * 3 for n in range(4)},
        ):
            with self.assertRaises(ValueError):
                choose(trials)

    def test_independent_repeat_and_full_denominator(self):
        source = prepare([recording(1)])
        target = recording(2)
        names = list(target["evaluation_ms"])
        # The source chooses the third. The fourth was pruned.
        self.assertEqual(picks(source[1])[0]["agreement"], names[2])
        target["evaluation_ms"][names[2]] = [8] * 3
        result = compare(source, prepare([target]))["results"]
        self.assertEqual(result["agreement"]["max_loss"], 7)
        self.assertEqual(result["agreement"]["harms"], 1)
        self.assertEqual(result["oracle"]["max_loss"], 2)

    def test_only_first_three_rounds_used(self):
        first = recording(1)
        base = picks(prepare([first])[1])
        for times in first["evaluation_ms"].values():
            times.extend([1] * 5)
        first["automatic"]["ms"].extend([1] * 5)
        self.assertEqual(picks(prepare([first])[1]), base)

    def test_disjoint_windows_and_matching_cost(self):
        first = recording(1)
        names = list(first["evaluation_ms"])
        for i, v in enumerate(first["evaluation_ms"].values()):
            v.extend([i + 1] * 3 + [1 if i == 1 else 5] * 3)
        first["automatic"]["ms"].extend([1] * 6)
        source, target = prepare([first]), prepare([recording(2)])
        for start, winner, cost in ((0, 2, 27), (3, 0, 18), (6, 1, 33)):
            self.assertEqual(picks(source[1], start)[0]["agreement"], names[winner])
            run = compare(source, target, start)
            self.assertEqual(run["median_trial_ms"], cost)
            self.assertEqual(run["results"]["agreement"]["max_loss"], 3 - winner)
        with self.assertRaises(ValueError):
            picks(source[1], 1)
        with self.assertRaises(ValueError):
            picks(target[1], 3)

    def test_same_run_or_changed_context(self):
        source = prepare([recording(1)])
        with self.assertRaises(ValueError):
            compare(source, source)
        second = recording(2)
        second["case"]["threads"] = 4
        with self.assertRaises(ValueError):
            compare(source, prepare([second]))
