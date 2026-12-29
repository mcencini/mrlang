"""Verify grouping, disjoint rounds, independent repeats and full-pool regret."""

import unittest
from unittest.mock import patch

from bench import schedule_calibrated_trials as experiment
from bench.schedule_rank import cross_fit
from bench.schedule_way_score import prepare
from bench.test_schedule_way_score import trace


def synthetic(offset=0):
    rows = [trace(i) for i in range(7)]
    rows[-1]["case"].update(input=[6, 8, 4], output=[6, 8, 4])
    for row in rows:
        row["case"]["order_seed"] = row["case"]["seed"] + offset
        for times in row["evaluation_ms"].values():
            times *= 3
        row["automatic"]["ms"] *= 3
    return prepare(rows)


class Calibrated(unittest.TestCase):
    def test_trial_vectors_use_first_name(self):
        trials = {"z": [2, 4, 8], "a": [1, 2, 4]}
        vectors = experiment.trial_vectors(trials)
        self.assertEqual(set(vectors["z"].values()), {0})
        self.assertEqual(vectors["a"]["scatter"], 0)
        for k in ("raw", "paired", "floor"):
            self.assertAlmostEqual(vectors["a"][k], -0.69314718056)
        with self.assertRaises(ValueError):
            experiment.trial_vectors({"x": [1, 0, 1]})
        with self.assertRaises(ValueError):
            experiment.trial_vectors({"x": [1, 2]})

    def test_features_use_only_selected_window(self):
        p = synthetic()[0]
        default = p.row["selected"]
        p.row["evaluation_ms"][default] = list(range(1, 10))
        before = experiment.example(p, 3)
        self.assertEqual(len(before.vectors), 3)
        self.assertEqual(before.row["evaluation_ms"][default], [1, 2, 3, 7, 8, 9])
        p.row["evaluation_ms"][default][:3] = [100] * 3
        self.assertEqual(experiment.example(p, 3).vectors, before.vectors)
        p.row["evaluation_ms"][default][3] = 0.1
        self.assertNotEqual(experiment.example(p, 3).vectors, before.vectors)

    def test_group_labels_do_not_train_own_prediction(self):
        data = synthetic()

        def weights():
            return cross_fit({s: experiment.example(p, 0) for s, p in data.items()})

        before = weights()
        self.assertEqual(data[0].group, data[6].group)
        for i in (0, 6):
            row = data[i].row
            row["evaluation_ms"][row["selected"]][3:] = [1000] * 6
        after = weights()
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[6], after[6])
        self.assertTrue(any(before[i] != after[i] for i in data))

    def test_target_only_enters_evaluation(self):
        source = synthetic()
        target = synthetic(100)
        with patch.object(experiment, "select", wraps=experiment.select) as select:
            result = experiment.compare(source, target)
            select.assert_called_once_with(source, 0)
        # Fourth, fastest option is deliberately outside the shortlist.
        for method in ("median", "trial_only", "calibrated"):
            self.assertGreaterEqual(result[method]["max_loss"], 1)

    def test_reject_same_recording_and_mismatches(self):
        source = synthetic()
        with self.assertRaises(ValueError):
            experiment.compare(source, source)
        target = synthetic(100)
        target[1].row["case"]["threads"] = 4
        with self.assertRaises(ValueError):
            experiment.compare(source, target)
        del target[1]
        with self.assertRaises(ValueError):
            experiment.compare(source, target)
