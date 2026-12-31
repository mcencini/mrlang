import json
import unittest

from bench.schedule_trial_transfer import DATA, prepare, read, selector, study


class Transfer(unittest.TestCase):
    def test_isolated_and_all(self):
        for n, count in ((1, 67), (4, 62)):
            runs = study(n)
            self.assertEqual(len(runs), 2)
            for run in runs:
                self.assertEqual(run["products"], count)
                for key in ("isolated", "all"):
                    for model in ("fit1", "fit2"):
                        self.assertLessEqual(
                            run["rules"][model][key]["within"],
                            run["rules"]["oracle"][key]["within"],
                        )

    def test_no_training_on_same_grid(self):
        with (DATA / "cpu-named-1.jsonl").open() as file:
            data = prepare(map(json.loads, file))
        rows = read(1, 0)
        seed = next(iter(rows))
        case = rows[seed]["case"]
        trials = rows[seed]["trials"]["isolated"]
        pick = selector(data, {seed: case})
        for p in data.values():
            if p.group == data[seed].group:
                for samples in p.row["evaluation_ms"].values():
                    samples[3:] = [1000.0] * 8
        self.assertEqual(pick(seed, trials), selector(data, {seed: case})(seed, trials))
        with self.assertRaises(ValueError):
            selector(data, {seed: dict(case, threads=4)})
