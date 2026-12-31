"""Small placement controls for the motion replay."""

import unittest
from itertools import combinations
from statistics import median

from bench.schedule_shot_margin import margins, summarize


class Margin(unittest.TestCase):
    def test_exhaustive(self):
        k = list(range(1, 11))
        alts = [list(range(2, 12)), [9] * 10]
        result = margins(dict(kernels=k, a=alts[0], b=alts[1]))
        best = min(median(v) for alt in alts for v in combinations(alt, 5))
        worst = max(median(v) for v in combinations(k, 5))
        self.assertEqual(result["five_min"], best - worst)
        self.assertEqual(result["paired_wins"], 8)
        self.assertEqual(result["crossed_min"], -8)
        with self.assertRaises(ValueError):
            margins(dict(kernels=k, a=k[:-1]))

    def test_probes(self):
        times = dict(kernels=[1] * 10, a=list(range(1, 11)))
        row = dict(
            id="example",
            selected="kernels",
            trial=dict(kernels=1, a=3),
            call=times,
            queued=times,
            out_at=dict(kernels=[1, 2] * 5, a=[1, 2] * 5),
        )
        self.assertEqual(summarize(row)["within_probe"]["a"], 8)
        row["out_at"]["a"][0] = 5
        with self.assertRaises(ValueError):
            summarize(row)
