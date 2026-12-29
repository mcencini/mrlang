"""Small synthetic fixtures for the development-only CPU score."""

import unittest

from bench.schedule_score import counts, fit, observations, report


def trace(seed=1):
    return dict(
        level="plan",
        case=dict(seed=seed, threads=1),
        parent="cpu",
        candidates=[
            dict(name="2d [round1]", state="eligible", moved_bytes=1024),
            dict(name="2d [2*line1]", state="eligible", moved_bytes=2048),
        ],
        selected="2d [round1]",
        evaluation_ms={"2d [round1]": [4, 4], "2d [2*line1]": [2, 2]},
        wrong_results={},
        trial_ms={},
        decision="formula",
        skip_reason="development",
    )


class Score(unittest.TestCase):
    def test_expanded_counts(self):
        self.assertEqual(counts("3d 3*[2*line1 +round2(2|0)] [matrix=]"), (10, 3))
        for bad in ("line", "2d [unknown]", "2d [0*line1]", "1d [round2] suffix"):
            with self.assertRaises(ValueError):
                counts(bad)

    def test_replication(self):
        rows = observations([trace()])
        weights = fit(rows)
        self.assertTrue(all(w >= 0 for w in weights))
        metrics = report(rows, weights)
        self.assertEqual(metrics["native"]["worst_loss"], 1)
        self.assertEqual(metrics["bytes"]["worst_loss"], 1)
        self.assertEqual(metrics["fitted"]["worst_loss"], 0)

    def test_refuse_incomplete_or_inconsistent(self):
        unchecked = trace()
        del unchecked["wrong_results"]
        for rows in (
            [unchecked],
            [],
            [trace(), trace()],
            [trace(), dict(trace(2), case=dict(seed=2, threads=4))],
            [dict(trace(), wrong_results={"2d [round1]": "numerical"})],
            [dict(trace(), evaluation_ms={"2d [round1]": [1]})],
        ):
            with self.assertRaises(ValueError):
                observations(rows)

    def test_require_matched_runs(self):
        import json
        import tempfile
        from pathlib import Path

        from bench.schedule_score import study

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for run in (1, 2):
                (folder / f"cpu-plan-trials-{run}.jsonl").write_text(
                    json.dumps(trace()), encoding="utf-8"
                )
            self.assertEqual(study(folder)["products"], 1)
            second = trace()
            second["candidates"].reverse()
            (folder / "cpu-plan-trials-2.jsonl").write_text(
                json.dumps(second), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                study(folder)
