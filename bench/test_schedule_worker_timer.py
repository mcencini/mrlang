import unittest

from bench.schedule_worker_timer import extra, read, replay, study


class WorkerTimer(unittest.TestCase):
    def test_isolated_low_sample(self):
        result = extra(0, dict(a=[1, 1, 1], b=[0.99, 2, 2]))
        self.assertEqual(
            result, dict(minimum="b", margin="a", consensus="a", clear="a")
        )
        self.assertEqual(set(extra(0, dict(a=[2] * 3, b=[1] * 3)).values()), {"b"})

    def test_coverage(self):
        for run in study():
            for arm in ("fixed", "cycle"):
                data = run[arm]
                self.assertEqual(data["products"], 62)
                self.assertGreaterEqual(data["calls"], 27)
                for stats in data["rules"].values():
                    self.assertLessEqual(
                        stats["within"], data["rules"]["oracle"]["within"]
                    )

    def test_missing_trials(self):
        with self.assertRaises(ValueError):
            replay([], read(4, 0), read(4, 1), "fixed")
