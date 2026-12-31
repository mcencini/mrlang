"""Reproduce the fixed CPU transfer check without a native runtime."""

import unittest

from bench.schedule_worker_transfer import read, study


class Transfer(unittest.TestCase):
    def setUp(self):
        self.first, self.second = read(0), read(1)

    def test_recordings(self):
        results = study(self.first, self.second)
        for run, before in zip(results["runs"], (10, 12), strict=True):
            self.assertEqual((run["before"], run["within"]), (before, 18))
            self.assertEqual(run["team"]["switches"], 24)
            self.assertEqual(run["controls"]["switches"], 12)
        self.assertEqual(
            results["repeated"]["team"],
            dict(ratio=[79224, 79225, 79234], vs_automatic=[]),
        )
        self.assertEqual(
            results["repeated"]["controls"]["ratio"], [79220, 79223, 79232, 79235]
        )

    def test_order_and_coverage(self):
        for changed in (
            self.second[:-1],
            self.second[::-1],
            self.second + [self.second[-1]],
        ):
            with self.assertRaises(ValueError):
                study(self.first, changed)

    def test_identity(self):
        case = self.second[0]["case"]
        for key, value in (
            ("order_seed", 0),
            ("input", [3, 40, 60, 54]),
            ("affinity", [4]),
            ("runtime", "other"),
        ):
            saved = case[key]
            case[key] = value
            with self.assertRaises(ValueError):
                study(self.first, self.second)
            case[key] = saved

    def test_control_error_and_rounds(self):
        control = self.second[0]["automatic"]
        control["image_error"] = 2e-5
        with self.assertRaises(ValueError):
            study(self.first, self.second)
        control["image_error"] = 0
        control["ms"].pop()
        with self.assertRaises(ValueError):
            study(self.first, self.second)

    def test_other_names_matter(self):
        candidate = self.second[0]["candidates"][1]
        candidate["work_bytes"] += 8
        with self.assertRaises(ValueError):
            study(self.first, self.second)
        candidate["image_error"] = 2e-5
        self.first[-1]["candidates"][1] = candidate
        with self.assertRaises(ValueError):
            study(self.first, self.second)
