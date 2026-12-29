"""Thresholds, the weight guard, and paired CPU development measurements."""

import itertools
import json
import unittest

from bench.schedule_basis_cache import MODES, ROOT, expected_flags, instrument, ratio


class BasisCache(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(expected_flags(7, False)["default"], 1)
        self.assertEqual(expected_flags(8, False)["default"], 6)
        self.assertEqual(expected_flags(7, True)["default"], 2)
        self.assertEqual(expected_flags(20, True)["direct_prefetch"], 6)
        with self.assertRaises(ValueError):
            instrument("#define MRLANG_LINES_WAYS 8")

    def test_pairing(self):
        times = {"a": [10, 2, 3], "b": [1, 2, 100]}
        self.assertEqual(ratio(times, "a", "b"), [0.03, 1, 10])
        with self.assertRaises(ValueError):
            ratio({"a": [1], "b": [1, 1]}, "a", "b")

    def test_archive(self):
        path = ROOT / "docs/design/data/schedule-basis-cache.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        cases = [
            (192, side, f, False, 4)
            for side, f in itertools.product((192, 194), (7, 8, 20))
        ]
        cases.extend((32, 34, f, True, 4) for f in (7, 8))
        cases.extend((192, side, 20, False, 8) for side in (192, 194))
        self.assertCountEqual(
            [
                (r["seed"], (*r["shape"], r["frames"], r["weighted"], r["coils"]))
                for r in rows
            ],
            itertools.product((497, 979), cases),
        )
        for r in rows:
            h, w = r["shape"]
            self.assertEqual(r["frame_bytes"], 8 * h * w)
            self.assertEqual(r["case"]["threads"], 1 if r["coils"] == 4 else 4)
            self.assertTrue(r["way"].endswith(" / coils"))
            self.assertEqual(
                r["metadata"]["work_bytes"], 8 * 5 * h * w * r["case"]["threads"]
            )
            self.assertEqual(r["flags"], expected_flags(r["frames"], r["weighted"]))
            self.assertEqual(set(r["error"]), set(MODES) | {"stock"})
            self.assertLess(max(r["error"].values()), 2e-6)
            self.assertEqual(r["ms"].keys(), r["error"].keys())
            for times in r["ms"].values():
                self.assertEqual(len(times), 0 if r["weighted"] else 15)
                self.assertTrue(all(t > 0 for t in times))
            self.assertEqual(len(r["ratios"]), 0 if r["weighted"] else 5)
            for pair, values in r["ratios"].items():
                self.assertEqual(values, ratio(r["ms"], *pair.split("/")))
