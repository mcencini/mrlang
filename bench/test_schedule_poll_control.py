"""Small controls for archived trial comparisons."""

import unittest

from bench.schedule_poll_control import compare, provenance


class Check(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            id="a",
            hashes={"x": "a"},
            selected="K",
            trial_ms={"K": 1, "A": 2},
            public=dict(routes={"K": dict(ms_at=[2, 3]), "A": dict(ms_at=[4])}),
            phases={
                "first call": 0,
                "warm call": 1,
                "public": 2,
                "cold peak": 5,
                "written": 6,
            },
            first=dict(driver_peak_bytes=10),
            watched=dict(driver_peak_bytes=12),
            cold_peak_bytes=12,
        )

    def test_margin(self):
        old = dict(self.row, trial_ms={"K": 2, "A": 1}, selected="A")
        controls = [
            dict(id="a", how=h, trial=old["trial_ms"], selected="A")
            for h in ("plain", "two", "look", "both")
            for _ in range(3)
        ]
        result = compare(old, self.row, controls)
        self.assertEqual(result["old_us"], -1000)
        self.assertEqual(result["new_us"], 1000)
        self.assertEqual(result["arms"]["look"]["same"], 0)
        self.assertEqual(result["peak"]["delay_s"], 1)
        with self.assertRaises(ValueError):
            compare(old, self.row, controls[:-1])
        with self.assertRaises(ValueError):
            compare(dict(old, hashes={}), self.row, controls)
        with self.assertRaises(ValueError):
            compare(dict(old, trial_ms={"K": 1}), self.row, controls)

    def test_provenance(self):
        with self.assertRaises(ValueError):
            provenance(dict(self.row, cold_peak_bytes=10))
        self.row["phases"]["cold peak"] = 4
        with self.assertRaises(ValueError):
            provenance(self.row)
