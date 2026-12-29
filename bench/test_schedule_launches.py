"""Cross-check the two launch schemas against synthetic groups summaries."""

import unittest

from bench.schedule_launches import audit


class Launches(unittest.TestCase):
    def setUp(self):
        meta = dict(libraries="build", card="device", size=256, coils=8)
        row = dict(
            case="regular 2 x 2",
            way="N",
            status="faster",
            hand_mib=9,
            passes_mib=8,
            extra_mib=-1,
        )
        self.groups = dict(metadata=meta, rows=[row])
        common = dict(meta, units="ms, MiB, bytes")
        self.header = dict(common, tool="trace of the driver's profiler")
        self.hand = dict(
            case="regular 2x2",
            way="N",
            route="hand",
            size=256,
            peak=10,
            kernels=[dict(launches=2, spill_loads=4, threads=64)],
            launches=3,
        )
        self.first = [
            dict(common, tool="cupti trace", route="passes"),
            dict(
                case=row["case"],
                way="N",
                peak=8,
                lib=4,
                seq=[
                    ["memset", 1, 0.01, None],
                    ["x", 2, 3, "4", 128, 32, 0, 69760, 0, None],
                ],
            ),
        ]

    def test_scopes_and_unknowns(self):
        result = audit(self.groups, [self.header, self.hand], self.first)
        self.assertEqual(result["pairs"][0]["inclusive_mib"], [10, 12])
        self.assertEqual(result["transitions"], {"lower->higher": 1})
        hand = result["resources"]["hand"]
        self.assertEqual(hand["launches_with_positive_spill_entry"], 2)
        passes = result["resources"]["passes"]
        self.assertEqual(passes["other_launches"], 1)
        self.assertEqual(passes["missing_at_once"], 1)
        self.assertEqual(passes["missing_spill_loads"], 1)
        self.assertEqual(passes["max_static_shared"], 0)

    def test_missing_is_unpaired(self):
        result = audit(self.groups, [self.header, self.hand])
        self.assertEqual(result["pairs"], [])
        self.assertEqual(result["missing"][0]["routes"], ["passes"])

    def test_inconsistent_rows(self):
        for other in (
            self.hand,
            dict(self.hand, case="unknown"),
            dict(self.hand, size=192),
        ):
            with self.assertRaises(ValueError):
                audit(self.groups, [self.header, self.hand, other])
        with self.assertRaises(ValueError):
            audit(self.groups, [dict(self.header, card="other"), self.hand])
        for bad in (dict(peak=float("nan")), dict(launches=1)):
            with self.assertRaises(ValueError):
                audit(self.groups, [self.header, dict(self.hand, **bad)])
