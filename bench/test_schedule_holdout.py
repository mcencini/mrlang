"""Test metadata only. Never draw cases during development."""

import json
import unittest
from collections import Counter

from bench.schedule_holdout import manifest, seed, seeded_source


class Frozen(unittest.TestCase):
    def setUp(self):
        self.run = dict(
            target="cpu",
            device="fixture",
            build="test",
            score="baseline",
            calibration="ordinary",
            policy="test",
            precision="complex64",
            workspace_bytes=4096,
        )

    def test_denominator(self):
        suite = manifest(self.run)
        cases = suite["cases"]
        self.assertEqual(cases, suite["handwritten"])
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in cases}), 168)
        self.assertEqual(
            Counter(c["seed"] for c in cases), {4127301: 56, 4127401: 56, 4127501: 56}
        )
        self.assertEqual(sum(c["group"] == "lines" for c in cases), 60)

    def test_no_silent_substitution(self):
        for bad in (
            dict(workspace_bytes=True),
            dict(build=""),
            dict(precision="complex128"),
        ):
            with self.assertRaises(ValueError):
                manifest(self.run | bad)
        with self.assertRaises(ValueError):
            seeded_source(b"revised generator", 0)
        with self.assertRaises(ValueError):
            seed(-1)
