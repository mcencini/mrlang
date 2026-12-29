"""Audit the CPU solver evidence without requiring shared libraries in CI."""

import itertools
import json
import os
import unittest
from pathlib import Path
from statistics import median


class Reuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/schedule-cg-reuse.jsonl"
        )
        cls.rows = list(map(json.loads, path.read_text().splitlines()))

    def test_routes(self):
        self.assertCountEqual(
            [(r["n"], r["steps"]) for r in self.rows],
            itertools.product((32, 64, 128), (1, 8, 16)),
        )
        for r in self.rows:
            k = r["steps"]
            self.assertEqual(r["audit"]["bound"], dict(repeats=0, choices=2))
            self.assertEqual(r["audit"]["lookup"], dict(repeats=0, choices=k))
            for route in ("callback", "copy", "into"):
                self.assertEqual(r["audit"][route], dict(repeats=k, choices=0))
            self.assertEqual(r["workspace_bytes"], 8 * r["n"] ** 2)
            self.assertEqual(r["passes"], 12)

    def test_turns_and_fidelity(self):
        for r in self.rows:
            t = r["solve_us"]
            self.assertEqual(set(t), {"bound", "callback", "copy", "into", "lookup"})
            for name, v in t.items():
                self.assertEqual(len(v), 15)
                for total, loop in zip(v, r["loop_us"][name], strict=True):
                    self.assertTrue(0 < loop <= total)
                self.assertEqual(median(r["loop_us"][name]), r["loop_summary_us"][name])
                self.assertLess(r["error"][name], 3e-6)
                if r["steps"] == 16:
                    self.assertLess(r["residual"][name], 1e-5)
                self.assertEqual(median(v), r["summary_us"][name])
            for pair, gap in r["summary_us"].items():
                if "-" in pair:
                    a, b = pair.split("-")
                    paired = sorted(x - y for x, y in zip(t[a], t[b], strict=True))
                    self.assertEqual(gap, [paired[3], paired[7], paired[11]])

    @unittest.skipUnless(
        os.getenv("MRLANG_CG_REUSE_CHECK") == "1", "requires native CPU passes"
    )
    def test_native(self):
        import torch

        from bench.schedule_cg_reuse import measure

        torch.set_num_threads(1)
        row = measure(32, 8, turns=1)
        self.assertLess(max(row["error"].values()), 3e-6)
        self.assertLess(max(row["residual"].values()), 0.002)
        self.assertEqual(row["audit"]["lookup"]["choices"], 8)
