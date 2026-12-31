"""Necessary tolerance checks and matched CPU replay."""

import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class Floor(unittest.TestCase):
    def test_branches(self):
        from bench.cg_map_choice import admission_floor

        b = torch.tensor([3j, 4j])
        codes = torch.tensor([1, 1], dtype=torch.uint8)
        # shift = 1, data norm = 2, mismatch = 0 gives unit solution cap.
        for scale, q, factor in [(0.25, 0.5, 2), (0.25, 2, 2.5), (4, 0, 4.25)]:
            meta = codes, scale, None, q, None
            self.assertAlmostEqual(
                admission_floor(meta, b, 1, 2, 0), 5 * scale / factor
            )
            for norm in (0, float("nan"), float("inf")):
                self.assertEqual(admission_floor(meta, b, 1, norm, 0), 0)


class Archive(unittest.TestCase):
    def test_matched_decisions(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            path = folder / f"cg-map-{name}.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()]

        rows = records("prune")
        self.assertEqual(len(rows), 96)
        for old, new in zip(records("choice"), rows, strict=True):
            for key in (
                "seed",
                "rate",
                "shift",
                "budget",
                "tolerance",
                "selected",
                "image_error",
            ):
                self.assertEqual(old.get(key), new.get(key))
            self.assertEqual(old["products"], new["baseline_products"])
            self.assertLessEqual(new["products"], old["products"])
            trials = new["history"]
            self.assertEqual(sum(r["products"] for r in trials), new["products"])
            self.assertEqual(
                sum(r["storage"] != "fp32" for r in trials), new["extra_adjoints"]
            )
            for before, after in zip(old["history"], trials, strict=True):
                self.assertEqual(before["storage"], after["storage"])
                if before["bound"] is not None and "floor" in after:
                    self.assertLessEqual(after["floor"], before["bound"])
                if after["reason"] == "estimate floor":
                    self.assertNotEqual(before["reason"], "accepted")
                    self.assertGreater(after["floor"], new["tolerance"] * 1.0001)
                    self.assertEqual(after["products"], 0)
                else:
                    self.assertEqual(after["bound"], before["bound"])
