"""Numerical and archived signal matching checks for #254."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class NumericChecks(unittest.TestCase):
    def test_intervals(self):
        from bench.dictionary_int8 import shortlist

        scores = torch.tensor([0.75, 0.125, 1.0])
        radius = torch.tensor([0.125, 0.0, 0.125])
        self.assertEqual(shortlist(scores, radius, 2).tolist(), [0, 2])
        self.assertIsNone(shortlist(scores, radius, 1))
        self.assertIsNone(shortlist(scores * float("nan"), radius, 3))
        self.assertIsNone(shortlist(scores, -radius, 3))

    def test_complex_directions(self):
        from bench.dictionary_int8 import angular, encode, screen

        g = torch.Generator().manual_seed(7)
        unit = torch.randn(24, 16, dtype=torch.complex128, generator=g)
        unit = unit / unit.norm(dim=1, keepdim=True)
        unit[3] = unit[0]
        rows, radius, storage = encode(unit, 8)
        self.assertEqual(storage, dict(codes=768, scales=384, radii=96))
        with self.assertRaises(ValueError):
            encode(unit, 32)
        s = 1j * unit[0].cfloat()
        self.assertEqual(screen(rows, radius, s, 2)[1].tolist(), [0, 3])
        self.assertIsNone(screen(rows, radius, s * 0, 2)[1])
        for voxel in unit:
            score = (rows.cdouble().conj() @ voxel).abs()
            actual = (unit.conj() @ voxel).abs()
            self.assertTrue(
                ((score - actual).abs() <= angular(score, radius) + 2e-7).all()
            )


class Evidence(unittest.TestCase):
    def test_rows(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-int8.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["kind"], r["family"], r["width"]) for r in rows],
            itertools.product(
                ("real", "phase", "complex"), ("random", "decays", "cluster"), (8, 32)
            ),
        )
        for r in rows:
            n = r["atoms"]
            count = n * r["coefficients"] * (1 + (r["kind"] == "complex"))
            self.assertEqual(
                r["bytes"],
                dict(
                    codes=count,
                    scales=count * 4 // r["width"],
                    radii=n * 4,
                    fp32_rows=4 * count,
                    unit=8 * count,
                    reciprocal=8 * n,
                ),
            )
            for key in ("missed", "changed", "scale_error", "projection_error"):
                self.assertEqual(r[key], 0)
            self.assertEqual(r["zero"], 1)
            accepted = r["voxels"] - r["fallback"]
            self.assertTrue(accepted <= r["reranked"] <= r["cap"] * accepted)
            if r["family"] == "cluster":
                self.assertEqual(accepted, 0)
                self.assertGreater(r["top8_misses"], 0)
            if r["family"] == "decays":
                self.assertLess(r["fallback"], r["simple_fallback"])
