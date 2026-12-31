"""Decode into FFT storage, leaving caller tensors alone."""

import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class Reuse(unittest.TestCase):
    def test_exact_workspace(self):
        from bench.cg_map_formats import FORMATS, Packed, layout
        from bench.cg_refinement import inputs

        maps, mask, data = inputs(254, 0.5)
        x = maps[2]
        before = [t.clone() for t in (maps, mask, data)]
        for name in FORMATS:
            payload, decode = layout(maps.shape, name)
            self.assertEqual(layout(maps.shape, name, reuse=True), (payload, 0))
            with self.assertRaises(MemoryError):
                Packed(maps, mask, name, payload - 1, reuse=True)
            op = Packed(maps, mask, name, payload, reuse=True)
            ref = Packed(maps, mask, name, payload + decode)
            self.assertIsNone(op.buffer)
            scratch = torch.empty_like(maps[0])
            self.assertEqual(op.coil(0, scratch).data_ptr(), scratch.data_ptr())
            with self.assertRaises(ValueError):
                op.coil(0)
            for _ in range(2):
                self.assertTrue(torch.equal(op(x), ref(x)))
                self.assertTrue(torch.equal(op.H(data), ref.H(data)))
                self.assertTrue(torch.equal(op.N(x), ref.N(x)))
                torch.testing.assert_close(op(x.T), ref(x.T), atol=5e-7, rtol=1e-6)
                torch.testing.assert_close(op.N(x.T), ref.N(x.T), atol=5e-7, rtol=1e-6)
            for old, new in zip(before, (maps, mask, data), strict=True):
                self.assertTrue(torch.equal(old, new))


class Archive(unittest.TestCase):
    def test_reduced_caps(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            path = folder / f"cg-map-{name}.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()]

        rows = records("reuse")
        self.assertEqual(len(rows), 96)
        for old, new in zip(records("prune"), rows, strict=True):
            for key in (
                "seed",
                "rate",
                "shift",
                "selected",
                "image_error",
                "products",
                "tolerance",
            ):
                self.assertEqual(old.get(key), new.get(key))
            self.assertEqual(new["baseline_budget"], old["budget"])
            self.assertEqual(
                new["budget"], old["budget"] - (2048 if old["budget"] < 8192 else 0)
            )
            for a, b in zip(old["history"], new["history"], strict=True):
                for key in ("storage", "reason", "bound", "floor", "products"):
                    self.assertEqual(a.get(key), b.get(key))
                self.assertLessEqual(b["bytes"], new["budget"])
                self.assertEqual(
                    a["bytes"] - b["bytes"], 0 if a["storage"] == "fp32" else 2048
                )
