"""Scaled INT16 SENSE maps and paired image admission."""

import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Scale(unittest.TestCase):
    def test_rounding(self):
        from bench.toeplitz_int8 import pack

        x = torch.tensor([[32767.0, -32767.0, 1.5, 2.5, 0.0, 0.0, 0.0, 0.0]])
        code, scale = pack(x, 4, dtype=torch.int16)
        self.assertEqual(code.dtype, torch.int16)
        self.assertEqual(code.flatten().tolist(), [32767, -32767, 2, 2, 0, 0, 0, 0])
        self.assertTrue(torch.equal(scale, torch.ones_like(scale)))
        with self.assertRaises(ValueError):
            pack(x, 4, dtype=torch.float32)

    def test_block_errors(self):
        from bench.cg_map_formats import Packed
        from bench.cg_refinement import inputs

        maps, mask, data = inputs(254, 0.5)
        errors = []
        for name, cost in (("int16", 4400), ("int16x16", 4896), ("fit16x16", 4896)):
            with self.assertRaises(MemoryError):
                Packed(maps, mask, name, cost - 1, reuse=True)
            op = Packed(maps, mask, name, cost, reuse=True)
            self.assertEqual(op.payload, cost)
            op.metadata(maps)
            decoded = torch.stack(
                [op.coil(i, torch.empty_like(m)) for i, m in enumerate(maps)]
            )
            errors.append(
                torch.view_as_real(decoded.cdouble() - maps.cdouble())
                .view(-1, 16)
                .square()
                .sum(-1)
            )
            x = maps[1]
            torch.testing.assert_close(
                torch.vdot(op(x).flatten(), data.flatten()),
                torch.vdot(x.flatten(), op.H(data).flatten()),
                atol=2e-6,
                rtol=2e-5,
            )
        self.assertTrue((errors[2] <= errors[1]).all())
        self.assertTrue((errors[2] < errors[1]).any())


class Replay(unittest.TestCase):
    def test_fixed_cap(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"
        rows = list(
            map(json.loads, (folder / "cg-map-int16.jsonl").read_text().splitlines())
        )
        self.assertEqual(len(rows), 48)
        peak, fit = rows[::2], rows[1::2]
        self.assertEqual(sum(r["selected"] is None for r in peak), 6)
        for a, b in zip(peak, fit, strict=True):
            for key in ("seed", "rate", "shift"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(b["budget"], 4896)
            self.assertLessEqual(b["history"][-1]["bytes"], 4896)
            self.assertLessEqual(b["image_error"], b["history"][-1]["bound"])
            self.assertLessEqual(b["history"][-1]["bound"], 0.01)
            self.assertEqual(b["selected"], a["selected"] or "fit16x16")
