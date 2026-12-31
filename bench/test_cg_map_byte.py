"""One-byte block scale range, actual decode and selection checks."""

import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Byte(unittest.TestCase):
    def test_scale_range(self):
        from bench.cg_map_formats import byte_scale

        for value in (0.0, 2**-90, 0.5, 2**30):
            pairs = torch.full((1, 16), value, dtype=torch.float32)
            codes, q, unit = byte_scale(pairs, 16, fit=True)
            self.assertEqual(q.dtype, torch.uint8)
            self.assertGreater(q.item(), 0)
            self.assertGreater(unit.item(), 0)
            decoded = codes.float() * q * unit
            self.assertLessEqual(
                (decoded - pairs).abs().max(), q.item() * unit.item() / 2
            )
        for value in (2**-149, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                byte_scale(torch.full((1, 16), value), 16, fit=True)

    def test_borrow_and_decode(self):
        from bench.cg_map_formats import Packed
        from bench.cg_refinement import inputs

        maps, mask, data = inputs(254, 0.5)
        errors = []
        for name in ("peakbyte16x16", "byte16x16"):
            with self.assertRaises(MemoryError):
                Packed(maps, mask, name, 4515, reuse=True)
            op = Packed(maps, mask, name, 4516, reuse=True)
            self.assertEqual(op.scales.nbytes + op.unit.nbytes, 132)
            codes, scale, *_ = op.metadata(maps)
            decoded = torch.stack(
                [op.coil(i, torch.empty_like(m)) for i, m in enumerate(maps)]
            )
            delta = maps.cdouble() - decoded.cdouble()
            self.assertTrue((delta.norm(dim=0) <= codes.double() * scale).all())
            errors.append(torch.view_as_real(delta).view(-1, 16).square().sum(-1))
            x = maps[1]
            torch.testing.assert_close(
                torch.vdot(op(x).flatten(), data.flatten()),
                torch.vdot(x.flatten(), op.H(data).flatten()),
                atol=2e-6,
                rtol=2e-5,
            )
        self.assertTrue((errors[1] <= errors[0]).all())
        self.assertTrue((errors[1] < errors[0]).any())


class Replay(unittest.TestCase):
    def test_fixed_cap(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return list(
                map(
                    json.loads,
                    (folder / f"cg-map-{name}.jsonl").read_text().splitlines(),
                )
            )

        rows = records("byte")
        self.assertEqual(len(rows), 48)
        for old, peak, fit in zip(
            records("int16")[1::2], rows[::2], rows[1::2], strict=True
        ):
            for key in ("seed", "rate", "shift", "tolerance"):
                self.assertEqual(old[key], fit[key])
                self.assertEqual(peak[key], fit[key])
            self.assertEqual(fit["budget"], 4516)
            self.assertLessEqual(fit["history"][-1]["bytes"], 4516)
            self.assertLessEqual(fit["image_error"], fit["history"][-1]["bound"])
            self.assertLessEqual(fit["history"][-1]["bound"], 0.01)
            if old["selected"] == "fit16x16":
                self.assertEqual(fit["selected"], "byte16x16")
                self.assertIsNone(peak["selected"])
            else:
                self.assertEqual(fit["selected"], old["selected"])
