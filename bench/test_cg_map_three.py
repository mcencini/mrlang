"""E8M15 map precision and replay against historical CPU fallbacks."""

import json
import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(
    torch is not None and sys.byteorder == "little", "requires little-endian torch"
)
class Three(unittest.TestCase):
    def test_rounding(self):
        from bench.cg_map_formats import decode_three, three_bytes
        from bench.dictionary_three import reference

        # Exact ties, carry to the next exponent, signed zero, subnormals.
        x = torch.tensor(
            [1 + 2**-16, 1 + 3 * 2**-16, 2 - 2**-16, 0, 2**-142, 3 * 2**-142],
            dtype=torch.float32,
        )
        x = torch.stack((x, -x))
        y = torch.full_like(x, float("nan"))
        codes = three_bytes(x)
        self.assertEqual(codes.untyped_storage().nbytes(), 3 * x.numel())
        decode_three(codes, y)
        self.assertTrue(
            torch.equal(y.view(torch.int32), reference(x).view(torch.int32))
        )
        for bad in (torch.finfo(torch.float32).max, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                three_bytes(torch.tensor([bad]))

    def test_borrowed_and_owned(self):
        from bench.cg_map_formats import Packed, layout
        from bench.cg_refinement import inputs
        from bench.dictionary_three import reference

        maps, mask, data = inputs(254, 0.5)
        for reuse in (True, False):
            cost = sum(layout(maps.shape, "three", reuse=reuse))
            self.assertEqual(cost, 6432 if reuse else 8480)
            with self.assertRaises(MemoryError):
                Packed(maps, mask, "three", cost - 1, reuse=reuse)
            op = Packed(maps, mask, "three", cost, reuse=reuse)
            op.metadata(maps)
            for i, image in enumerate(maps):
                self.assertTrue(
                    torch.equal(op.coil(i, torch.empty_like(image)), reference(image))
                )
            x = maps[1]
            torch.testing.assert_close(
                torch.vdot(op(x).flatten(), data.flatten()),
                torch.vdot(x.flatten(), op.H(data).flatten()),
                atol=2e-6,
                rtol=2e-5,
            )


class Replay(unittest.TestCase):
    def test_no_full_precision_fallback(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            path = folder / f"cg-map-{name}.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()]

        rows = records("three")
        old = [r for r in records("reuse") if r["budget"] == 8192]
        self.assertEqual(len(rows), 24)
        for before, after in zip(old, rows, strict=True):
            for key in ("seed", "rate", "shift", "tolerance"):
                self.assertEqual(before[key], after[key])
            self.assertEqual(after["budget"], 6432)
            self.assertEqual(
                after["selected"], "three" if before["selected"] == "fp32" else "fp16"
            )
            for attempt in after["history"]:
                self.assertLessEqual(attempt["bytes"], 6432)
            final = after["history"][-1]
            self.assertLessEqual(after["image_error"], final["bound"])
            self.assertLessEqual(final["bound"], 0.01)
