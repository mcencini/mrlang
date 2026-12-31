"""One-coil decode accuracy, memory and admission checks."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

TOTAL = {"fp16": 6432, "bf16": 6432, "int8": 4400, "int8x16": 4896}


@unittest.skipIf(torch is None, "requires torch")
class Maps(unittest.TestCase):
    def test_budget_and_adjoint(self):
        from bench.cg_map_formats import Packed
        from bench.cg_refinement import inputs

        maps, mask, data = inputs(254, 0.5)
        x = maps[1].clone()
        for storage, limit in TOTAL.items():
            with self.assertRaises(MemoryError):
                Packed(maps, mask, storage, limit - 1)
            op = Packed(maps, mask, storage, limit)
            self.assertEqual(op.buffer.nbytes + op.payload, limit)
            meta = op.metadata(maps)
            decoded = torch.stack([op.coil(i).clone() for i in range(len(maps))])
            self.assertTrue(
                (
                    (decoded.cdouble() - maps.cdouble()).norm(dim=0)
                    <= meta[0].double() * meta[1]
                ).all()
            )

            def dot(a, b):
                return torch.vdot(a.flatten(), b.flatten())

            y = op(x)
            torch.testing.assert_close(
                dot(y, data), dot(x, op.H(data)), atol=2e-6, rtol=2e-5
            )
            torch.testing.assert_close(dot(x, op.N(x)), dot(y, y))
            self.assertTrue(torch.equal(y, op(x)))

    def test_overflow(self):
        from bench.cg_map_formats import Packed

        maps = torch.full((1, 2, 4), 65536.0, dtype=torch.complex64)
        mask = torch.ones(2, 4, dtype=torch.bool)
        with self.assertRaises(ValueError):
            Packed(maps, mask, "fp16", 500)
        self.assertTrue(torch.equal(Packed(maps, mask, "bf16", 500).coil(0), maps[0]))
        with self.assertRaises(ValueError):
            Packed(maps, mask.float(), "bf16", 500)


class Evidence(unittest.TestCase):
    def test_budgets(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/cg-map-formats.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            ((r["storage"], r["seed"], r["rate"], r["shift"]) for r in rows),
            itertools.product(TOTAL, range(254, 260), (0.2, 0.5), (0.1, 0.001)),
        )
        for r in rows:
            self.assertEqual(r["map_bytes"] + r["decode_bytes"], TOTAL[r["storage"]])
            for value in r["estimates"].values():
                if value is not None:
                    self.assertLessEqual(r["image_error"], value)
        for storage, count in (("fp16", 12), ("bf16", 6)):
            values = [
                r["estimates"]["spatial"] for r in rows if r["storage"] == storage
            ]
            self.assertEqual(sum(v is not None and v <= 0.01 for v in values), count)
