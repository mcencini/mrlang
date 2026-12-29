"""One-pass interval reduction and archived CPU results."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Streaming(unittest.TestCase):
    def test_partial_tiles_and_overflow(self):
        from bench.dictionary_tiles import compress, screen

        # The best direction arrives last. A local overflow must be reversible.
        unit = torch.eye(8, dtype=torch.float64)[[0, 0, 0, 1, 2, 1, 3]]
        x = torch.eye(8, dtype=torch.float32)[:, :5].clone()
        x[:, 4] = 0
        for tile in (1, 3, 5, 7):
            chunks = compress(unit, 4, tile)
            got = screen(chunks, x, 2)
            self.assertEqual(
                got.sort(dim=0).values.tolist(),
                [[-1, 3, -1, -1, -1], [-1, 5, 4, 6, -1]],
            )
            self.assertTrue((screen(chunks, x * float("inf"), 2) == -1).all())

    def test_compare_single_voxel(self):
        from bench.dictionary_int8 import encode
        from bench.dictionary_int8 import screen as one
        from bench.dictionary_tiles import compress, screen

        g = torch.Generator().manual_seed(7)
        unit = torch.randn(29, 8, generator=g, dtype=torch.complex128)
        unit /= unit.norm(dim=1, keepdim=True)
        x = unit[::3].mT.cfloat() * 1j
        rows, radius, _ = encode(unit, 4)
        for tile in (2, 8, 29):
            got = screen(compress(unit, 4, tile), x, 5)
            for column, s in zip(got.mT, x.mT, strict=True):
                expected = one(rows, radius, s, 5)[1]
                self.assertEqual(
                    column[column >= 0].sort().values.tolist(), expected.tolist()
                )


class Evidence(unittest.TestCase):
    def test_records(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-tiles.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["complex"], r["family"], r["batch"]) for r in rows],
            itertools.product(
                (False, True), ("random", "decays", "cluster"), (32, 128)
            ),
        )
        for r in rows:
            n, k = r["atoms"], r["k"] * (1 + r["complex"])
            self.assertEqual(r["packed_bytes"], n * (k + 4 * k // r["width"] + 4))
            ok = r["voxels"] - r["fallback"]
            self.assertTrue(ok <= r["candidates"] <= ok * r["cap"])
            self.assertTrue(
                r["candidates"]
                <= r["union_comparisons"]
                <= r["batch"] * r["candidates"]
            )
            self.assertEqual(len(r["samples_ms"]), 5)
            if r["family"] == "cluster":
                self.assertEqual(ok, 0)
            for sample in r["samples_ms"]:
                self.assertTrue(
                    all(sample[k] > 0 for k in ("full", "screen", "rerank"))
                )
                self.assertEqual(sample["repeat"] > 0, ok > 0)
