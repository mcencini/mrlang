"""Tiled packing across tail, zero and nonuniform blocks."""

import json
import unittest
from pathlib import Path
from statistics import median

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Setup(unittest.TestCase):
    def test_tail_and_shared_unit(self):
        from bench.cg_map_formats import Packed

        gen = torch.Generator().manual_seed(254)
        maps = torch.randn(3, 5, 8, dtype=torch.complex64, generator=gen)
        maps[:, 0].zero_()
        maps[:, -1].mul_(128)
        mask = torch.rand(5, 8, generator=gen) < 0.6
        for storage in ("peakbyte16x16", "byte16x16"):
            ref = Packed(maps, mask, storage, 4096, reuse=True)
            base = ref.metadata(maps)
            for tile in (8, 16, 128):
                op = Packed(maps, mask, storage, ref.payload, reuse=True, tile=tile)
                for key in ("codes", "scales", "unit"):
                    self.assertTrue(torch.equal(getattr(op, key), getattr(ref, key)))
                meta = op.metadata(maps)
                self.assertEqual(meta[1:], base[1:])
                self.assertTrue(torch.equal(meta[0], base[0]))
                self.assertTrue(torch.equal(op.N(maps[1]), ref.N(maps[1])))
        for tile in (0, -8, 12, 8.0):
            with self.assertRaises(ValueError):
                Packed(maps, mask, "byte16x16", 4096, reuse=True, tile=tile)
        maps[1, -1, 1] = float("nan")
        with self.assertRaises(ValueError):
            Packed(maps, mask, "byte16x16", 4096, reuse=True, tile=16)

    def test_live_storage(self):
        from bench.cg_map_setup import Live

        x = torch.zeros(12)
        with Live(x) as tracker:
            view = x[:3]
            y = x.clone()
            self.assertEqual(tracker.peak, 2 * x.nbytes)
            del y
            z = view.clone()
            self.assertEqual(sum(tracker.storage.values()), x.nbytes + z.nbytes)
        self.assertEqual(tracker.peak, 2 * x.nbytes)


class Evidence(unittest.TestCase):
    def test_measured_peaks(self):
        path = (
            Path(__file__).resolve().parents[1] / "docs/design/data/cg-map-setup.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(len(rows), 18)
        for ref, small, large in zip(rows[::3], rows[1::3], rows[2::3], strict=True):
            for row in (small, large):
                for key in ("source", "payload", "seed", "n"):
                    self.assertEqual(row[key], ref[key])
                self.assertEqual(row["median_ms"], median(row["ms"]))
            self.assertLess(small["peak"], ref["peak"])
            self.assertGreaterEqual(
                small["peak"], small["source"] + small["payload"] - 32
            )
