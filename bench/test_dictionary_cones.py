"""Reproduction checks for the native cone comparison."""

import itertools
import json
import math
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


class Evidence(unittest.TestCase):
    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_order_and_layout(self):
        from types import SimpleNamespace

        from bench.dictionary_cones import PATHS, orders, prepare

        self.assertCountEqual(orders(), list(itertools.permutations(PATHS)) * 2)
        r = torch.arange(128, dtype=torch.float64)
        d = SimpleNamespace(_unit=torch.complex(r, -r)[:, None], _over=r[:, None])
        rows, _, _, _ = prepare(d)
        self.assertEqual(rows.shape, (2, 2, 64))
        self.assertEqual(rows[1, :, 6].tolist(), [70, -70])

    def test_records(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-cones.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["family"], r["complex"]) for r in rows],
            itertools.product(("random", "decays", "cluster"), (False, True)),
        )
        for r in rows:
            self.assertEqual(r["flags"], {"default": 0, "whole": 1})
            self.assertEqual((r["atoms"], r["k"], r["voxels"]), (16384, 32, 256))
            self.assertEqual(
                r["grouped_bytes"], 4 * r["atoms"] * r["k"] * (1 + r["complex"])
            )
            self.assertGreater(r["native_bytes"], r["grouped_bytes"])
            self.assertEqual(r["max_scale_error"]["default"], 0)
            self.assertLess(r["max_scale_error"]["grouped"], 2e-6)
            for key, n in [("samples_ms", 12), ("first_ms", 3)]:
                self.assertEqual(set(r[key]), {"default", "whole", "grouped"})
                for times in r[key].values():
                    self.assertEqual(len(times), n)
                    self.assertTrue(all(0 < t < math.inf for t in times))
