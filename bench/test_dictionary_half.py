"""Half-storage conversion checks and native matching evidence."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Storage(unittest.TestCase):
    def test_components(self):
        from bench.dictionary_half import load, store

        rows = torch.tensor([[1.001 + 0.3j, 2 - 0.5j]], dtype=torch.complex64)
        for dtype in (torch.float16, torch.bfloat16):
            p = store(rows, dtype)
            self.assertEqual(p.dtype, dtype)
            self.assertEqual(p.nbytes, rows.nbytes // 2)
            result = load(p, True)
            self.assertEqual(result.dtype, rows.dtype)
            self.assertTrue(torch.equal(result.imag, rows.imag.to(dtype).float()))
            self.assertTrue(torch.equal(result.real, rows.real.to(dtype).float()))
        for value in (1e-10, 1e5):
            with self.assertRaises(ValueError):
                store(torch.tensor([[1.0], [value]]), torch.float16)


class Results(unittest.TestCase):
    def test_table(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-half.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["complex"], r["family"], r["storage"]) for r in rows],
            itertools.product(
                (False, True), ("random", "decays", "cluster"), ("fp32", "fp16", "bf16")
            ),
        )
        for r in rows:
            single = r["storage"] == "fp32"
            count = r["atoms"] * r["k"] * (1 + r["complex"])
            self.assertEqual(r["bytes"], count * (4 if single else 2))
            self.assertGreaterEqual(r["native_bytes"], 4 * count)
            self.assertTrue(0 <= r["collisions"] <= r["ties"] <= r["voxels"])
            self.assertTrue(0 <= r["unique_changed"] <= r["changed"] <= r["voxels"])
            if single:
                for key in ("changed", "projection_rel", "scale_rel", "row_rel"):
                    self.assertEqual(r[key], 0)
            else:
                self.assertGreater(r["projection_rel"], 0)
                if r["family"] == "cluster":
                    self.assertGreater(r["changed"], 0)
