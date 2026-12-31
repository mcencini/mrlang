"""Three-byte CPU dictionary storage checks."""

import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class Packing(unittest.TestCase):
    def test_rounding(self):
        from bench.dictionary_three import Three

        a = torch.zeros(1, 32)
        a[0, :6] = torch.tensor(
            [1 + 2**-16, -1 - 3 * 2**-16, 2 - 2**-16, 2**-142, 3 * 2**-142, -0.0]
        )
        d = Three(a, 64 * 104)
        self.assertEqual(
            d.rows[0, :6, 0].tolist(),
            [
                [63, 128, 0],
                [191, 128, 2],
                [64, 0, 0],
                [0, 0, 0],
                [0, 0, 2],
                [128, 0, 0],
            ],
        )
        with self.assertRaises(MemoryError):
            Three(a, 64 * 104 - 1)
        for bad in (torch.finfo(torch.float32).max, 0.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Three(torch.full_like(a, bad), 64 * 104)

    @unittest.skipUnless(shutil.which("g++"), "requires g++")
    def test_padded_table(self):
        from bench.dictionary_compact import Compact
        from bench.dictionary_three import Three, reference
        from bench.dictionary_workspace import apply, build, workspace

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for dtype in (torch.float32, torch.complex64):
                a = torch.randn(
                    65, 32, dtype=dtype, generator=torch.Generator().manual_seed(254)
                )
                a[1] = a[0]
                x = a[[0, 64, 3]].mT.contiguous()
                _, room = workspace(x, 24576)
                budget = 128 * (3 * 32 * (1 + a.is_complex()) + 8)
                d = Three(a, budget)
                self.assertEqual(d.rows.nbytes + d.norm.nbytes, budget)
                ref = Compact(reference(a), "fp32", 50000)
                self.assertTrue(torch.equal(d.norm, ref.norm))
                got = apply(f, d, x, room)
                self.assertEqual(got[0].tolist(), [0, 64, 3])
                for observed, expected in zip(got, apply(f, ref, x, room), strict=True):
                    self.assertTrue(torch.equal(observed, expected))


class Evidence(unittest.TestCase):
    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-three.jsonl"
        )
        table = {
            (r["family"], r["complex"], r["storage"]): r
            for r in map(json.loads, path.read_text().splitlines())
        }
        self.assertEqual(len(table), 24)
        for family, paired in itertools.product(
            ("random", "decays", "cluster"), (False, True)
        ):
            case = family, paired
            d = table[(*case, "three")]
            self.assertLessEqual(d["room_bytes"], 24576)
            self.assertEqual(d["table_bytes"], 16384 * (8 + 96 * (1 + paired)))
            self.assertEqual(table[(*case, "fp32")]["changed"], 0)
            for half in ("fp16", "bf16"):
                h = table[(*case, half)]
                self.assertLess(d["projection_error"], h["projection_error"])
                if family == "decays":
                    self.assertLess(d["changed"], h["changed"])
            if family == "cluster":
                self.assertGreater(d["changed"], 200)
