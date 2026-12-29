"""One-table ownership, budgets, ties, padding and archived comparison."""

import json
import shutil
import tempfile
import unittest
import weakref
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class CompactTest(unittest.TestCase):
    def test_budget_and_ownership(self):
        from bench.dictionary_compact import Compact

        for storage, size in (("fp32", 4), ("fp16", 2), ("bf16", 2)):
            rows = torch.randn(65, 32, dtype=torch.complex64)
            budget = 128 * (64 * size + 8)
            with self.assertRaises(MemoryError):
                Compact(rows, storage, budget - 1)
            obj = Compact(rows, storage, budget)
            ref = weakref.ref(rows)
            del rows
            self.assertIsNone(ref())
            self.assertEqual(
                obj.rows.untyped_storage().nbytes()
                + obj.norm.untyped_storage().nbytes(),
                budget,
            )
            self.assertEqual(
                {k for k, v in vars(obj).items() if isinstance(v, torch.Tensor)},
                {"norm", "rows"},
            )

    @unittest.skipUnless(shutil.which("g++"), "requires g++")
    def test_partial_group(self):
        from bench.dictionary_compact import FORMATS, Compact, build

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for storage in FORMATS:
                atoms = torch.zeros(65, 32, dtype=torch.complex64)
                atoms[:, 0] = 2j
                atoms[-1, 0] = 0
                atoms[-1, 1] = 4
                d = Compact(atoms, storage, 100000)
                x = atoms[[0, 64, 0]].mT.clone()
                x[:, 2] = 0
                del atoms
                ids, scale, proj = d.apply(f, x)
                self.assertEqual(ids.tolist(), [0, 64, 0])
                self.assertEqual(scale.tolist(), [1, 1, 0])
                self.assertTrue(torch.equal(proj, x))


class Evidence(unittest.TestCase):
    def test_same_labels(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return map(
                json.loads,
                (folder / f"dictionary-{name}.jsonl").read_text().splitlines(),
            )

        def key(r):
            return r["family"], r["complex"], r["storage"]

        expected = {key(r): r for r in records("half")}
        rows = list(records("compact"))
        self.assertCountEqual([key(r) for r in rows], list(expected))
        for row in rows:
            ref = expected[key(row)]
            self.assertEqual(row["changed"], ref["changed"])
            self.assertEqual(row["rows_bytes"], ref["bytes"])
            self.assertEqual(row["norm_bytes"], ref["atoms"] * 8)
            self.assertAlmostEqual(
                row["projection_rel"], ref["projection_rel"], delta=2e-6
            )
            self.assertAlmostEqual(row["scale_rel"], ref["scale_rel"], delta=2e-6)
