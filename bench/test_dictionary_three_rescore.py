"""Check compact three-byte ranking, original ties and fallback."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None or not shutil.which("g++"), "requires CPU torch and g++")
class Native(unittest.TestCase):
    def test_widths_and_ties(self):
        from bench.dictionary_rescore import split
        from bench.dictionary_three import Three
        from bench.dictionary_timed import build, match

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for dtype in (torch.float32, torch.complex64):
                atoms = torch.zeros(64, 32, dtype=dtype)
                atoms[:, 0] = 1
                atoms[-1, 0] = 0
                atoms[-1, 1] = 1
                x = atoms[[63, 0, 63]].mT

                def fallback(y, x=x):
                    self.assertTrue(torch.equal(y, x[:, 1:2]))
                    return SimpleNamespace(index=torch.zeros(1, dtype=torch.int32))

                d = SimpleNamespace(
                    atoms=atoms, _unit=atoms, _over=torch.ones(64, 1), match=fallback
                )
                p = Three(atoms, atoms.nbytes)
                table = p.rows, p.norm, split(atoms), (0.0, 1e-5)
                for k in (1, 3, 16, 63):
                    index, _, width, *_ = match(f, d, table, x, k, 2, fixed=True)
                    self.assertEqual(index.tolist(), [63, 0, 63])
                    self.assertEqual(width.tolist(), [k] * 3)
                index, _, width, *_ = match(f, d, table, x, 16, 2)
                self.assertEqual(index.tolist(), [63, 0, 63])
                self.assertEqual(width.tolist(), [1, 0, 1])
                with self.assertRaises(ValueError):
                    match(f, d, table, x, 64, 2, fixed=True)


class Evidence(unittest.TestCase):
    def test_archive(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return map(
                json.loads,
                (folder / f"dictionary-{name}.jsonl").read_text().splitlines(),
            )

        baseline = {
            (r["family"], r["complex"]): r["changed"]
            for r in records("three")
            if r["storage"] == "three"
        }
        data = list(records("three-rescore"))
        self.assertEqual(len(data), 56)
        for r in data:
            self.assertLessEqual(r["scratch_bytes"], 41 * 1024)
            self.assertLessEqual(r["rescored"], r["signals"] * r["cap"])
            if not r["fixed"]:
                self.assertEqual(r["misses"], 0)
                self.assertEqual(r["projection_error"], 0)
                continue
            self.assertEqual(r["fallback"], 0)
            self.assertEqual(r["rescored"], r["signals"] * r["cap"])
            if r["family"] == "wide":
                if r["cap"] == 16:
                    self.assertGreater(r["misses"], 0)
            elif r["cap"] == 1:
                self.assertEqual(r["misses"], baseline[r["family"], r["complex"]])
            elif r["cap"] >= 16:
                self.assertEqual(r["misses"], 0)


@unittest.skipIf(torch is None or not shutil.which("g++"), "requires CPU torch and g++")
class Rescan(unittest.TestCase):
    def test_scattered_ties(self):
        from bench.dictionary_rescore import split
        from bench.dictionary_three import Three
        from bench.dictionary_timed import build, match

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for dtype in (torch.float32, torch.complex64):
                atoms = torch.zeros(192, 32, dtype=dtype)
                atoms[:, 0] = 1
                atoms[1::2, 0] = 0
                atoms[1::2, 1] = 1
                x = atoms[[0, 1, 1]].mT
                # Exact ties span three groups. Count each survivor only once.
                d = SimpleNamespace(atoms=atoms, _unit=atoms, _over=torch.ones(192, 1))
                p = Three(atoms, atoms.nbytes)
                table = p.rows, p.norm, split(atoms), (0.0, 1e-5)
                for cap in (16, 63):
                    audit = {}
                    index, _, width, *_ = match(
                        f, d, table, x, cap, 2, refine=True, audit=audit
                    )
                    self.assertEqual(index.tolist(), [0, 1, 1])
                    self.assertEqual(width.tolist(), [96] * 3)
                    self.assertEqual(
                        audit,
                        dict(extra_scans=3, survivor_groups=9 if cap == 16 else 6),
                    )
                with self.assertRaises(ValueError):
                    match(f, d, table, x, 16, 2, fixed=True, refine=True)


class ScanEvidence(unittest.TestCase):
    def test_original_rows(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-rescan.jsonl"
        )
        table = {
            (r["family"], r["complex"], r["refine"]): r
            for r in map(json.loads, path.read_text().splitlines())
        }
        self.assertEqual(len(table), 20)
        for family, rows in (
            ("wide", 64),
            ("shuffled", 128),
            ("cluster", 16),
            ("random", 1),
            ("decays", None),
        ):
            for paired in (False, True):
                old = table[family, paired, False]
                new = table[family, paired, True]
                self.assertEqual(new["misses"], 0)
                self.assertEqual(new["projection_error"], 0)
                self.assertEqual(new["fallback"], 0)
                self.assertEqual(new["extra_scans"], old["fallback"])
                self.assertEqual(new["scratch_bytes"], old["scratch_bytes"])
                if old["fallback"]:
                    self.assertEqual(new["original_rows"], 256 * rows)
                    self.assertLess(new["original_rows"], old["original_rows"])
                    self.assertGreaterEqual(new["survivor_groups"], 256)
                else:
                    self.assertEqual(new["original_rows"], old["original_rows"])
                    self.assertEqual(new["survivor_groups"], 0)
