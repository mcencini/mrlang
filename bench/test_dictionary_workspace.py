"""Scratch limits, canaries and archived tile comparisons."""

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


@unittest.skipIf(torch is None or not shutil.which("g++"), "requires torch and g++")
class Native(unittest.TestCase):
    def test_minimum_and_tail(self):
        from bench.dictionary_compact import FORMATS, Compact
        from bench.dictionary_workspace import apply, build, workspace

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for xdtype, storage in itertools.product(
                (torch.float32, torch.complex64), FORMATS
            ):
                rows = torch.zeros(65, 32, dtype=xdtype)
                rows[:, 0] = 2
                rows[64, 0] = 0
                rows[64, 1] = 1j if rows.is_complex() else 1.0
                d = Compact(rows, storage, 100000)
                x = rows[[0, 64, 0]].mT.contiguous()
                x[:, 2] = 0
                step = 4 * (1 + 32 * (1 + x.is_complex()))
                with self.assertRaises(MemoryError):
                    workspace(x, 65 * step - 1)
                for tile in (1, 2):
                    size, room = workspace(x, (64 + tile) * step)
                    self.assertEqual(size, tile)
                    guard = torch.full((room.numel() + 2,), -1234.0)
                    index, scale, y = apply(f, d, x, guard[1:-1])
                    self.assertEqual(guard[[0, -1]].tolist(), [-1234.0, -1234.0])
                    self.assertEqual(index.tolist(), [0, 64, 0])
                    self.assertEqual(scale.tolist(), [1, 1, 0])
                    self.assertTrue(torch.equal(y, x))
                with self.assertRaises(ValueError):
                    apply(f, d, x, room[:1])
                x[0, 2] = float("nan")
                with self.assertRaises(ValueError):
                    apply(f, d, x, room)


class Evidence(unittest.TestCase):
    def test_budget(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-workspace.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["family"], r["complex"], r["storage"], r["budget"]) for r in rows],
            itertools.product(
                ("random", "decays", "cluster"),
                (False, True),
                ("fp32", "fp16", "bf16"),
                (24576, 131072),
            ),
        )
        for r in rows:
            step = 4 * (1 + 32 * (1 + r["complex"]))
            self.assertEqual(r["workspace"], (64 + r["tile"]) * step)
            self.assertLessEqual(r["workspace"], r["budget"])
            self.assertEqual(
                r["outputs"], r["voxels"] * (4 + 33 * 4 * (1 + r["complex"]))
            )
            self.assertEqual(len(r["apply_ms"]), 3)
