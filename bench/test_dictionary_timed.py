"""Packed decode, strict stopping, fallback and timed replay checks for #254."""

import itertools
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
    def test_partial_batch_and_fallback(self):
        from bench.dictionary_rescore import split
        from bench.dictionary_timed import build, match

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for paired, storage in itertools.product(
                (False, True), (torch.float16, torch.bfloat16)
            ):
                rows = torch.eye(32).repeat(2, 1)
                # One unique winner, two equal winners and an unresolved 32-way tie.
                rows[32:] = rows[1].clone()
                rows[32] = rows[2].clone()
                if paired:
                    rows = rows.cfloat() * 1j
                x = rows[[0, 2, 1]].mT

                def fallback(y, x=x):
                    self.assertTrue(torch.equal(y, x[:, 2:]))
                    return SimpleNamespace(index=torch.tensor([1], dtype=torch.int32))

                d = SimpleNamespace(
                    atoms=rows, _unit=rows, _over=torch.ones(64, 1), match=fallback
                )
                unit = split(rows)
                table = (
                    unit.T[None].contiguous().to(storage),
                    torch.ones(64, dtype=torch.double),
                    unit,
                    (0.0, 1e-5),
                )
                index, scale, width, *_ = match(f, d, table, x, 16, 2)
                self.assertEqual(index.tolist(), [0, 2, 1])
                self.assertEqual(width.tolist(), [1, 2, 0])
                self.assertTrue(torch.equal(scale, torch.ones_like(scale)))


class Evidence(unittest.TestCase):
    def test_stops(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return map(
                json.loads,
                (folder / f"dictionary-{name}.jsonl").read_text().splitlines(),
            )

        def key(r):
            return r["family"], r["complex"], r["storage"], r["cap"]

        expected = {key(r): r for r in records("adaptive") if r["cap"] != 32}
        seen = []
        for r in records("timed"):
            case = key(r)
            seen.append((case, r["batch"]))
            for field in ("accepted", "fallback"):
                self.assertEqual(r[field], expected[case][field])
            for field in ("full_ms", "grouped_ms", "adaptive_ms", "fallback_ms"):
                self.assertEqual(len(r[field]), 5)
                self.assertGreater(min(r[field]), 0)
            self.assertEqual(r["packed_bytes"] * 2, r["unit_bytes"])
            self.assertEqual(r["norm_bytes"], 8 * expected[case]["atoms"])
        self.assertCountEqual(
            seen,
            [(k, b) for k in expected for b in ((256, 32) if k[-1] == 63 else (256,))],
        )
