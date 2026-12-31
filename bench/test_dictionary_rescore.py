"""Stable candidate and tie handling plus checks against the #486 measurements."""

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


@unittest.skipIf(torch is None or not shutil.which("g++"), "requires CPU torch and g++")
class Score(unittest.TestCase):
    def test_ties_and_reordering(self):
        from bench.dictionary_rescore import build, choose, shortlist

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for dtype in (torch.float32, torch.complex64):
                unit = torch.eye(64, dtype=dtype).repeat(2, 1)
                x = unit[[1, 4]].mT
                if dtype.is_complex:
                    x = x * 1j
                q = unit.clone()
                q[1] = 0.8 * unit[1] + 0.6 * unit[2]
                ids, rounded, exact = shortlist(f, q, unit, x, cap=2)
                self.assertEqual(ids.tolist(), [[65, 1, 0], [4, 68, 0]])
                one, tied = choose(ids, rounded, exact, 1)
                self.assertEqual(one.tolist(), [65, 4])
                self.assertEqual(tied.tolist(), [False, True])
                self.assertEqual(choose(ids, rounded, exact, 2)[0].tolist(), [1, 4])
                with self.assertRaises(ValueError):
                    shortlist(f, q[:-1], unit[:-1], x)


class Evidence(unittest.TestCase):
    def test_recovery(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return map(
                json.loads,
                (folder / f"dictionary-{name}.jsonl").read_text().splitlines(),
            )

        def key(r):
            return r["family"], r["complex"], r["storage"]

        before = {key(r): r for r in records("half") if r["storage"] != "fp32"}
        seen = []
        for case, group in itertools.groupby(records("rescore"), key):
            seen.append(case)
            rows = list(group)
            self.assertEqual([r["k"] for r in rows], [1, 2, 4, 8, 16])
            self.assertEqual(rows[0]["misses"], before[case]["changed"])
            self.assertEqual(rows[0]["ties"], before[case]["ties"])
            misses = [r["misses"] for r in rows]
            self.assertEqual(misses, sorted(misses, reverse=True))
            for r in rows:
                self.assertEqual(r["packed_bytes"] * 2, r["original_bytes"])
                self.assertTrue(
                    0 <= r["misses"] - r["misses_after_tie_fallback"] <= r["ties"]
                )
                if not r["misses"]:
                    self.assertEqual(r["projection_rel"], 0)
        self.assertCountEqual(seen, list(before))
