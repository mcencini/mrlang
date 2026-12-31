"""Offline checks for overlapping pass intervals and archived CPU evidence."""

import json
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from bench.schedule_fold_trace import read, union_ns


class FoldTrace(unittest.TestCase):
    def test_fold_and_line_can_overlap(self):
        rows = [
            [3, 1, 64, 3, 1, 6, 40, 100, 0],
            [0, 16, 64, 2, 1, 1056, 10, 70, 0],
            [1, 16, 64, 2, 1, 1056, 20, 50, 0],
        ]
        lib = SimpleNamespace(
            fold_trace_count=lambda: len(rows), fold_trace_entry=rows.__getitem__
        )
        trace = read(lib)
        self.assertEqual(trace["fold_union_ns"], 60)
        self.assertEqual(trace["other_pass_union_ns"], 60)
        self.assertEqual(union_ns(trace["calls"] + trace["other_passes"]), 90)
        self.assertEqual(trace["other_passes"][0]["index"], 3)
        self.assertEqual(trace["other_passes"][0]["length"], 64)
        self.assertEqual(trace["calls"][0]["row"], 16)
        with self.assertRaises(RuntimeError):
            read(SimpleNamespace(fold_trace_count=lambda: 4097))
        del rows[1:]
        with self.assertRaises(RuntimeError):
            read(lib)

    def test_split_normal_archive(self):
        path = Path(__file__).resolve().parents[1] / "docs/design/data/cpu-split.jsonl"
        cases = set()
        for row in map(json.loads, path.read_text().splitlines()):
            n = row["threads"]
            cases.add((row["pattern"], n))
            self.assertTrue(row["diagnostic_only"])
            self.assertEqual(row["status"], "verified")
            self.assertLess(row["relative_error"], 1e-4)
            self.assertEqual(row["grid"]["fold"], 6)
            self.assertEqual(row["acquired"], 1408)
            split = row["pattern"] == "shifted"
            self.assertEqual(row["folds"], [3, 2] if split else [6])
            self.assertEqual(row["unfolds"], [2, 3] if split else [6])
            for trace, ms in zip(row["traces"], row["samples_ms"], strict=True):
                calls, stages = trace["calls"], trace["other_passes"]
                self.assertEqual(union_ns(calls), trace["fold_union_ns"])
                self.assertEqual(union_ns(stages), trace["other_pass_union_ns"])
                self.assertLessEqual(union_ns(calls + stages), round(1e6 * ms))
                if split:
                    width = 32 if n == 1 else 16
                    repeats = 8 * 128 // width
                    self.assertEqual({c["row"] for c in calls}, {width})
                    self.assertEqual(
                        Counter(c["direction"] for c in calls),
                        dict(fall=repeats, rise=repeats, both=repeats),
                    )
                    self.assertEqual(
                        Counter((s["kind"], s["index"], s["length"]) for s in stages),
                        {("line", 1, 64): repeats, ("line", 3, 64): repeats},
                    )
                else:
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["direction"], "both")
                    self.assertEqual(calls[0]["items"], 8)
                    self.assertEqual(stages, [])
        self.assertEqual(
            cases, {(p, n) for p in ("explicit", "shifted") for n in (1, 4)}
        )

    def test_split_scratch_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/cpu-split-clear.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([r["threads"] for r in rows], [1, 4])
        for row in rows:
            self.assertTrue(row["diagnostic_only"])
            self.assertEqual(row["folds"], [3, 2])
            self.assertEqual(row["unfolds"], [2, 3])
            checks = row["checks"]
            self.assertEqual(checks["full"], checks["active"])
            full = checks["full"]
            self.assertLess(full["relative_error"], 1e-4)
            self.assertEqual(full["runs"], 135168 if row["threads"] == 1 else 270336)
            self.assertEqual(full["with_weights"], full["runs"])
            self.assertEqual(full["full_bytes"], 4096 * full["runs"])
            self.assertEqual(full["active_bytes"], 66 * 1024**2)
            for mode in ("full", "active"):
                samples = row["samples_ms"][mode]
                self.assertEqual(len(samples), 11)
                self.assertGreater(min(samples), 0)
