"""Per-RHS fallback and reproducible map-reuse checks."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Group(unittest.TestCase):
    def test_partial_group_and_retry(self):
        from bench.cg_map_batch import dispatch

        def group(seed, rate, shift, data, live):
            return [(y if y != 1 else None, dict(products=3)) for y in data]

        mr = SimpleNamespace(Sense=lambda *args, **kwargs: object())
        with (
            patch.dict(sys.modules, {"mrlang": mr}),
            patch("bench.cg_map_batch.compact_group", side_effect=group),
            patch(
                "bench.cg_map_batch.full_solve", return_value=(11, dict(products=5))
            ) as full,
        ):
            out, count = dispatch(254, 0.2, 0.01, [0, 1, 2], 2)
            self.assertEqual(count, 2)
            self.assertEqual([x for x, _ in out], [0, 11, 2])
            self.assertEqual([t["products"] for _, t in out], [3, 8, 3])
            self.assertEqual(full.call_count, 1)
            with self.assertRaises(ValueError):
                dispatch(254, 0.2, 0.01, [], 3)


class Evidence(unittest.TestCase):
    def test_identical_reuse(self):
        file = (
            Path(__file__).resolve().parents[1] / "docs/design/data/cg-map-batch.jsonl"
        )
        rows = list(map(json.loads, file.read_text().splitlines()))
        self.assertEqual(len(rows), 144)
        for i in range(0, len(rows), 4):
            group = rows[i : i + 4]
            self.assertEqual(
                len({(r["seed"], r["rate"], r["shift"]) for r in group}), 1
            )
            by_width = {r["width"]: r for r in group}
            self.assertEqual(set(by_width), {0, 1, 2, 4})
            self.assertEqual(by_width[0]["packs"], 0)
            for width, row in by_width.items():
                self.assertEqual(len(row["results"]), 4)
                for trial in row["results"]:
                    self.assertLessEqual(trial["error"], trial["bound"])
                    self.assertLessEqual(trial["bound"], 0.001)
                if width:
                    self.assertEqual(row["results"], by_width[1]["results"])
                    self.assertEqual(
                        row["packs"], 4 // width if by_width[1]["packs"] == 4 else 1
                    )
