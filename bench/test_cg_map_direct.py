"""Preference never bypasses byte or image checks."""

import json
import unittest
from pathlib import Path
from statistics import median
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Preference(unittest.TestCase):
    def test_prediction(self):
        from bench.cg_map_direct import predict

        self.assertEqual(predict(4, 0.1, 0.01), "fp16")
        self.assertEqual(predict(4, 0.001, 0.01), "byte16x16")
        self.assertEqual(predict(4, 0.1, 0.001), "byte16x16")
        self.assertEqual(predict(4, 1, 0.001), "fp16")

    def test_refusal_then_fallback(self):
        from bench.cg_map_choice import choose

        def fake(factory, shape, shift, cost, name, live, **kwargs):
            return name, dict(bound=0.005 if name == "int8" else 0.02, products=1)

        with patch("bench.cg_map_choice.attempt", side_effect=fake):
            for cap, expected in [(4516, ["byte16x16", "int8"]), (4515, ["int8"])]:
                x, history = choose(
                    None,
                    (4, 16, 16),
                    0.1,
                    cap,
                    0.01,
                    reuse=True,
                    extra=("byte16x16",),
                    preferred="byte16x16",
                )
                self.assertEqual(x, "int8")
                self.assertEqual([r["storage"] for r in history], expected)


class Replay(unittest.TestCase):
    def test_matched_budgets(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return list(
                map(
                    json.loads,
                    (folder / f"cg-map-{name}.jsonl").read_text().splitlines(),
                )
            )

        rows = records("direct")
        self.assertEqual(len(rows), 72)
        for old, smallest, block, estimate in zip(
            records("byte")[1::2], rows[::3], rows[1::3], rows[2::3], strict=True
        ):
            for key in ("selected", "image_error", "products"):
                self.assertEqual(smallest[key], old[key])
            for row in (smallest, block, estimate):
                for key in ("seed", "rate", "shift", "budget", "tolerance"):
                    self.assertEqual(old[key], row[key])
                self.assertEqual(len(row["times"]), 3)
                self.assertEqual(median(row["times"]), row["median_ms"])
                last = row["history"][-1]
                self.assertLessEqual(last["bytes"], row["budget"])
                self.assertLessEqual(row["image_error"], last["bound"])
                self.assertLessEqual(last["bound"], row["tolerance"])
            self.assertEqual(block["selected"], "byte16x16")
            self.assertEqual(len(estimate["history"]), 1)
