"""Smallest-fit ordering, checked fallback and archived decision verification."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class Choice(unittest.TestCase):
    def test_order_and_refusal(self):
        from bench.cg_map_choice import choose, order

        self.assertEqual(order((4, 16, 16), 4399), [])
        self.assertEqual(order((1, 3, 3), 72), [(72, "fp32")])
        self.assertEqual(
            [name for _, name in order((4, 16, 16), 8192)],
            ["int8", "int8x16", "fp16", "bf16", "fp32"],
        )
        x, history = choose(None, (4, 16, 16), 0.1, 4399, 0.01)
        self.assertIsNone(x)
        self.assertFalse(history)
        with self.assertRaises(ValueError):
            choose(None, (4, 16, 16), 0.1, 10000, float("nan"))

    def test_skip_and_stop(self):
        from bench.cg_map_choice import choose

        def fake(factory, shape, shift, cost, name, live):
            if name == "fp16":
                return None, dict(reason="overflow", products=0)
            return name, dict(bound=0.01 if name == "bf16" else None, products=1)

        with patch("bench.cg_map_choice.attempt", side_effect=fake):
            x, history = choose(None, (4, 16, 16), 0.1, 8192, 0.01)
            self.assertEqual(x, "bf16")
            self.assertEqual(len(history), 4)
            self.assertEqual(history[2]["reason"], "overflow")
            x, history = choose(None, (4, 16, 16), 0.1, 8192, 0.001)
            self.assertIsNone(x)
            self.assertEqual(len(history), 5)


class Evidence(unittest.TestCase):
    def test_minimal_admitted(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return map(
                json.loads, (folder / f"cg-map-{name}.jsonl").read_text().splitlines()
            )

        reference = {
            (r["seed"], r["rate"], r["shift"], r["storage"]): r
            for r in records("formats")
        }
        rows = list(records("choice"))
        self.assertEqual(len(rows), 96)
        for row in rows:
            key = row["seed"], row["rate"], row["shift"]
            options = []
            for name in ("int8", "int8x16", "fp16", "bf16"):
                r = reference[(*key, name)]
                bound = r["estimates"]["spatial"]
                cost = r["map_bytes"] + r["decode_bytes"]
                if (
                    cost <= row["budget"]
                    and bound is not None
                    and bound <= row["tolerance"]
                ):
                    options.append((cost, name))
            expected = (
                min(options, key=lambda pair: pair[0])[1]
                if options
                else ("fp32" if row["budget"] >= 8192 else None)
            )
            self.assertEqual(row["selected"], expected)
            self.assertEqual(
                sum(r["products"] for r in row["history"]), row["products"]
            )
            for attempt in row["history"]:
                self.assertLessEqual(attempt["bytes"], row["budget"])
            if expected:
                self.assertLessEqual(row["image_error"], row["tolerance"])
                self.assertEqual(row["history"][-1]["reason"], "accepted")
            else:
                self.assertNotIn("image_error", row)
