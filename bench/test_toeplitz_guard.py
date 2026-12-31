"""Small analytic checks and offline verification of the #254 guard experiment."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Guard(unittest.TestCase):
    def test_strict_gate_and_denominator(self):
        from bench.toeplitz_guard import contraction, relative_bound

        self.assertTrue(contraction(1, 0.499))
        self.assertFalse(contraction(1, 0.5))
        self.assertFalse(contraction(0, 0))
        self.assertFalse(contraction(1, float("nan")))
        self.assertIsNone(relative_bound(1, 1, 1))
        self.assertIsNone(relative_bound(0, 0, 1))
        # H=2I, x*=0.75, x=1. The reverse triangle inequality is tight.
        self.assertAlmostEqual(relative_bound(0.5, 2, 1), 1 / 3)

    def test_off_diagonal_counted_and_refusal(self):
        from bench.toeplitz_guard import grid_bound
        from bench.toeplitz_int8 import N

        w = torch.zeros(10, 2 * N, 2 * N)
        q = w.clone()
        q[1] = 0.5
        q[2] = 0.75
        self.assertEqual(grid_bound(w, q), 1.25)
        with self.assertRaises(ValueError):
            grid_bound(w, q * float("nan"))

    def test_correction_cap_and_failed_fallback(self):
        from bench.toeplitz_guard import guarded
        from bench.toeplitz_int8 import RANK, SIZE, N

        full = torch.zeros(RANK, RANK, 2 * N, 2 * N, dtype=torch.complex128)
        b = torch.ones(SIZE, dtype=full.dtype)
        # Simulate no progress while the solver reports completing its steps.
        with patch("bench.toeplitz_guard.solve", return_value=(b * 0, 40, "limit")):
            result = guarded(full, full.cfloat(), 1, b, 1, 0, b)
        self.assertEqual(result["outcome"], "unverified")
        self.assertEqual(
            [item["kind"] for item in result["history"]],
            ["candidate"] * 3 + ["reference"] * 3,
        )


class Evidence(unittest.TestCase):
    def test_all_steps_and_bounds(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/toeplitz-guard.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            [(r["samples"], r["seed"], r["shift"]) for r in rows],
            [(n, s, t) for n in (80, 20) for s in range(254, 257) for t in (0.01, 0.1)],
        )
        for row in rows:
            self.assertAlmostEqual(row["alpha"], row["shift"] - row["discrepancy"])
            self.assertGreaterEqual(row["reference_min"], row["alpha"])
            self.assertEqual(row["tolerance"], 1e-3)
            self.assertEqual(
                [v["format"] for v in row["results"]],
                ["fp32", "bf16", "fp16", "int8_256", "int8_64", "int8_16"],
            )
            for candidate in row["results"]:
                self.assertLessEqual(candidate["spectral"], candidate["grid_bound"])
                allowed = candidate["grid_bound"] < row["alpha"] / 2
                history = candidate["history"]
                self.assertLessEqual(len(history), 1 + row["corrections"])
                self.assertEqual(
                    candidate["outcome"], "accepted" if allowed else "fallback"
                )
                for step in history:
                    self.assertEqual(
                        step["kind"], "candidate" if allowed else "reference"
                    )
                    if step["bound"] is not None:
                        self.assertLessEqual(step["image_error"], step["bound"])
                self.assertLessEqual(history[-1]["bound"], row["tolerance"])
                if not allowed:
                    self.assertEqual(
                        [s["image_error"] for s in history],
                        [s["image_error"] for s in row["results"][0]["history"]],
                    )
