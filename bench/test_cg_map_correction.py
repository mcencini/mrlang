"""Fresh residual gates and the strict image budget fallback."""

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
class Correction(unittest.TestCase):
    def test_defect_and_failure(self):
        from bench.cg_map_correction import solve

        class Identity:
            def __call__(self, x):
                return x

            N = __call__
            H = __call__

        rhs = torch.ones(3, dtype=torch.complex64)

        def cg(normal, b, **kw):
            normal(b)
            return b / 4 if kw["tol"] == 2.5e-6 else b / 2

        with patch.dict(sys.modules, {"mrlang": SimpleNamespace(cg=cg)}):
            x, trace = solve(Identity(), rhs, 1, 0.01)
            self.assertTrue(torch.equal(x, rhs / 2))
            self.assertEqual(len(trace), 2)
            self.assertEqual(trace[-1]["products"], 4)
            self.assertEqual(trace[-1]["bound"], 0.0)
            self.assertAlmostEqual(trace[-1]["tol"], 0.25 * 0.01 / 1.01)
            self.assertIsNone(solve(Identity(), rhs, 1, 0.01, retries=0)[0])
            with self.assertRaises(ValueError):
                solve(Identity(), rhs, 1, 0.01, retries=3)

        def stalled(normal, b, **kw):
            return b / 100

        with patch.dict(sys.modules, {"mrlang": SimpleNamespace(cg=stalled)}):
            x, trace = solve(Identity(), rhs, 1, 0.01)
            self.assertIsNone(x)
            self.assertEqual(len(trace), 3)


class Evidence(unittest.TestCase):
    def test_recovered_refusals(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return list(
                map(
                    json.loads,
                    (folder / f"cg-map-{name}.jsonl").read_text().splitlines(),
                )
            )

        rows = records("correction")
        self.assertEqual(len(rows), 144)
        self.assertEqual(sum(r["needs_fallback"] for r in rows), 59)
        self.assertEqual(sum(len(r["trace"]) > 1 for r in rows), 18)
        for previous, row in zip(records("sweep"), rows, strict=True):
            for key in ("seed", "rate", "shift"):
                self.assertEqual(previous[key], row[key])
            baseline = next(t for t in previous["trials"] if t["storage"] == "fp32")
            trace = row["trace"]
            for key in ("bound", "products"):
                self.assertEqual(baseline[key], trace[0][key])
            self.assertEqual(row["needs_fallback"], row["first"]["selected"] is None)
            self.assertEqual(len(trace), 1 + int(baseline["bound"] > 0.001))
            if len(trace) > 1:
                self.assertTrue(row["needs_fallback"])
                self.assertGreater(trace[1]["products"], trace[0]["products"])
            for trial, error in (
                (trace[-1], row["error"]),
                (row["tight"], row["tight_error"]),
            ):
                self.assertLessEqual(error, trial["bound"])
                self.assertLessEqual(trial["bound"], 0.001)
