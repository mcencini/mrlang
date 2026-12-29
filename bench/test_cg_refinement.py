"""Contract checks and CPU fallback witnesses for SENSE refinement."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
    from mrlang import _runtime
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs mrlang and torch")
class Native(unittest.TestCase):
    def setUp(self):
        if _runtime.solver_library("cpu") is None:
            self.skipTest("requires native CPU solver")

    def test_bad_inner(self):
        from bench.cg_refinement import solve

        b = torch.ones(8, dtype=torch.complex64)
        for factor, reason in ((100.0, "stagnation"), (float("nan"), "nonfinite")):
            x, status, trace = solve(
                lambda v: v.clone(), lambda v, factor=factor: v * factor, b, 1.0
            )
            self.assertEqual(status, reason)
            self.assertEqual([r["kind"] for r in trace], ["bf16", "fp32"])
            torch.testing.assert_close(x, b / 2)

    def test_failed_control(self):
        from bench.cg_refinement import solve

        b = torch.ones(8, dtype=torch.complex64)

        def op(v):
            return v * torch.arange(1, 9)

        x, status, trace = solve(op, op, b, 0.01, rounds=1, inner=1, limit=1)
        self.assertIsNone(x)
        self.assertEqual(status, "unverified")
        self.assertEqual(len(trace), 2)
        with self.assertRaises(ValueError):
            solve(op, op, b * 0, 0.01)

    def test_real_encoding(self):
        from bench.cg_refinement import TOL, problem, solve

        full, low, b, gram, _ = problem(254, 0.5)
        x, status, trace = solve(full, low, b, 0.1)
        self.assertEqual(status, "refined")
        self.assertGreater(trace[0]["residual"], TOL)
        v = x.flatten().cdouble()
        self.assertLess(
            float((gram @ v + 0.1 * v - b.flatten()).norm() / b.norm()), TOL
        )


class Evidence(unittest.TestCase):
    def test_paired(self):
        path = (
            Path(__file__).resolve().parents[1] / "docs/design/data/cg-refinement.jsonl"
        )
        table = {
            (r["seed"], r["rate"], r["shift"], r["mixed"]): r
            for r in map(json.loads, path.read_text().splitlines())
        }
        self.assertEqual(len(table), 24)
        for case in itertools.product((254, 255, 256), (0.5, 0.2), (0.1, 0.001)):
            base, mixed = (table[(*case, k)] for k in (False, True))
            for r in (base, mixed):
                self.assertLessEqual(r["trace"][-1]["residual"], 1e-5)
                self.assertLessEqual(r["independent_residual"], 1e-5)
                self.assertGreater(min(r["solve_ms"]), 0)
                self.assertEqual(
                    r["full_products"] + r["low_products"],
                    sum(t["products"] + 1 for t in r["trace"]),
                )
            self.assertEqual(mixed["map_bytes"], base["map_bytes"] * 3 // 2)
            if case[1:] == (0.2, 0.001):
                self.assertEqual(mixed["status"], "round limit")
                self.assertEqual(mixed["image_error"], base["image_error"])
            else:
                self.assertEqual(mixed["status"], "refined")
                self.assertLess(mixed["full_products"], base["full_products"])
