"""Numerical envelope and refusal checks for the CPU map budget study."""

import itertools
import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class Bounds(unittest.TestCase):
    def test_exact_and_overflow(self):
        from bench.cg_map_budget import envelope, estimate

        maps = torch.ones(3, 5, 4, dtype=torch.complex64)
        meta = envelope(maps, torch.view_as_real(maps).bfloat16())
        self.assertEqual(meta[-1], 0.0)
        x = maps[0]
        self.assertEqual(estimate(meta, x, x, maps, x), (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            estimate(meta, x, 0 * x, maps, x)
        with self.assertRaises(ValueError):
            estimate(meta, x, x, maps, x * float("nan"))
        maps[1, 2, 2] = torch.finfo(torch.float32).max
        with self.assertRaises(ValueError):
            envelope(maps, torch.view_as_real(maps).bfloat16())

    def test_independent_operator(self):
        from bench.cg_map_budget import envelope, estimate

        gen = torch.Generator().manual_seed(7)
        for n in (5, 8):
            maps = torch.randn(3, n, n, generator=gen, dtype=torch.complex64)
            packed = torch.view_as_real(maps).bfloat16()
            q = torch.view_as_complex(packed.float()).cdouble()
            a = maps.cdouble()
            meta = envelope(maps, packed)
            self.assertTrue((meta[0].double() * meta[1] >= (a - q).norm(dim=0)).all())
            mask = torch.rand(n, n, generator=gen) > 0.4
            x, b = torch.randn(2, n, n, dtype=torch.complex128, generator=gen)

            def forward(m, x=x, mask=mask):
                return torch.fft.fft2(m * x, norm="ortho") * mask

            def residual(m, x=x, b=b, forward=forward):
                y = torch.fft.ifft2(forward(m), norm="ortho")
                return b - (m.conj() * y).sum(0) - 0.1 * x

            _, coarse, local = estimate(meta, x, b, forward(q), residual(q))
            self.assertLessEqual(float(residual(a).norm() / b.norm()), local)
            self.assertLessEqual(local, coarse + 1e-12)


class Evidence(unittest.TestCase):
    def test_storage_and_decisions(self):
        path = (
            Path(__file__).resolve().parents[1] / "docs/design/data/cg-map-budget.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            ((r["seed"], r["rate"], r["shift"]) for r in rows),
            itertools.product(range(254, 260), (0.2, 0.5), (0.1, 0.001)),
        )
        for r in rows:
            self.assertEqual(r["map_bytes"], r["original_bytes"] // 2 + 256 + 32)
            self.assertLessEqual(r["rounded_residual"], 1e-5)
            self.assertGreater(r["actual"], 1e-5)
            self.assertLessEqual(
                r["actual"], min(r["global_estimate"], r["local_estimate"])
            )
        self.assertEqual(sum(r["local_estimate"] <= 0.01 for r in rows), 18)
        self.assertEqual(sum(r["global_estimate"] <= 0.01 for r in rows), 3)
        self.assertTrue(
            any(r["local_estimate"] <= 0.02 and r["image_error"] > 0.1 for r in rows)
        )


@unittest.skipIf(torch is None, "needs mrlang and torch")
class MapBudget(unittest.TestCase):
    def test_release(self):
        from bench.cg_map_budget import prepare

        try:
            from mrlang import _runtime
        except ImportError:
            self.skipTest("requires mrlang")
        if _runtime.solver_library("cpu") is None:
            self.skipTest("requires native CPU solver")
        with self.assertRaises(MemoryError):
            prepare(254, 0.5, 4383)
        op, b, _, payload, source = prepare(254, 0.5, 4384)
        self.assertTrue(source.expired())
        self.assertEqual(payload, 4384)
        self.assertTrue(torch.isfinite(op(b)).all())
