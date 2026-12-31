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

    def test_large_ordinary_encoding_releases_source(self):
        try:
            import mrlang as mr
        except ImportError:
            self.skipTest("requires mrlang")
        from torch.multiprocessing.reductions import StorageWeakRef

        from bench.cg_refinement import inputs

        maps, mask, _ = inputs(254, 0.5, n=64)
        source = StorageWeakRef(maps.untyped_storage())
        op = mr.Sense(maps, mask=mask, storage=torch.bfloat16)
        del maps
        self.assertTrue(source.expired())
        self.assertEqual(op.ishape, (64, 64))


@unittest.skipIf(torch is None, "requires torch")
class ImageBound(unittest.TestCase):
    def test_diagonal_and_refusal(self):
        from bench.cg_map_budget import envelope, estimate, image_estimates

        a = torch.tensor(
            [[[1.001, 2.003], [0.002, 0.008]], [[0.101, 0.203], [0.009, 0.013]]],
            dtype=torch.complex64,
        )
        stored = torch.view_as_real(a).bfloat16()
        q = torch.view_as_complex(stored.float()).cdouble()
        meta = envelope(a, stored)
        b = torch.ones((2, 2), dtype=torch.complex128)
        for shift in (0.001, 0.1, 1.0):
            x = b / (q.abs().square().sum(0) + shift)
            ref = b / (a.cdouble().abs().square().sum(0) + shift)
            dims = (-2, -1)
            qx = torch.fft.fftshift(
                torch.fft.fft2(torch.fft.ifftshift(q * x, dim=dims), norm="ortho"),
                dim=dims,
            )
            r = b - (q.abs().square().sum(0) + shift) * x
            local = estimate(meta, x, b, qx, r)[2]
            results = image_estimates(meta, x, b, qx, r, shift, local)
            self.assertIsNotNone(results["spatial"])
            for bound in results.values():
                if bound is not None:
                    self.assertLessEqual(float((x - ref).norm() / ref.norm()), bound)
        self.assertTrue(
            all(
                v is None
                for v in image_estimates(meta, 0 * x, b, 0 * qx, b, 1.0, 1.0).values()
            )
        )
        with self.assertRaises(ValueError):
            image_estimates(meta, x, b, qx, r, 0.0, local)


class ImageEvidence(unittest.TestCase):
    def test_budgets(self):
        path = Path(__file__).resolve().parents[1] / "docs/design/data/cg-image.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(len(rows), 24)
        for row in rows:
            self.assertEqual(row["map_bytes"], 4384)
            for estimate in row["estimates"].values():
                if estimate is not None:
                    self.assertLessEqual(row["image_error"], estimate)

        def admitted(name, budget):
            return sum(
                r["estimates"][name] is not None and r["estimates"][name] <= budget
                for r in rows
            )

        self.assertEqual(admitted("residual_only", 0.02), 0)
        self.assertEqual(admitted("energy", 0.02), 10)
        self.assertEqual(admitted("spatial", 0.02), 12)
        self.assertEqual(admitted("spatial", 0.01), 6)
