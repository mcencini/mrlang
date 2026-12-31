"""Exercise the process and route guards without a compiled MRLang installation."""

import json
import math
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench import schedule_cpu_routes as routes


class CpuRoutes(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("torch") and find_spec("mrlang"), "requires torch and mrlang"
    )
    def test_real_patterns_and_lattice(self):
        from mrlang import _lattice

        for pattern in ("explicit", "shifted"):
            for name, (shape, stride) in routes.CASES.items():
                with self.subTest(pattern=pattern, name=name):
                    mask = routes._mask(
                        pattern, shape, stride, partial=name.startswith("pf")
                    )
                    fold = routes._grid(_lattice, mask, shape, {})
                    self.assertEqual(fold, 2 if name == "3x2" else 2 * stride)

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_centered_reference(self):
        import torch

        g = torch.Generator().manual_seed(412)

        def values(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.complex64)

        maps, x, y = values(2, 5, 6), values(5, 6), values(2, 5, 6)
        mask = torch.rand(5, 6, generator=g).round()
        forward = routes._reference("forward", maps, mask, x)
        adjoint = routes._reference("adjoint", maps, mask, y)
        normal = routes._reference("normal", maps, mask, x)
        torch.testing.assert_close(
            (forward.conj() * y).sum(), (x.conj() * adjoint).sum()
        )
        torch.testing.assert_close(
            normal, routes._reference("adjoint", maps, mask, forward)
        )

    def test_split_fold_and_wrong_direction(self):
        class Fold:
            def __init__(self, ratio):
                self.ishape, self.oshape = (8, ratio), (8, 1)

        module = SimpleNamespace(Fold=Fold, _plainly=lambda f: getattr(f, "op", f))
        op = Mock()
        op._factors.return_value = [Fold(2), Fold(3), SimpleNamespace(op=Fold(6))]
        record = {}
        routes._check_folds(module, op, 6, record)
        self.assertEqual(record, {"folds": [2, 3], "unfolds": [6]})
        op._factors.return_value = [Fold(2), Fold(3), Fold(6)]
        with self.assertRaises(routes.Miss):
            routes._check_folds(module, op, 6, {})

    def test_shifted_source_parameters(self):
        source = Mock()
        with patch.dict("sys.modules", {"tools.patterns": source}):
            for name, fraction in (("pf48", 0.75), ("3x2", 1.0)):
                shape, stride = routes.CASES[name]
                routes._mask("shifted", shape, stride, partial=name.startswith("pf"))
                source.lattice.assert_called_with(shape, ry=2, rz=stride, pf=fraction)

    def test_transposed_grid_and_missed_fold(self):
        shape, stride = routes.CASES["pf48"]
        mask, module, record = object(), Mock(), {}
        found = SimpleNamespace(spacing=1, p=4, step=0, fold=4, short=(96, 12))
        module._on_grid.return_value = SimpleNamespace(
            found=found, axes=(2, 1), together=True
        )
        self.assertEqual(routes._grid(module, mask, shape, record), 4)
        module._on_grid.assert_called_once_with(mask, (1, 2), (8, *shape))
        self.assertEqual(record["grid"]["axes"], (2, 1))
        module._on_grid.return_value = None
        with self.assertRaises(routes.Miss):
            routes._grid(module, mask, shape, record)

    def test_isolated_workers(self):
        with (
            patch("sys.argv", ["driver", "pf48", "--threads", "2"]),
            patch.object(routes.subprocess, "run") as run,
        ):
            run.return_value.returncode = 0
            self.assertEqual(routes.main(), 0)
        self.assertEqual(run.call_count, 3)
        for request, name in zip(run.call_args_list, routes.ROUTES, strict=True):
            self.assertEqual(request.args[0][-2:], ["--route", name])
            env = request.kwargs["env"]
            self.assertEqual(env["MRLANG_WISDOM"], "0")
            self.assertEqual(env["MRLANG_JIT"], "0")
            self.assertEqual(env["OMP_NUM_THREADS"], "2")
            self.assertEqual(env["MRLANG_COMPOSED"], str(int(name == "passes")))
            self.assertEqual(env["MRLANG_LINES"] == "lines", name == "lines")

    def test_reject_silent_fallback_or_cached_selection(self):
        start = dict(fused=7, plain=2)
        ran = dict(fused=8, plain=2)
        fallback = dict(fused=7, plain=3)
        routes._check_calls("lines", start, ran)
        routes._check_calls("passes", start, start)
        routes._check_calls("passes", start, ran, counted_passes=True)
        for end in (start, fallback):
            with self.assertRaises(routes.Miss):
                routes._check_calls("passes", start, end, counted_passes=True)
        routes._check_calls("plain", start, start)
        for name, end in [
            ("lines", fallback),
            ("lines", start),
            ("lines", dict(fused=9, plain=2)),
            ("passes", ran),
            ("plain", ran),
        ]:
            with self.assertRaises(routes.Miss):
                routes._check_calls(name, start, end)

    def test_recorded_native_coverage(self):
        # The two builds are deliberately small. A missing line variant
        # only counts as a miss if its exact plain form was submitted.
        data = Path(__file__).resolve().parents[1] / "docs/design/data"
        for label in ("main", "404"):
            manifest = json.loads((data / f"cpu-{label}.json").read_text())
            groups = {}
            rows = (data / f"cpu-routes-{label}.jsonl").read_text().splitlines()
            self.assertTrue(rows)
            for row in map(json.loads, rows):
                key = tuple(
                    row[k]
                    for k in (
                        "case",
                        "operator",
                        "pattern",
                        "threads",
                        "repeat",
                        "fft_library",
                        "core_cache_kib_override",
                    )
                )
                group = groups.setdefault(key, {})
                route = row["route"]
                self.assertNotIn(route, group)
                group[route] = row
                self.assertEqual(row["cpu_level"], manifest["cpu"])
                self.assertEqual(row["torch_version"], manifest["torch"])
                self.assertTrue(row["threads_attached"])
                fold = row.get("grid", {}).get("fold", 1)
                self.assertEqual(math.prod(row["folds"]), fold)
                self.assertEqual(math.prod(row["unfolds"]), fold)
                if row["case"] == "3x2":
                    self.assertTrue(row["effective"])
                    self.assertEqual(fold, 2)
                if row["status"] == "coverage_miss":
                    self.assertEqual(route, "lines")
                    self.assertNotIn("samples_ms", row)
                    continue
                self.assertEqual(row["status"], "verified")
                self.assertLessEqual(row["relative_error"], 1e-4)
                self.assertEqual(len(row["samples_ms"]), row["repeat"])
                self.assertTrue(all(0 < t < math.inf for t in row["samples_ms"]))
                if route == "passes":
                    self.assertGreater(row["passes"], 0)
                else:
                    self.assertIn(row["symbol"], manifest[route])
            for group in groups.values():
                self.assertIn("passes", group)
                if "lines" in group:
                    symbol = group["plain"]["symbol"]
                    self.assertEqual(
                        group["lines"]["status"] == "verified",
                        symbol in manifest["lines"],
                    )
