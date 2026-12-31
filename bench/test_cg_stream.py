"""One-coil replay, release and integrity checks."""

import io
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
class Replay(unittest.TestCase):
    def test_exact_budget_and_integrity(self):
        from bench.cg_refinement import inputs
        from bench.cg_stream import StreamNormal

        maps, mask, _ = inputs(254, 0.5, n=7)
        file = io.BytesIO()
        with self.assertRaises(MemoryError):
            StreamNormal(file, maps, mask, maps[0].nbytes - 1)
        self.assertEqual(file.tell(), 0)
        normal = StreamNormal(file, maps, mask, maps[0].nbytes)
        x = maps[1].clone()
        dims = (-2, -1)

        def transform(f, v):
            return torch.fft.fftshift(
                f(torch.fft.ifftshift(v, dim=dims), norm="ortho"), dim=dims
            )

        y = transform(torch.fft.fft2, maps * x)
        ref = (maps.conj() * transform(torch.fft.ifft2, y * mask)).sum(0)
        for _ in range(2):
            torch.testing.assert_close(normal(x), ref)
        self.assertEqual(normal.read_bytes, 2 * maps.nbytes)
        file.truncate(maps.nbytes - 1)
        with self.assertRaises(EOFError):
            normal(x)
        file.seek(0)
        file.write(b"bad")
        with self.assertRaisesRegex(ValueError, "checksum"):
            normal(x)

    def test_release(self):
        from bench.cg_stream import prepare

        if _runtime.solver_library("cpu") is None:
            self.skipTest("requires CPU runtime")
        with self.assertRaises(MemoryError):
            prepare(254, 0.5, io.BytesIO(), 6143)
        normal, low, b, size, source = prepare(254, 0.5, io.BytesIO(), 6144)
        self.assertTrue(source.expired())
        self.assertEqual(size + normal.coil.untyped_storage().nbytes(), 6144)
        self.assertTrue(torch.isfinite(low(b)).all())


class Evidence(unittest.TestCase):
    def test_archive(self):
        path = Path(__file__).resolve().parents[1] / "docs/design/data/cg-stream.jsonl"
        table = {
            (r["seed"], r["rate"], r["shift"], r["kind"]): r
            for r in map(json.loads, path.read_text().splitlines())
        }
        self.assertEqual(len(table), 24)
        for case in itertools.product(range(254, 257), (0.2, 0.5), (0.1, 0.001)):
            stream = table[(*case, "stream")]
            resident = table[(*case, "resident")]
            self.assertEqual(stream["map_bytes"] * 2, resident["map_bytes"])
            self.assertEqual(
                stream["read_bytes"], stream["file_bytes"] * stream["full_products"]
            )
            self.assertEqual(stream["status"], resident["status"])
            self.assertEqual(resident["read_bytes"], 0)
            for record in (stream, resident):
                self.assertLessEqual(record["independent_residual"], 1e-5)
                self.assertGreater(min(record["solve_ms"]), 0)
