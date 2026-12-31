"""Partial batches and backpressure on compact CPU query streams."""

import io
import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from bench.test_dictionary_stream import ShortReads, torch


class ShortWrites(io.BytesIO):
    def write(self, view):
        return super().write(view[:7])


@unittest.skipIf(
    torch is None or not shutil.which("g++"), "requires numpy, torch and g++"
)
class Queries(unittest.TestCase):
    def test_partial_transfers(self):
        from bench.dictionary_compact import FORMATS, Compact
        from bench.dictionary_queries import build, stream

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            for kind, storage in itertools.product(
                (torch.float32, torch.complex64), FORMATS
            ):
                atoms = torch.zeros(65, 32, dtype=kind)
                atoms[:, 0] = 2
                atoms[-1, 0] = 0
                atoms[-1, 3] = 1j if kind.is_complex else 1
                d = Compact(atoms, storage, 65536)
                queries = atoms[[0, 64, 0]]
                queries[1] *= 3j if kind.is_complex else -3
                queries[2].zero_()
                source = ShortReads(queries.numpy().tobytes() + b"next")
                sinks = [ShortWrites() for _ in range(3)]
                step = 4 * (1 + 32 * (1 + kind.is_complex))
                per = step + 4 + 33 * kind.itemsize
                with self.assertRaises(MemoryError):
                    stream(f, d, source, sinks, 3, 64 * step + per - 1)
                self.assertEqual(source.requested, 0)
                budget = 64 * step + 2 * per
                self.assertEqual(stream(f, d, source, sinks, 3, budget), (2, budget))
                self.assertEqual(source.requested, 2 * 32 * kind.itemsize)
                self.assertEqual(source.data.read(), b"next")
                for sink, expected in zip(
                    sinks,
                    (
                        torch.tensor([0, 64, 0], dtype=torch.int32),
                        torch.tensor([1, 3j if kind.is_complex else -3, 0], dtype=kind),
                        queries,
                    ),
                    strict=True,
                ):
                    self.assertTrue(
                        torch.equal(
                            torch.frombuffer(
                                sink.getbuffer(), dtype=expected.dtype
                            ).reshape_as(expected),
                            expected,
                        )
                    )

    def test_failure(self):
        from bench.dictionary_compact import Compact
        from bench.dictionary_queries import build, stream

        class Stalled:
            def write(self, view):
                return 0

        with tempfile.TemporaryDirectory() as folder:
            f = build(folder)
            d = Compact(torch.ones(64, 32), "fp16", 65536)
            sinks = (Stalled(), io.BytesIO(), io.BytesIO())
            for data, error in (
                (bytes(127), EOFError),
                (torch.full((32,), float("nan")).numpy().tobytes(), ValueError),
                (bytes(128), OSError),
            ):
                with self.assertRaises(error):
                    stream(f, d, ShortReads(data), sinks, 1, 65536)


class Evidence(unittest.TestCase):
    def test_budget(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-queries.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["family"], r["complex"], r["storage"], r["budget"]) for r in rows],
            itertools.product(
                ("random", "decays", "cluster"),
                (False, True),
                ("fp32", "fp16", "bf16"),
                (65536, 262144),
            ),
        )
        for r in rows:
            size = 8 if r["complex"] else 4
            self.assertEqual(
                r["used"],
                (r["batch"] + 64) * (32 * size + 4) + r["batch"] * (33 * size + 4),
            )
            self.assertLessEqual(r["used"], r["budget"])
            self.assertEqual(r["input_bytes"], r["voxels"] * 32 * size)
            self.assertEqual(r["output_bytes"], r["voxels"] * (33 * size + 4))
            self.assertEqual(r["label_max"], 0)
            self.assertLessEqual(max(r["scale_max"], r["projection_max"]), 4e-6)
