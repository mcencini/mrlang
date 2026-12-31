"""Budgeted dictionary construction from non-seekable input."""

import io
import itertools
import json
import unittest
from pathlib import Path

try:
    import numpy  # noqa: F401
    import torch
except ImportError:
    torch = None


class ShortReads:
    def __init__(self, data):
        self.data = io.BytesIO(data)
        self.requested = 0

    def readinto(self, view):
        self.requested = max(self.requested, len(view))
        return self.data.readinto(view[:37])


@unittest.skipIf(torch is None, "requires CPU torch and numpy")
class Streaming(unittest.TestCase):
    def test_padding_and_short_reads(self):
        from bench.dictionary_compact import FORMATS, Compact
        from bench.dictionary_stream import pack

        for kind, name in itertools.product((torch.float32, torch.complex64), FORMATS):
            atoms = torch.randn(
                67, 32, dtype=kind, generator=torch.Generator().manual_seed(7)
            )
            limit = 32 * kind.itemsize * 3 * 5 + 8
            source = ShortReads(atoms.numpy().tobytes() + b"next")
            expected = Compact(atoms, name, 65536)
            got = pack(source, len(atoms), kind, name, 65536, limit)
            self.assertTrue(torch.equal(got.rows, expected.rows))
            self.assertTrue(torch.equal(got.norm, expected.norm))
            self.assertEqual(source.requested, 32 * kind.itemsize * 5)
            self.assertEqual(source.data.read(), b"next")

    def test_budget_and_bad_stream(self):
        from bench.dictionary_stream import pack

        data = torch.ones(1, 32).numpy().tobytes()
        table = 64 * (32 * 2 + 8)
        scratch = 32 * 4 * 3 + 8
        source = io.BytesIO(data)
        for t, s in ((table - 1, scratch), (table, scratch - 1)):
            with self.assertRaises(MemoryError):
                pack(source, 1, torch.float32, "fp16", t, s)
            self.assertEqual(source.tell(), 0)
        pack(source, 1, torch.float32, "fp16", table, scratch)
        with self.assertRaises(EOFError):
            pack(io.BytesIO(data[:-1]), 1, torch.float32, "fp16", table, scratch)
        for value in (0.0, float("nan"), 1e5, 1e-10):
            stream = io.BytesIO(torch.full((1, 32), value).numpy().tobytes())
            with self.assertRaises(ValueError):
                pack(stream, 1, torch.float32, "fp16", table, scratch)


class Evidence(unittest.TestCase):
    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-stream.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["family"], r["complex"], r["storage"], r["limit"]) for r in rows],
            itertools.product(
                ("random", "decays", "cluster"),
                (False, True),
                ("fp32", "fp16", "bf16"),
                (8192, 65536),
            ),
        )
        for r in rows:
            c = 32 * (1 + r["complex"])
            self.assertEqual(r["source_bytes"], 16384 * c * 4)
            self.assertEqual(
                r["table_bytes"], 16384 * (c * (4 if r["storage"] == "fp32" else 2) + 8)
            )
            self.assertEqual(r["scratch_bytes"], r["block"] * c * 12 + 8)
            self.assertLessEqual(r["scratch_bytes"], r["limit"])
