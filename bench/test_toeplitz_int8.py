"""Offline checks for #254. Only regenerating the measurements needs mrlang."""

import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class NumericChecks(unittest.TestCase):
    def test_scale_and_boundaries(self):
        from bench.toeplitz_int8 import quantize

        weights = torch.tensor([[0.0, 0.0, 127.0, -1.5], [1.0, -1.0, -254.0, 3.0]])
        got, payload, metadata = quantize(weights, 2)
        torch.testing.assert_close(
            got, torch.tensor([[0.0, 0.0, 127.0, -2.0], [1.0, -1.0, -254.0, 4.0]])
        )
        self.assertEqual((payload, metadata), (8, 16))
        with self.assertRaises(ValueError):
            quantize(weights, 3)
        with self.assertRaises(ValueError):
            quantize(weights * float("inf"), 2)

    def test_triangle_and_crop(self):
        from bench.toeplitz_int8 import RANK, SIZE, N, apply, cg, expand

        # Constant frequency blocks are pointwise coefficient mixes.
        mix = torch.tensor(
            [
                [1.0, 2.0, 4.0, 7.0],
                [2.0, 3.0, 5.0, 8.0],
                [4.0, 5.0, 6.0, 9.0],
                [7.0, 8.0, 9.0, 10.0],
            ],
            dtype=torch.complex64,
        )
        weights = torch.arange(1.0, 11.0)[:, None, None].expand(-1, 2 * N, 2 * N)
        x = torch.arange(SIZE).cfloat() / SIZE
        got = apply(expand(weights).cfloat(), x)
        torch.testing.assert_close(got, (mix @ x.reshape(RANK, -1)).flatten())
        self.assertEqual(cg(lambda z: -z, x)[1:], (0, "nonpositive"))
        self.assertEqual(cg(lambda z: z, x)[1:], (1, "zero"))


class Evidence(unittest.TestCase):
    def test_archived_cases(self):
        path = (
            Path(__file__).resolve().parents[1] / "docs/design/data/toeplitz-int8.jsonl"
        )
        records = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            [(r["samples"], r["seed"]) for r in records],
            [(n, s) for n in (80, 20) for s in range(254, 257)],
        )
        for record in records:
            rows = record["rows"]
            self.assertEqual(
                [r["format"] for r in rows],
                ["fp32", "bf16", "fp16", "int8_256", "int8_64", "int8_16"],
            )
            self.assertEqual(
                [r["payload_bytes"] + r["scale_bytes"] for r in rows],
                [10240, 5120, 5120, 2600, 2720, 3200],
            )
            self.assertLess(rows[0]["direct_error"], 1e-6)
            self.assertLess(rows[0]["ridge"]["direct_gradient_error"], 2e-6)
            self.assertEqual(rows[0]["negative"], 0)
            for row in rows:
                self.assertLess(row["hermitian_error"], 1e-12)
                self.assertEqual(row["ridge"]["steps"], 40)
                self.assertGreater(row["min_normal"], -0.1)
                if record["samples"] == 20 and row["format"].startswith("int8"):
                    self.assertLess(row["min_normal"], -0.001)
                    self.assertEqual(row["cg"]["status"], "nonpositive")
                    self.assertLess(row["cg"]["steps"], 40)
                else:
                    self.assertEqual(row["cg"]["steps"], 40)
