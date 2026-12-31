"""Numerical contract and complete crossed CPU dictionary experiment."""

import itertools
import json
import math
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Numerics(unittest.TestCase):
    def test_oracle_ties_tail_and_phase(self):
        from bench.dictionary_reconstruction import oracle

        atoms = torch.tensor([[1j, 0], [0, 2], [0, 1j]], dtype=torch.complex64)
        x = torch.tensor([[1, 0, 0], [0, 1j, 0]], dtype=torch.complex64).repeat(1, 7)
        index = torch.tensor([0, 2, 0]).repeat(7)
        ids, gap, loss = oracle(atoms, x, index)
        self.assertEqual(ids.tolist(), [0, 1, 0] * 7)
        self.assertEqual(gap.tolist(), [1, 0, 0] * 7)
        self.assertEqual(loss.tolist(), [0] * 21)

    def test_scale_per_complex_row(self):
        from bench.dictionary_reconstruction import quantize

        rows = torch.tensor([[1 + 2j, 1j], [0, 127j]], dtype=torch.complex64)
        decoded, cost = quantize(rows, "int8")
        self.assertEqual(cost, rows.numel() * 2 + len(rows) * 4)
        torch.testing.assert_close(decoded[1], rows[1], rtol=0, atol=0)
        self.assertLess(float((decoded[0] - rows[0]).abs().max()), 0.012)
        for name in ("fp16", "bf16"):
            decoded, cost = quantize(rows, name)
            self.assertEqual(cost, rows.nbytes // 2)
            self.assertTrue(torch.equal(decoded, rows))


class Evidence(unittest.TestCase):
    def test_audits(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/dictionary-reconstruction.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            ((r["seed"], r["complex"], r["snr_db"], r["storage"]) for r in rows),
            itertools.product(
                (254, 255),
                (False, True),
                (None, 40, 20),
                ("fp32", "fp16", "bf16", "int8"),
            ),
        )
        for row in rows:
            self.assertLess(row["vjp_max"], 1e-6)
            self.assertGreater(row["dictionary_bytes"], row["packed_bytes"])
            self.assertTrue(math.isfinite(row["residual"]))
            for stage in ("final", "post", "iterative"):
                rec = row[stage]
                self.assertLessEqual(rec["fp64_changes"], rec["ambiguous"])
                self.assertLessEqual(rec["score_loss"], 2e-6)
                self.assertLessEqual(abs(rec["bias"]), rec["rmse"])
                self.assertEqual(
                    rec["passed"],
                    rec["rate_drift"] <= 0.02
                    and rec["scale_drift"] <= 0.01
                    and rec["phase_rms"] <= 0.01,
                )
                if row["storage"] == "fp32":
                    self.assertEqual(rec["changed"], 0)
                    self.assertEqual(rec["rate_drift"], 0)
        for name, count in (("fp16", 12), ("bf16", 10), ("int8", 0)):
            group = [r for r in rows if r["storage"] == name]
            self.assertEqual(sum(r["iterative"]["passed"] for r in group), count)
            self.assertGreater(
                sum(r["iterative"]["changed"] for r in group),
                sum(r["post"]["changed"] for r in group),
            )
