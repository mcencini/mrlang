"""Estimate compact risk without treating the estimate as acceptance."""

import json
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU torch")
class Estimates(unittest.TestCase):
    def test_isotropic(self):
        from bench.cg_map_probe import isotropic

        codes = torch.tensor([0, 2], dtype=torch.uint8)
        mask = torch.tensor([False, True])
        self.assertEqual(isotropic((codes, 0), mask, 1), 0)
        self.assertIsNone(isotropic((codes, 1), mask, 1))
        value = isotropic((codes, 0.01), mask, 1)
        ratio = (0.01 + 0.03**0.5 * 0.1) / 2
        self.assertAlmostEqual(value, ratio / (1 - ratio))

    def test_false_accept_and_false_skip(self):
        from bench.cg_map_probe import decision

        row = dict(
            first=dict(selected=None, products=3),
            needs_fallback=True,
            trace=[dict(products=5)],
            error=0.0002,
        )
        failed = decision(row, 0)
        self.assertEqual(failed["storage"], "fp32")
        self.assertEqual(failed["products"], 8)
        self.assertTrue(failed["retry"])
        row.update(
            needs_fallback=False,
            first=dict(selected="byte16x16", products=3, error=0.0004),
        )
        skipped = decision(row, None)
        self.assertEqual(skipped["products"], 5)
        self.assertTrue(skipped["miss"])


class Evidence(unittest.TestCase):
    def test_dispatch(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return list(
                map(
                    json.loads,
                    (folder / f"cg-map-{name}.jsonl").read_text().splitlines(),
                )
            )

        rows = records("probe")
        self.assertEqual(len(rows), 144)
        for old, row in zip(records("correction"), rows, strict=True):
            for key in ("seed", "rate", "shift"):
                self.assertEqual(old[key], row[key])
            for key in ("baseline", "isotropic", "fp32"):
                trial = row[key]
                self.assertLessEqual(trial["error"], trial["bound"])
                self.assertLessEqual(trial["bound"], 0.001)
                full = trial["storage"] == "fp32"
                expected = old["trace"][-1]["products"] if full else 0
                if key != "fp32" and (not full or trial["retry"]):
                    expected += old["first"]["products"]
                self.assertEqual(trial["products"], expected)
                self.assertEqual(
                    trial["error"], old["error"] if full else old["first"]["error"]
                )
            self.assertEqual(
                row["isotropic"]["storage"] == "fp32",
                row["proxy"] is None or row["proxy"] > 0.001,
            )
        self.assertEqual(sum(r["isotropic"]["miss"] for r in rows), 4)
        self.assertFalse(any(r["isotropic"]["retry"] for r in rows))
