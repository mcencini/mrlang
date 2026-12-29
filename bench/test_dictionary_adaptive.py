"""Check the score envelope, stop conditions and comparison against #497."""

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
class Envelope(unittest.TestCase):
    def test_turn(self):
        from bench.dictionary_adaptive import upper

        angle = 0.1
        chord = 2 * math.sin(angle / 2)
        theta = torch.linspace(0, math.pi / 2, 101, dtype=torch.float64)
        got = upper(theta.cos(), chord)
        torch.testing.assert_close(got, (theta - angle).clamp_min(0).cos())
        self.assertTrue((got[1:] <= got[:-1]).all())

    def test_strict_gap(self):
        from bench.dictionary_adaptive import widths

        rounded = torch.tensor(
            [[1.0, 0.9, 0.8], [1.0, 1.0, 0.8], [1.0, 1.0, 1.0], [1.0, 1.0, math.nan]]
        )
        exact = rounded[:, :2]
        self.assertEqual(widths(rounded, exact, 0.0, 0.0, 2).tolist(), [1, 2, 0, 0])
        self.assertEqual(widths(rounded, exact, 0.0, 0.06, 2).tolist(), [2, 2, 0, 0])

    def test_power_of_two(self):
        from bench.dictionary_adaptive import normalized

        x = torch.tensor([[1 + 2j, 0.5 + 1j], [2j, 1j]])
        scores = torch.full((2, 1), 2.25)
        torch.testing.assert_close(
            normalized(x, scores), torch.ones(2, 1, dtype=torch.float64)
        )
        with self.assertRaises(ValueError):
            normalized(x * 0, scores)


class Evidence(unittest.TestCase):
    def test_counts(self):
        folder = Path(__file__).resolve().parents[1] / "docs/design/data"

        def records(name):
            return map(
                json.loads,
                (folder / f"dictionary-{name}.jsonl").read_text().splitlines(),
            )

        def case(r):
            return r["family"], r["complex"], r["storage"]

        before = {case(r): r["misses"] for r in records("rescore") if r["k"] == 16}
        seen = []
        for key, group in itertools.groupby(records("adaptive"), case):
            seen.append(key)
            rows = list(group)
            self.assertEqual([r["cap"] for r in rows], [16, 32, 63])
            self.assertEqual(rows[0]["fixed_misses"], before[key])
            previous = {}
            for r in rows:
                accepted = r["accepted"]
                self.assertEqual(r["final_misses"], 0)
                self.assertGreaterEqual(r["fallback"], r["fixed_misses"])
                self.assertEqual(r["fallback"] + sum(accepted.values()), r["voxels"])
                self.assertEqual(
                    r["prefix_rows"],
                    sum(int(k) * v for k, v in accepted.items())
                    + r["cap"] * r["fallback"],
                )
                self.assertEqual(r["fallback_rows"], r["atoms"] * r["fallback"])
                self.assertTrue(previous.items() <= accepted.items())
                previous = accepted
        self.assertCountEqual(seen, list(before))
