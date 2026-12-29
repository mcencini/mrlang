"""Recorded and opt-in native checks of preconditioners planned before binding."""

import itertools
import json
import os
import unittest
from pathlib import Path

from bench.schedule_refill import SHIFTS, check


class Refill(unittest.TestCase):
    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/schedule-refill.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertCountEqual(
            [
                (tuple(r["shape"]), r["held"], (r["coupled"], r["negative"]))
                for r in rows
            ],
            itertools.product(
                ((18, 24), (17, 23), (8, 12, 16)),
                (0.0, 1.0, "stripe"),
                ((False, False), (True, False), (False, True)),
            ),
        )
        scalar = {
            (tuple(r["shape"]), r["held"], r["negative"]): set(r["errors"])
            for r in rows
            if not r["coupled"]
        }
        for (shape, held, negative), names in scalar.items():
            if not negative:
                self.assertLessEqual(names, scalar[shape, held, True])
        for row in rows:
            self.assertEqual(len(row["changes"]), len(SHIFTS))
            self.assertEqual(row["changes"][0], 0)
            self.assertGreater(min(row["changes"][1:-1]), 0.05)
            self.assertLess(row["changes"][-1], 1e-12)
            errors = row["errors"]
            self.assertIn("automatic", errors)
            self.assertGreater(len(errors), 1)
            for err in errors.values():
                if row["negative"]:
                    self.assertGreater(err, 0.05)
                else:
                    self.assertTrue(0 <= err <= 2e-6)

    def test_shift_order(self):
        first, second, third, last = SHIFTS
        self.assertEqual(first, last)
        self.assertEqual(first[1], second[1])
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(second[0], third[0])
        self.assertNotEqual(second[1], third[1])

    @unittest.skipUnless(
        os.getenv("MRLANG_REFILL_CHECK") == "1", "requires CPU native passes"
    )
    def test_native(self):
        import torch

        torch.set_num_threads(1)
        for coupled, negative in ((False, False), (True, False), (False, True)):
            row = check((8, 12, 16), coupled, "stripe", negative)
            self.assertEqual(row["negative"], negative)
