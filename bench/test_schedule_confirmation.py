"""Fresh draws and disjoint rounds for the trial comparison."""

import unittest

from bench.schedule_confirmation import choices, compare
from bench.schedule_rank import prepare
from bench.test_schedule_rank import row


class Confirmation(unittest.TestCase):
    def test_order_offset_is_part_of_context(self):
        rows = [row(i, [4, 4, 4]) for i in range(2)]
        for i, record in enumerate(rows):
            record["case"]["order_seed"] = i + 1000
        self.assertEqual(len(prepare(rows)), 2)
        rows[1]["case"]["order_seed"] += 1
        with self.assertRaises(ValueError):
            prepare(rows)

    def test_require_consistent_improvement(self):
        times = {"a": [1, 100, 2], "b": [0.5, 50, 3], "c": [0.8, 80, 1.6]}
        self.assertEqual(choices(times, "a"), {"paired": "b", "consistent": "c"})
        self.assertEqual(set(choices({"a": [1], "b": [1]}, "b").values()), {"b"})

    def test_separate_products_and_rounds(self):
        training = prepare([row(1, [4, 4, 4])])
        with self.assertRaises(ValueError):
            compare(training, training)
        case = row(2, [6, 6, 6])
        case["evaluation_ms"][case["selected"]] = [0.5] * 3 + [4] * 3
        output = compare(training, prepare([case]))
        for policy in ("paired", "consistent"):
            self.assertEqual(output[policy]["switches"], 0)
            self.assertEqual(output[policy]["max_loss"], 3)
