"""Distinguish selective backfill from leading and filling every vacancy."""

import unittest

from bench.schedule_selective import partitions, score, shortlists, study


class Selective(unittest.TestCase):
    def test_only_two_names_trigger_backfill(self):
        names = ["a / launches 4", "a / launches 1", "a / launches 2", "a / planes"]
        one = shortlists(dict.fromkeys(names[:3], 1))
        self.assertEqual(one["selective"], names[:1])
        self.assertEqual(one["fill"], names[:3])
        # Tied predictions prefer the first remaining name in native order.
        two = shortlists(dict.fromkeys(names, 1))
        self.assertEqual(two["leading"], [names[0], names[-1]])
        self.assertEqual(two["selective"], [names[0], names[1], names[-1]])
        three = shortlists(dict(zip(names, [4, 3, 1, 2], strict=True)))
        self.assertEqual(three["selective"], three["leading"])
        self.assertEqual(three["selective"], [names[0], *names[2:]])
        self.assertEqual(
            shortlists(dict.fromkeys(names[::3], 1))["selective"], names[::3]
        )

    def test_split_sensitivity_and_cost(self):
        splits = list(partitions())
        self.assertEqual(len({p[:3] for p in splits}), 84)
        self.assertTrue(all(sorted(p) == list(range(9)) for p in splits))
        times = {"a / launches 1": [2] * 9, "a / launches 2": [1] * 3 + [4] * 6}
        cases = [("toy", shortlists(dict.fromkeys(times, 1)), times)]
        first = score(cases, splits[0])
        self.assertEqual(first["selective"]["samples"], 3)
        self.assertEqual(first["fill"]["spent_ms"], 9)
        self.assertEqual(first["fill"]["worst"], 1)
        self.assertEqual(first["changed_from_fill"][0]["loss"], -0.5)
        last = score(cases, splits[-1])
        self.assertEqual(last["changed_from_fill"], [])
        self.assertEqual(last["fill"]["within"], 1)

    def test_require_the_pinned_inventory(self):
        for inputs in ([], [b"{}"]):
            with self.assertRaises(ValueError):
                study(inputs, None)
