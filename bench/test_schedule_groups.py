"""Synthetic development tables only."""

import unittest

from bench.schedule_groups import compare, report


def table(size=8, **changes):
    meta = dict(
        tool="bench/groups.py",
        size=size,
        turns=3,
        coils=2,
        script="s",
        libraries="l",
        card="c",
        driver="d",
        units="ms, MiB",
        mib=["hand", "passes"],
    )
    row = dict(
        case="sample",
        way="N",
        size=size,
        hand_ms=[1, 3, 2],
        passes_ms=[4, 5, 6],
        mib=[8, 6],
    )
    return [meta, dict(row, **changes)]


class GroupsTest(unittest.TestCase):
    def test_paired(self):
        result = report(table())
        self.assertEqual(result["lower_peak"], 1)
        row = result["rows"][0]
        self.assertEqual(row["ratios"], [4, 5 / 3, 3])
        self.assertEqual((row["median_ratio"], row["scatter_mad"]), (3, 1))
        self.assertEqual(row["extra_mib"], -2)

    def test_touching(self):
        result = report(table(passes_ms=[3, 4, 5]))
        self.assertEqual(result["counts"], {"overlap": 1})

    def test_missing(self):
        result = report(table(passes_ms=None, mib=[8, None]))
        self.assertEqual(result["counts"], {"missing": 1})
        self.assertNotIn("ratios", result["rows"][0])
        self.assertEqual(result["lower_peak"], 0)

    def test_reversal(self):
        result = compare([table(), table(9, passes_ms=[0.1] * 3)])
        self.assertEqual(result["reversals"], [dict(case="sample", way="N")])

    def test_invalid(self):
        for changes in (
            dict(mib=[1, -1]),
            dict(passes_ms=None),
            dict(mib=[1, None]),
            dict(hand_ms=[1, 2]),
            dict(passes_ms=[1, 2, float("inf")]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                report(table(**changes))
        with self.assertRaises(ValueError):
            report(table() + table()[1:])

    def test_unmatched(self):
        other = table(9)
        other[0]["driver"] = "different"
        for second in (other, table(), table(9, case="another")):
            with self.assertRaises(ValueError):
                compare([table(), second])
