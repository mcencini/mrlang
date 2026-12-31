import unittest

from bench.schedule_compact import audit, bounds, report


def fixture():
    ways = [
        dict(
            plan="p",
            form="given",
            kind="launches",
            n=i + 1,
            predicted_ms=pred,
            peak_mib=peak,
            shared=shared,
            ms=ms,
        )
        for i, (pred, peak, shared, ms) in enumerate(
            [(2, 10, 5, 4), (1, 12, 4, 1), (2, 9, 3, 2)]
        )
    ]
    return dict(
        case="example",
        way="N",
        size=256,
        rules=0,
        best=1,
        best_within_cap=1,
        peak_cap_mib=12,
        hand_peak_mib=8,
        hand_ms=2,
        ways=ways,
        left_out_over_3x=1,
    )


class Compact(unittest.TestCase):
    def test_tied_cut(self):
        row = fixture()
        self.assertEqual(bounds(row["ways"], 2), (1, 1))
        case = audit(row)
        self.assertEqual(case["strict"]["top1"], [0, 1])
        self.assertEqual(case["strict"]["shared_loss"], 0)
        self.assertEqual(case["strict"]["count"], 2)
        self.assertEqual(case["plus_two"]["count"], 3)
        row["ways"].reverse()
        row["rules"] = 2
        self.assertEqual(audit(row), case)

    def test_bad_archive(self):
        for change in (
            dict(best=0),
            dict(best_within_cap=0),
            dict(peak_cap_mib=10),
            dict(left_out_over_3x=-1),
            dict(rules=-1),
        ):
            with self.assertRaises(ValueError):
                audit(dict(fixture(), **change))
        with self.assertRaises(ValueError):
            report({"development": False}, [])

    def test_censoring_and_missing_peaks(self):
        row = fixture()
        row["ways"][2]["peak_mib"] = 0
        self.assertEqual(audit(row)["unknown_peaks"], 1)
        row["ways"][2]["ms"] = 5
        with self.assertRaises(ValueError):
            audit(row)
