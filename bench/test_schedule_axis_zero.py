import unittest

from bench.schedule_axis_zero import AXIS, compare


def fixture():
    name = "plan / launches 1"
    route = "given / " + name
    return dict(
        id="sample",
        size=192,
        way="A",
        selected=name,
        routes={"C": {"ms": [1.125] * 9}, route: {"ms": [1] * 9}},
        ran={
            "C": [dict(kernel=AXIS, us=18, blocks=2), dict(kernel="other", us=3)],
            route: [dict(kernel=AXIS, us=20, blocks=2), dict(kernel="other", us=2)],
        },
    )


class AxisZeroTest(unittest.TestCase):
    def test_signed_trace_is_separate_from_elapsed(self):
        row = fixture()
        got = compare(row)
        self.assertEqual(got["trace_us"], -1)
        self.assertEqual(got["axis_us"], [-2])
        self.assertEqual(got["wall_us"], 125)
        self.assertEqual(got["paired_us"], [125] * 9)
        row["selected"] = "given: " + row["selected"]
        self.assertEqual(compare(row), got)
        for group in ("routes", "ran"):
            row[group]["plan / launches 1"] = row[group].pop(
                "given / plan / launches 1"
            )
        self.assertEqual(compare(row), got)

    def test_refuse_mismatches(self):
        row = fixture()
        row["ran"]["C"][0]["blocks"] = 1
        with self.assertRaises(ValueError):
            compare(row)
        row = fixture()
        row["routes"][row["selected"]] = {}
        with self.assertRaises(ValueError):
            compare(row)
        row = fixture()
        row["routes"]["C"]["ms"].pop()
        with self.assertRaises(ValueError):
            compare(row)
        row["selected"] = "plan / launches 16"
        self.assertIsNone(compare(row))
