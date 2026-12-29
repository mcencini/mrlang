import unittest

from bench.schedule_a40_rounds import archive, study, unpack
from bench.test_schedule_budget_replay import measured


def example():
    row = measured()
    row["reference"]["ms"] = [2] * 9
    for c in row["candidates"][:-1]:
        t = row["evaluation_ms"][c["name"]]
        c.update(round_ms=t + t[-1:] * 4, off=0, work_bytes=1)
        c["name"] = f"given / {c['name']} / launches 1"
    del row["evaluation_ms"]
    row["selected"] = row["candidates"][0]["name"]
    return row


class Rounds(unittest.TestCase):
    def test_trial_and_evaluation_separate(self):
        row = example()
        result = study([row])
        self.assertEqual(result["unrestricted"]["trial"]["within_5pct"], 0)
        self.assertEqual(result["reference_cap"]["plans"], 3)
        self.assertEqual(result["cases"][0]["uncertain"], [])

    def test_uncertainty_is_retained(self):
        row = example()
        row["candidates"][0]["work_bytes"] = 22
        normalized, flags = unpack(row)
        self.assertEqual(flags, [row["selected"]])
        self.assertIn(row["selected"], normalized["evaluation_ms"])
        row["candidates"][0]["round_ms"].pop()
        with self.assertRaises(ValueError):
            unpack(row)

    def test_unknown_export(self):
        with self.assertRaises(ValueError):
            archive(b"{}")
