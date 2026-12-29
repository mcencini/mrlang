import unittest

from bench.schedule_group_trials import portfolios, report
from bench.test_schedule_budget_replay import measured
from bench.test_schedule_prediction import SUITE


def record():
    row = measured()
    names = [
        "short / p / launches 1",
        "short / p / launches 2",
        "short / p / launches 4",
        "given / q / planes 8",
    ]
    for c, n in zip(row["candidates"][:4], names, strict=True):
        c.update(name=n)
    row["evaluation_ms"] = dict(zip(names, row["evaluation_ms"].values(), strict=True))
    row["selected"] = names[0]
    return row


class GroupTrials(unittest.TestCase):
    def test_width_is_not_a_new_family(self):
        names = list(record()["evaluation_ms"])
        choices = portfolios(names[0], names)
        self.assertEqual(choices["ranked"], names[:3])
        self.assertEqual(choices["spill"], [names[0], names[1], names[3]])
        self.assertEqual(choices["form"], choices["spill"])
        for keep in choices.values():
            self.assertEqual(keep[0], names[0])
            self.assertEqual(len(set(keep)), 3)
        self.assertTrue(
            all(k == names[:1] for k in portfolios(names[0], names[:1]).values())
        )

    def test_cap_precedes_ranking(self):
        row = record()
        row["candidates"][1]["predicted_s"] = None
        result = report(SUITE, [row])
        self.assertEqual(result["included"], 1)
        self.assertEqual(result["cases"][0]["cap_bytes"], 21)
        for choice in result["cases"][0]["choices"].values():
            self.assertNotIn(row["candidates"][1]["name"], choice["shortlist"])
            self.assertEqual(choice["rounds"], 2)
        self.assertEqual(
            report(SUITE, [row], unrestricted=True)["excluded"],
            {"missing rank input": 1},
        )

    def test_missing_and_short_files(self):
        self.assertEqual(report(SUITE, [])["excluded"], {"missing case": 1})
        row = record()
        for v in row["evaluation_ms"].values():
            v.pop()
        row["reference"]["ms"].pop()
        self.assertEqual(report(SUITE, [row])["excluded"], {"too few rounds": 1})
        with self.assertRaises(ValueError):
            report(SUITE, [row], field="median_ms")

    def test_workspace_is_not_a_peak(self):
        row = record()
        for c, work in zip(row["candidates"], [0, 1, 0, 2, None], strict=True):
            c["work_bytes"] = work
        result = report(SUITE, [row], rules_work=True)
        self.assertEqual(result["cases"][0]["cap_bytes"], 0)
        self.assertEqual(len(result["cases"][0]["choices"]["form"]["shortlist"]), 2)
        row["candidates"][1]["work_bytes"] = None
        self.assertEqual(report(SUITE, [row], rules_work=True)["included"], 0)
        with self.assertRaises(ValueError):
            report(SUITE, [row], rules_work=True, unrestricted=True)
