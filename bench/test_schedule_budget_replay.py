import unittest

from bench.schedule_budget_replay import report, table
from bench.test_schedule_prediction import SUITE, row


def measured():
    record = row()
    record["reference"] = dict(
        peak_measured=True,
        peak_bytes=20,
        peak_scope="including scratch",
        picked_peak_bytes=21,
        paired=True,
        ms=[2] * 5,
        image_ok=True,
    )
    for c, size in zip(record["candidates"], [21, 22, 20, 10, None], strict=True):
        c["peak_bytes"] = size
    return record


class BudgetReplay(unittest.TestCase):
    def test_filter_before_ranking(self):
        record = measured()
        record["evaluation_ms"]["b"] = [0.5] * 5
        result = report(SUITE, [record])
        limited = result["cases"][0]["limited"]
        self.assertEqual(result["near_best_fits"], 0)
        self.assertEqual(result["cases"][0]["near_best_peak_bytes"], 22)
        self.assertEqual(limited["top"], ["c", "d"])
        self.assertEqual(limited["cost_of_cap"], 1)
        self.assertEqual(limited["best_vs_hand"], -0.5)
        self.assertEqual(result["limited"]["default"]["evaluated"], 0)
        self.assertEqual(result["unrestricted"]["default"]["evaluated"], 1)
        self.assertEqual(limited["trial_loss"], 1)

    def test_consistent_peak_and_tie(self):
        record = measured()
        result = report(SUITE, [record])
        self.assertEqual(result["near_best_fits"], 1)
        self.assertEqual(result["cases"][0]["near_best_peak_bytes"], 10)
        record["reference"]["picked_peak_bytes"] = 20
        with self.assertRaises(ValueError):
            report(SUITE, [record])

    def test_partial_score_and_unknown_peak_are_separate(self):
        record = measured()
        record["candidates"][1].update(peak_bytes=0, predicted_s=None)
        result = report(SUITE, [record])
        self.assertEqual(result["unrestricted"]["fully_scored"], 0)
        self.assertEqual(result["cases"][0]["unrestricted"]["predicted"], "c")
        self.assertEqual(result["cases"][0]["unknown"], ["b"])
        self.assertEqual(result["limited"]["pools"], 0)

    def test_no_fit_or_unmeasured(self):
        record = measured()
        record["reference"]["peak_bytes"] = 1
        self.assertEqual(
            report(SUITE, [record])["cases"][0]["reason"], "no measured plan fits"
        )
        record["reference"]["peak_measured"] = False
        self.assertNotIn("limited", report(SUITE, [record])["cases"][0])

    def test_incomplete_and_missing_stay_in_denominator(self):
        record = measured()
        record["wrong_results"] = {"b": "wrong image"}
        result = report(dict(SUITE, cases=["one", "two"]), [record])
        self.assertEqual(result["expected"], 2)
        self.assertEqual(result["unrestricted"]["pools"], 0)
        self.assertEqual(len(result["cases"]), 2)

    def test_primary_uses_larger_peak_and_recomputes_order(self):
        record = measured()
        record["evaluation_ms"]["a"] = [0.5] * 5
        result = report(SUITE, [record], budget=22)
        case = result["cases"][0]
        self.assertEqual(case["reference_cap"]["cap_bytes"], 21)
        self.assertEqual(case["reference_cap"]["best"], "a")
        self.assertEqual(case["reference_cap"]["top"], ["c", "d", "a"])
        self.assertEqual(case["limited"]["count"], 2)
        self.assertEqual(case["user_cap"]["count"], 4)
        self.assertEqual(result["reference_cap"]["near_best"], 1)
        self.assertEqual(result["limited"]["near_best"], 0)
        record["reference"]["peak_bytes"] = 22
        result = report(SUITE, [record], budget=0)
        self.assertEqual(result["cases"][0]["reference_cap"]["count"], 4)
        self.assertEqual(result["user_cap"]["pools"], 0)
        self.assertEqual(result["user_cap"]["cap_bytes"], 0)

    def test_unknown_does_not_change_paired_denominator(self):
        other = dict(measured(), case="other")
        other["candidates"][2]["peak_bytes"] = None
        result = report(dict(SUITE, cases=["one", "other"]), [measured(), other])
        self.assertEqual(result["unrestricted"]["pools"], 2)
        self.assertEqual(result["reference_cap"]["pools"], 1)
        self.assertEqual(result["same_rows_unrestricted"]["pools"], 1)
        for budget in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                report(SUITE, [measured()], budget=budget)

    def test_paired_table(self):
        record = measured()
        text = table(report(SUITE, [record], budget=0))
        self.assertIn("| Reference | 1 | 3 |", text)
        self.assertIn("| Unrestricted | 1 | 4 |", text)
        self.assertIn("| 0 bytes | 0 |", text)
        self.assertIn(
            "| Rules | 0/1 (300.0%) | 0/1 (300.0%) | 0/1 (300.0%) | — | — |", text
        )

    def test_one_percent_uses_integer_bytes(self):
        record = measured()
        record["reference"]["peak_bytes"] = 199
        record["candidates"][1]["peak_bytes"] = 200
        record["candidates"][2]["peak_bytes"] = 201
        case = report(SUITE, [record])["cases"][0]
        self.assertEqual(case["reference_cap"]["count"], 2)
        self.assertEqual(case["one_percent"]["cap_bytes"], 200)
        self.assertEqual(case["one_percent"]["count"], 3)
