"""Synthetic controls for prediction coverage and disjoint trial replay."""

import unittest

from bench.schedule_prediction import report

SUITE = dict(cases=["one"], handwritten=[])


def row():
    return dict(
        case="one",
        level="plan",
        parent="passes",
        decision="formula",
        selected="a",
        trial_ms={},
        skip_reason="native choice",
        enumeration_complete=True,
        wrong_results={},
        candidates=[
            dict(name=k, state="eligible", predicted_s=v)
            for k, v in zip("abcd", (4, 1, 1, 2), strict=True)
        ]
        + [
            dict(name="fast", state="not_compiled", reason="unsupported", predicted_s=0)
        ],
        evaluation_ms={
            "a": [4] * 5,
            "b": [1, 1, 1, 6, 6],
            "c": [1, 1, 1, 2, 2],
            "d": [1] * 5,
        },
    )


class Prediction(unittest.TestCase):
    def test_refusal_ties_and_disjoint_trials(self):
        record = row()
        record["median_ms"] = {"a": 0}
        case = report(SUITE, [record])["cases"][0]
        self.assertEqual(case["predicted"], "b")
        self.assertEqual(case["shortlist"], ["a", "b", "c"])
        self.assertEqual(case["all"]["predicted_loss"], 0)
        split = case["split"]
        self.assertEqual(split["best"], ["d"])
        self.assertEqual(split["trial_pick"], "b")
        self.assertEqual(split["default_loss"], 3)
        self.assertEqual(split["predicted_loss"], 5)
        self.assertEqual(split["pruning_loss"], 1)
        self.assertEqual(split["selection_loss"], 2)
        self.assertEqual(split["trial_loss"], 5)

    def test_default_is_kept_once(self):
        record = row()
        record["candidates"][0]["predicted_s"] = 0
        record["evaluation_ms"]["a"] = [1] * 5
        case = report(SUITE, [record])["cases"][0]
        self.assertEqual(case["shortlist"], ["a", "b", "c"])
        self.assertEqual(case["split"]["trial_pick"], "a")

    def test_unknown_abstains_without_changing_denominator(self):
        unknown = row()
        unknown["case"] = "two"
        unknown["candidates"][0]["predicted_s"] = None
        del unknown["candidates"][2]["predicted_s"]
        result = report(dict(SUITE, cases=["one", "two"]), [row(), unknown])
        self.assertEqual(result["abstentions"], 1)
        self.assertEqual(result["cases"][1]["unknown"], ["a", "c"])
        self.assertEqual(result["all"]["default_loss"]["evaluated"], 2)
        self.assertEqual(result["all"]["predicted_loss"]["evaluated"], 1)
        self.assertIsNone(result["split"]["trial_loss"]["max_loss"])

    def test_short_trace(self):
        record = row()
        for samples in record["evaluation_ms"].values():
            samples.pop()
        result = report(SUITE, [record])
        self.assertNotIn("split", result["cases"][0])
        self.assertEqual(result["split"]["default_loss"]["evaluated"], 0)

    def test_strict_coverage(self):
        for rows in (
            [],
            [row(), row()],
            [dict(row(), case="unexpected")],
            [dict(row(), wrong_results={"b": "wrong"})],
            [dict(row(), enumeration_complete=False)],
            [dict(row(), evaluation_ms={"a": [1, 2]})],
            [dict(row(), no_reference="missing")],
        ):
            with self.assertRaises(ValueError):
                report(SUITE, rows)
        record = row()
        del record["enumeration_complete"]
        with self.assertRaises(ValueError):
            report(SUITE, [record])

    def test_diagnostic_keeps_incomplete_and_missing(self):
        suite = dict(SUITE, cases=["one", "two", "three"])
        bad = dict(row(), case="two", wrong_results={"b": "wrong"})
        result = report(suite, [row(), bad], diagnostic=True)
        self.assertEqual((result["expected"], result["complete"]), (3, 1))
        self.assertEqual(result["cases"][1]["problems"], ["wrong results"])
        self.assertEqual(result["cases"][2]["problems"], ["missing case"])
        self.assertEqual(result["all"]["predicted_loss"]["evaluated"], 1)
        self.assertIsNone(result["all"]["predicted_loss"]["max_loss"])

    def test_bad_prediction(self):
        for bad in (-1, True, float("nan"), float("inf")):
            record = row()
            record["candidates"][0]["predicted_s"] = bad
            with self.assertRaises(ValueError):
                report(SUITE, [record])
