"""Synthetic timing and coverage controls for #412. No held-out inputs."""

import unittest

from bench.schedule_evaluation import evaluate, report


def row(case="a", picked=100):
    return dict(
        case=case,
        level="plan",
        parent="cpu",
        decision="trial",
        selected="x",
        trial_ms={"x": 1, "y": 2},
        candidates=[
            {"name": "x", "state": "eligible", "work_bytes": 8},
            {"name": "y", "state": "eligible"},
            {"name": "z", "state": "not_compiled", "reason": "omitted"},
        ],
        wrong_results={},
        evaluation_ms={"x": [picked] * 3, "y": [100] * 3},
    )


def suite(*cases, hand=False):
    return dict(cases=list(cases), handwritten=list(cases) if hand else [])


class Evaluation(unittest.TestCase):
    def test_controls_are_outside_the_named_set(self):
        record = row(picked=110)
        record["controls"] = dict(
            unforced=dict(ms=[90, 88, 92]), called=dict(reason="missing", ms=None)
        )
        result = evaluate(record)
        self.assertAlmostEqual(result["picked_vs_best"], 0.1)
        control = result["controls"]["unforced"]
        self.assertAlmostEqual(control["vs_best_named"], -0.1)
        self.assertAlmostEqual(control["paired_vs_selected"], 90 / 110 - 1)
        self.assertAlmostEqual(control["scatter_mad"], 2 / 110)
        self.assertEqual(result["controls"]["called"], {"reason": "missing"})
        record["enumeration_complete"] = False
        self.assertIsNone(evaluate(record)["controls"]["unforced"]["vs_best_named"])
        record["controls"]["unforced"]["ms"].pop()
        with self.assertRaises(ValueError):
            evaluate(record)

    def test_automatic_control_alias(self):
        record = dict(row(), automatic=dict(ms=[105] * 3))
        self.assertAlmostEqual(
            evaluate(record)["controls"]["unforced"]["vs_best_named"], 0.05
        )
        with self.assertRaises(ValueError):
            evaluate(dict(record, controls={"unforced": record["automatic"]}))

    def test_inclusive_target_and_worst_case(self):
        cases = [f"c{i}" for i in range(20)]
        inputs = [row(c, 105) for c in cases]
        inputs[-1] = row(cases[-1], 120)
        result = report(suite(*cases), inputs)
        self.assertTrue(result["point3"])
        self.assertEqual(result["within_5pct"], 19)
        self.assertAlmostEqual(result["p95_loss"], 0.05)
        self.assertAlmostEqual(result["max_loss"], 0.20)
        self.assertIsNone(result["point4"])
        inputs[-1] = row(cases[-1], 120.01)
        self.assertFalse(report(suite(*cases), inputs)["point3"])
        inputs[-1] = row(cases[-1], 106)
        inputs[-2] = row(cases[-2], 106)
        self.assertFalse(report(suite(*cases), inputs)["point3"])

    def test_recompute_from_independent_samples(self):
        case = {"id": "a", "threads": 4}
        r = row(case, 115)
        r.update(time_gap=0, median_ms={"x": 1, "y": 1})
        self.assertAlmostEqual(evaluate(r)["picked_vs_best"], 0.15)
        self.assertCountEqual(evaluate(row())["best"], ["x", "y"])
        self.assertTrue(
            report(suite(case), [row(dict(reversed(case.items())))])["point3"]
        )

    def test_missing_and_invalid_records(self):
        missing = report(suite("a", "b", hand=True), [row()])
        self.assertEqual(missing["complete"], 1)
        self.assertEqual(missing["missing_cases"], ["b"])
        self.assertIsNone(missing["max_loss"])
        self.assertFalse(missing["point3"])
        self.assertFalse(missing["point4"])
        for change in (
            dict(wrong_results={"y": "wrong output"}),
            dict(no_reference="selected result compared to itself"),
            dict(enumeration_complete=False),
            dict(evaluation_ms={"x": [1, 2]}),
            dict(evaluation_ms={"x": [1, 2, 3], "y": [2, 3]}),
            dict(
                decision="none",
                selected=None,
                trial_ms={},
                skip_reason="no plan",
                candidates=[],
                evaluation_ms={},
            ),
        ):
            with self.subTest(change=change):
                result = report(suite("a"), [row() | change])
                self.assertEqual(result["complete"], 0)
                self.assertFalse(result["point3"])
        unchecked = row()
        del unchecked["wrong_results"]
        self.assertIsNone(evaluate(unchecked)["picked_vs_best"])

    def test_no_dilution_or_mixed_levels(self):
        for inputs in (
            [row(), row()],
            [row("b")],
            [row() | {"level": "operator"}],
            [row() | {"decision": "forced", "trial_ms": {}, "skip_reason": "forced"}],
        ):
            with self.assertRaises(ValueError):
                report(suite("a"), inputs)
        with self.assertRaises(ValueError):
            report(suite("a", "a"), [row()])
        with self.assertRaises(ValueError):
            report(suite("a", "b"), [row(), row("b") | {"parent": "other"}])

    def test_paired_scatter_and_memory_are_independent(self):
        ref = dict(
            ms=[100] * 3,
            paired=True,
            peak_measured=True,
            peak_bytes=16,
            picked_peak_bytes=16,
            image_ok=True,
        )
        r = row()
        r["evaluation_ms"]["x"] = [99, 101, 104]
        result = report(suite("a", hand=True), [r | dict(reference=ref)])
        self.assertTrue(result["point4"])
        h = result["cases"][0]["handwritten"]
        self.assertAlmostEqual(h["picked_vs_hand"], 0.01)
        self.assertAlmostEqual(h["scatter_mad"], 0.02)
        # Even a 1% miss fails when this run has no scatter.
        self.assertFalse(
            evaluate(row(picked=101) | dict(reference=ref))["handwritten"]["time_ok"]
        )
        for change in (
            dict(peak_measured=False),
            dict(picked_peak_bytes=17),
            dict(peak_bytes=None),
            dict(image_ok=False),
            dict(paired=False),
        ):
            self.assertFalse(
                evaluate(r | dict(reference=ref | change))["handwritten"]["passes"]
            )
        with self.assertRaises(ValueError):
            evaluate(r | dict(reference=ref | dict(ms=[1, 1])))
        with self.assertRaises(ValueError):
            evaluate(r | dict(reference=ref | dict(peak_bytes=True)))
        r.update(wrong_results={"x": "wrong image"}, reference=ref)
        self.assertFalse(evaluate(r)["handwritten"]["passes"])
