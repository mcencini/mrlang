"""Small synthetic #503 evaluations plus checks of the archived report."""

import json
import unittest
from pathlib import Path

from bench.schedule_call_gaps import HAND, PLAIN, audit, load, replay


def fixture():
    name = "short / seq / launches 8"
    plan = dict(name=name, state="eligible", predicted_s=0.1, peak_bytes=10)
    times = {PLAIN: 1.06, HAND: 2, "kernels": 1.0, name: 1.01}
    samples = {k: [t] * 9 for k, t in times.items()}
    return dict(
        name="fixture",
        way="A",
        peak_bytes=10,
        rules_peak_bytes=10,
        by_hand_peak_bytes=9,
        kernels=dict(peak_bytes=10),
        chosen_name="kernels",
        shortlist=["kernels"],
        trial_ms={"kernels": 0.001},
        ms=times,
        every_way=dict(
            candidates=[plan],
            evaluation_ms={name: samples.pop(name)},
            enumeration_complete=True,
        ),
        told=dict(
            candidates=[
                dict(name="short: seq / launches 8", state="eligible", predicted_s=None)
            ]
        ),
        rounds_ms=samples,
        unresolved=False,
        wrong_images=[],
        used_wisdom=False,
        unstable=[],
    )


class Gaps(unittest.TestCase):
    def test_call_budget_and_cap(self):
        r = fixture()
        got = audit(r)
        self.assertEqual(got["reason"], "call")
        self.assertAlmostEqual(got["budget_us"], 50)
        self.assertAlmostEqual(got["cut_us"], 10)
        r["ms"][PLAIN] = 1.05
        r["rounds_ms"][PLAIN] = [1.05] * 9
        self.assertEqual(audit(r)["reason"], "pass")
        r["peak_bytes"] = 11
        self.assertEqual(audit(r)["reason"], "peak")

    def test_distinguish_trial_from_shortlist(self):
        r = fixture()
        r["ms"]["kernels"] = 1.2
        r["rounds_ms"]["kernels"] = [1.2] * 9
        r["ms"][PLAIN] = 1.21
        r["rounds_ms"][PLAIN] = [1.21] * 9
        self.assertEqual(audit(r)["reason"], "coverage")
        r["shortlist"].append("short: seq / launches 8")
        self.assertEqual(audit(r)["reason"], "untried")
        r["trial_ms"][r["shortlist"][1]] = 900
        self.assertEqual(audit(r)["reason"], "selection")
        r["every_way"]["candidates"][0]["peak_bytes"] = 11
        self.assertEqual(audit(r)["reason"], "pass")

    def test_incomplete(self):
        r = fixture()
        r["rounds_ms"][PLAIN].pop()
        with self.assertRaises(ValueError):
            audit(r)
        r = fixture()
        r["shortlist"].append("unmatched")
        with self.assertRaises(ValueError):
            audit(r)
        with self.assertRaises(ValueError):
            load("after", 1)

    def test_distinct_at_fixed_width(self):
        order = ["a / 1", "a / 2", "b / 1"]
        slots = ["kernels", "a / 2", "b / 1"]
        self.assertEqual(replay(order, slots, False), ["kernels", "a / 1", "a / 2"])
        self.assertEqual(replay(order, slots, True), ["kernels", "a / 1", "b / 1"])
        self.assertEqual(replay(order[:2], slots, True), ["kernels", "a / 1", "a / 2"])

    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/design/data/schedule-call-gaps.jsonl"
        )
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([r["size"] for r in rows], [192, 256])
        for r, counts in zip(rows, ([31, 38], [34, 36]), strict=True):
            self.assertEqual([a["counts"]["pass"] for a in r["arms"]], counts)
            self.assertEqual(r["lost"], 0)
            for a in r["arms"]:
                self.assertEqual(sum(a["counts"].values()), 56)
                self.assertEqual(len(a["misses"]), 56 - a["counts"]["pass"])
            after = r["arms"][1]
            self.assertEqual(after["counts"]["call"], 4)
            self.assertEqual(after["misses"]["17"]["rank"], 5)
            for miss in after["misses"].values():
                if miss["reason"] in ("coverage", "call"):
                    self.assertEqual(miss["omit_pass"], 0)
                if miss["reason"] == "coverage":
                    self.assertIsNone(miss["production_score"])
                    self.assertEqual(miss["state"], "eligible")
