"""All rows are synthetic. No operators or trial runs."""

import random
import unittest
from copy import deepcopy

from bench.schedule_v2_score import CORE, direction, score, start, unique

SHA = "a" * 64


def fixture():
    cases = []
    transfer = []
    for cell in range(5):
        core = cell < 4
        for i in range(1, 57 if core else 25):
            name = f"synthetic-{cell}-{i}"
            cases.append(
                dict(
                    id=name,
                    cell=str(cell),
                    suite="core" if core else "composition",
                    legacy=core and (i <= 44 or i == 52),
                    index=i,
                    size=1 + cell // 2,
                )
            )
            if (cell == 0 and i in CORE) or (not core and (i - 1) % 6 < 3):
                transfer.append(name)
    all_ids = [r["id"] for r in cases]
    return dict(
        mode="final",
        freeze_sha256=SHA,
        cases=cases,
        devices={"A40": [all_ids] * 3, "RTX4060": [transfer] * 3},
        order_seeds={
            "A40": [dict.fromkeys(all_ids, 0)] * 3,
            "RTX4060": [dict.fromkeys(transfer, 0)] * 3,
        },
    )


def route(t):
    return dict(ms=[t] * 9, peak_bytes=[100] * 3, errors=[0] * 9, max_abs=0, worst=[0])


def ordinary():
    routes = {"C": route(105), "H": route(100), "G": route(102), "K": route(110)}
    rng = random.Random(0)
    return dict(
        manifest_sha256=SHA,
        freeze_sha256=SHA,
        status="ok",
        contaminated=False,
        hashes={"a": SHA},
        first_error=0,
        by_hand_is="monolithic",
        copy_error=3e-6,
        cold_peak_bytes=102,
        device_limit_bytes=500,
        first_s=1,
        elapsed_s=180,
        listed=["G"],
        generated=["G"],
        rules="G",
        routes=routes,
        order=[rng.sample(sorted(routes), len(routes)) for _ in range(9)],
    )


def rows(manifest, device):
    return [
        dict(ordinary(), device=device, block=i + 1, id=k)
        for i, block in enumerate(manifest["devices"][device])
        for k in block
    ]


class TestCampaign(unittest.TestCase):
    def test_wrong_permutation(self):
        m = fixture()
        b = rows(m, "RTX4060")
        b[0]["order"][1].reverse()
        result = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(result["passed"])
        self.assertIn("different round order", str(result["problems"]))

    def test_denominators(self):
        m = fixture()
        a = rows(m, "A40")
        b = rows(m, "RTX4060")
        result = score(m, SHA, a + b)
        for name, count in (("A40", 248), ("RTX4060", 40)):
            self.assertTrue(result[name]["passed"])
            self.assertEqual(result[name]["strict"]["hits"], count)
        m["mode"] = "development"
        dev = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(dev["passed"])
        self.assertTrue(dev["strict"]["meets_thresholds"])

    def test_worst_even_when_median_hits(self):
        m = fixture()
        b = rows(m, "RTX4060")
        b[0]["routes"]["C"]["ms"] = [120.1] * 9
        device = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(device["passed"])
        self.assertEqual(device["strict"]["hits"], 40)
        self.assertEqual(device["strict"]["all_three"], 39)

    def test_missing_duplicate_unexpected(self):
        m = fixture()
        b = rows(m, "RTX4060")
        for bad in (b[:-1], b + b[:1], b[::-1], b[1:] + b[:1]):
            device = score(m, SHA, bad, ("RTX4060",))["RTX4060"]
            self.assertFalse(device["passed"])
            self.assertTrue(device["problems"])
            self.assertEqual(device["strict"]["denominator"], 40)
        with self.assertRaises(ValueError):
            unique([("C", 1), ("C", 2)])

    def test_contamination_hashes_and_errors(self):
        m = fixture()
        b = rows(m, "RTX4060")
        b[0]["contaminated"] = True
        b[1]["hashes"]["a"] = "b" * 64
        b[2]["manifest_sha256"] = "c" * 64
        b[3]["routes"]["K"]["errors"][8] = 2e-6
        result = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(result["passed"])
        self.assertGreaterEqual(len(result["problems"]), 4)

    def test_documented_timeouts_and_composition_floor(self):
        m = fixture()
        b = rows(m, "RTX4060")
        b[-1].update(status="timeout", reason="watchdog")
        b[0]["elapsed_s"] = 181
        device = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertTrue(device["passed"])
        self.assertEqual(device["strict"]["hits"], 38)
        b[0]["elapsed_s"] = 180
        b[-2].update(status="refused", reason="unsupported")
        device = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(device["passed"])
        self.assertEqual(device["strict"]["hits"], 38)


class TestRound(unittest.TestCase):
    case = dict(suite="core", index=1)

    def test_strict_all_starts_and_median_of_peaks(self):
        r = ordinary()
        unmodified = start(r, self.case)
        r["routes"]["C"]["peak_bytes"] = [101, 100, 103]
        changed = start(r, self.case)
        starts = [changed, unmodified, unmodified]
        self.assertFalse(direction(starts, "strict")["hit"])
        self.assertTrue(direction(starts, "sensitivity")["hit"])
        self.assertEqual(changed["peak_spread"], ["C"])

    def test_disqualify_over_cap_winner(self):
        r = ordinary()
        r["routes"]["K"].update(ms=[80] * 9, peak_bytes=[101] * 3)
        out = start(r, self.case)
        self.assertTrue(out["strict"]["hit"])
        self.assertFalse(out["sensitivity"]["hit"])
        self.assertEqual(out["strict"]["winner"], "H")

    def test_malformed(self):
        for field in ("peak_bytes", "ms", "errors"):
            r = ordinary()
            r["routes"]["K"][field].pop()
            with self.assertRaises(ValueError):
                start(r, self.case)

    def test_missing_comparator_and_repeated_round(self):
        r = ordinary()
        r["listed"].append("untimed")
        with self.assertRaises(ValueError):
            start(r, self.case)
        r = ordinary()
        r["order"][0] = ["C", "C", "H", "G", "K"]
        with self.assertRaises(ValueError):
            start(r, self.case)

    def test_nonfinite_or_negative_distance(self):
        for bad in (True, float("inf"), float("nan"), -1):
            r = ordinary()
            r["routes"]["G"]["errors"][0] = bad
            with self.assertRaises(ValueError):
                start(r, self.case)

    def test_noise_and_retirement(self):
        r = ordinary()
        r["routes"]["C"]["ms"] = [105] * 5 + [108] * 4
        r["retirement"] = dict(
            R=route(102),
            H=route(100),
            order=[["H", "R"]] * 9,
            elapsed_s=150,
            first_error=0,
            cold_peak_bytes=150,
        )
        r["retirement"]["R"]["ms"][0] = 130
        result = start(r, self.case)
        self.assertTrue(result["strict"]["hit"])
        self.assertEqual(len(result["strict"]["leave_one_out_changes"]), 5)
        self.assertEqual(result["retirement"]["bound"], 1.02)
        self.assertTrue(result["retirement"]["eligible"])
        second = deepcopy(r)
        second["retirement"]["R"]["ms"][1] = 109
        self.assertFalse(start(second, self.case)["retirement"]["eligible"])
