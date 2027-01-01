"""All rows are synthetic. No operators or trial runs."""

import random
import unittest
from copy import deepcopy

from bench.schedule_v2_score import CORE, PAGE, direction, score, start, unique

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
    return dict(
        ms=[t] * 9, peak_bytes=[100 * PAGE] * 3, errors=[0] * 9, max_abs=0, worst=[0]
    )


def ordinary():
    routes = {"C": route(105), "H": route(100), "G": route(102), "K": route(110)}
    rng = random.Random(0)
    r = dict(
        manifest_sha256=SHA,
        freeze_sha256=SHA,
        status="ok",
        contaminated=False,
        hashes={"a": SHA},
        first_error=0,
        by_hand_is="monolithic",
        copy_error=3e-6,
        cold_peak_bytes=102 * PAGE,
        device_limit_bytes=500 * PAGE,
        first_s=1,
        elapsed_s=180,
        listed=list(routes),
        generated=["G"],
        rules="G",
        routes=routes,
        order=[rng.sample(sorted(routes), len(routes)) for _ in range(9)],
    )

    return publicize(r, dict(suite="core", index=1), 0)


def refresh_account(r):
    """Refresh synthetic producer totals after a deliberate peak mutation."""
    p = r["public"]
    shared = sum(
        r[k]
        for k in ("shared_tables_and_code_bytes", "fft_plans_bytes", "blas_work_bytes")
    )
    account = {}
    for n, route in p["routes"].items():
        own = p["kept"][n]["beside"] + p["kept"][n]["library_work"]
        account[n] = max(route["peak_bytes"]) - own + shared
        if n in r.get("in_place", {}):
            account[n + ", in place"] = (
                max(r["in_place"][n]["peak_bytes"]) - own + shared
            )
    highest = max(account, key=account.get)
    first = r["first"]["driver_peak_bytes"]
    r["account"] = account
    r["highest"] = dict(route=highest, bytes=account[highest], cold=dict(first=first))
    r["over_the_hard_limit"] = max(account[highest], first) > r["device_limit_bytes"]


def publicize(r, case, seed):
    """Populate synthetic evidence, never actual operators or final draws."""
    labels = sorted(r["routes"])
    rng = random.Random(seed)
    r["order"] = [rng.sample(labels, len(labels)) for _ in range(9)]
    rng = random.Random(seed ^ 2)
    shots = case.get("shots", 1) if case.get("group") == "motion" else 1
    expected = {n: [f"{n}:{i}" for i in range(shots)] for n in labels}
    traces = {
        n: {
            phase: [expected[n].copy() for _ in range(k)]
            for phase, k in (("peak", 3), ("warm", 2), ("rounds", 9))
        }
        for n in labels
    }
    calls = deepcopy(r["routes"])
    for route in calls.values():
        route["errors"].insert(0, 0)
    r.update(
        ways=[dict(name=n, state="eligible") for n in r["generated"]],
        expected_plans=expected,
        warm_error=0,
        storage={"x": 1234, "maps": PAGE + 17},
        addresses_mod_2mib={"x": 1234, "maps": 17},
        baseline_bytes=10 * PAGE,
        card_bytes=r["device_limit_bytes"] + 10 * PAGE,
        instrumented=True,
        inputs_unchanged=True,
        shared_tables_and_code_bytes=0,
        fft_plans_bytes=0,
        blas_work_bytes=0,
        first=dict(
            plan=expected["C"].copy(), polled=False, driver_peak_bytes=101 * PAGE
        ),
        watched=dict(
            plan=expected["C"].copy(),
            polled=True,
            driver_peak_bytes=102 * PAGE,
            error=0,
            hashes=deepcopy(r["hashes"]),
            cold_state="fresh_process",
            wisdom_empty=True,
            baseline_bytes=10 * PAGE,
            limit_bytes=r["device_limit_bytes"],
        ),
        scored_elapsed_s=180,
        public=dict(
            routes=calls,
            aliases={},
            refused={},
            plans=traces,
            against={n: "C" if n == "C" else "H" for n in labels},
            reference_hashes={"C": SHA, "H": SHA},
            reference_norms={"C": 1.0, "H": 1.0},
            storage={n: {"x": 1234, "maps": PAGE + 17} for n in labels},
            setup_order=labels,
            resident_bytes=dict.fromkeys(labels, PAGE),
            order=[rng.sample(labels, len(labels)) for _ in range(9)],
            elapsed_s=100,
            contradictions={},
            verified={
                n: dict(
                    by="each shot alone" if shots > 1 else "a second copy",
                    counted=True,
                    launches=shots,
                    agrees=True,
                )
                for n in labels
            },
            kept={n: dict(beside=0, library_work=0) for n in labels},
        ),
    )
    if case["suite"] == "core" and case["index"] in (35, 38, 41, 44):
        r["spends"] = True
        r["in_place"] = {
            n: dict(
                peak_bytes=[100 * PAGE] * 3,
                errors=[0] * 3,
                plans={"peak": deepcopy(traces[n]["peak"])},
            )
            for n in labels
        }
    refresh_account(r)
    return r


def rows(manifest, device):
    return [
        dict(
            publicize(
                ordinary(),
                next(c for c in manifest["cases"] if c["id"] == k),
                manifest["order_seeds"][device][i][k],
            ),
            device=device,
            block=i + 1,
            id=k,
        )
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
        b[0]["public"]["routes"]["C"]["ms"] = [120.1] * 9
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
        b[3]["public"]["routes"]["C"]["errors"][8] = 2e-6
        result = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(result["passed"])
        self.assertGreaterEqual(len(result["problems"]), 4)

    def test_documented_timeouts_and_composition_floor(self):
        m = fixture()
        b = rows(m, "RTX4060")
        b[-1].update(status="timeout", reason="watchdog")
        b[0]["scored_elapsed_s"] = 181
        device = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertTrue(device["passed"])
        self.assertEqual(device["strict"]["hits"], 38)
        b[0]["scored_elapsed_s"] = 180
        b[-2].update(status="refused", reason="unsupported")
        device = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(device["passed"])
        self.assertEqual(device["strict"]["hits"], 38)


class TestRound(unittest.TestCase):
    case = dict(suite="core", index=1)

    def test_strict_all_starts_and_median_of_peaks(self):
        r = ordinary()
        unmodified = start(r, self.case)
        r["public"]["routes"]["C"]["peak_bytes"] = [
            101 * PAGE + 1,
            100 * PAGE,
            103 * PAGE,
        ]
        refresh_account(r)
        changed = start(r, self.case)
        starts = [changed, unmodified, unmodified]
        self.assertFalse(direction(starts, "strict")["hit"])
        self.assertFalse(direction(starts, "sensitivity")["hit"])
        self.assertFalse(direction(starts, "zero_allowance")["hit"])
        self.assertEqual(changed["peak_spread"], ["C"])

    def test_disqualify_over_cap_winner(self):
        r = ordinary()
        r["public"]["routes"]["K"].update(ms=[80] * 9, peak_bytes=[101 * PAGE + 1] * 3)
        refresh_account(r)
        out = start(r, self.case)
        self.assertTrue(out["strict"]["hit"])
        self.assertTrue(out["sensitivity"]["hit"])
        self.assertEqual(out["strict"]["winner"], "H")

    def test_malformed(self):
        for field in ("peak_bytes", "ms", "errors"):
            r = ordinary()
            r["public"]["routes"]["K"][field].pop()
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
            r["public"]["routes"]["G"]["errors"][0] = bad
            with self.assertRaises(ValueError):
                start(r, self.case)

    def test_noise_and_retirement(self):
        r = ordinary()
        r["public"]["routes"]["C"]["ms"] = [105] * 5 + [108] * 4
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


class TestEvidence(unittest.TestCase):
    case = dict(suite="core", index=1)

    def test_public_no_fallback_and_coverage(self):
        for spoil in (
            lambda r: r.pop("public"),
            lambda r: r["public"]["routes"].pop("G"),
            lambda r: r["public"]["routes"].update(extra=route(1)),
            lambda r: r["ways"].append(dict(name="omitted", state="eligible")),
            lambda r: r["expected_plans"].pop("G"),
            lambda r: r["public"]["plans"]["G"]["rounds"].__setitem__(4, ["wrong"]),
            lambda r: r["public"]["plans"]["G"]["warm"].pop(),
            lambda r: r["public"]["routes"]["C"]["errors"].pop(0),
            lambda r: r["public"]["against"].update(C="H"),
            lambda r: r["public"]["storage"]["H"].update(x=888),
            lambda r: r["public"]["resident_bytes"].pop("C"),
            lambda r: r["public"]["resident_bytes"].update(C=101 * PAGE),
            lambda r: r.update(scored_elapsed_s=99),
            lambda r: r.update(contaminated=True),
        ):
            r = ordinary()
            spoil(r)
            with self.assertRaises((ValueError, KeyError)):
                start(r, self.case)

    def test_ordinary_timing_used(self):
        r = ordinary()
        r["public"]["routes"]["C"]["ms"] = [200] * 9
        self.assertFalse(start(r, self.case)["strict"]["hit"])
        self.assertTrue(start(r, self.case, named_diagnostic=True)["strict"]["hit"])
        m = fixture()
        with self.assertRaises(ValueError):
            score(m, SHA, [], named_diagnostic=True)

    def test_public_seed(self):
        m = fixture()
        b = rows(m, "RTX4060")
        b[0]["public"]["order"][0].reverse()
        outcome = score(m, SHA, b, ("RTX4060",))["RTX4060"]
        self.assertFalse(outcome["passed"])
        self.assertIn("different public round order", str(outcome["problems"]))

    def test_grid_only_K_allowance(self):
        r = ordinary()
        r["public"]["routes"]["K"]["errors"][0] = 3e-6
        with self.assertRaises(ValueError):
            start(r, self.case)
        with self.assertRaises(ValueError):
            start(r, dict(suite="core", index=50))
        case = dict(suite="core", index=53)
        start(r, case)
        r["copy_error"] = 1e-6
        with self.assertRaises(ValueError):
            start(r, case)
        r["copy_error"] = 3e-6
        r["public"]["routes"]["C"]["errors"][0] = 3e-6
        with self.assertRaises(ValueError):
            start(r, case)

    def test_memory_boundaries_and_original_sensitivities(self):
        r = ordinary()
        for route_ in r["public"]["routes"].values():
            route_["peak_bytes"] = [50 * PAGE] * 3
        r["public"]["routes"]["C"]["peak_bytes"] = [51 * PAGE] * 3
        refresh_account(r)
        out = start(r, self.case)
        self.assertTrue(out["strict"]["hit"])
        self.assertFalse(out["zero_allowance"]["hit"])
        self.assertFalse(out["sensitivity"]["hit"])
        r["public"]["routes"]["C"]["peak_bytes"] = [51 * PAGE + 1] * 3
        refresh_account(r)
        self.assertFalse(start(r, self.case)["strict"]["hit"])
        r = ordinary()
        r["device_limit_bytes"] = r["cold_peak_bytes"] - 1
        r["card_bytes"] = r["baseline_bytes"] + r["device_limit_bytes"]
        r["watched"]["limit_bytes"] = r["device_limit_bytes"]
        refresh_account(r)
        self.assertFalse(start(r, self.case)["budget"])

    def test_aggregate_hard_boundary_and_raw_peaks(self):
        r = ordinary()
        r["shared_tables_and_code_bytes"] = r["device_limit_bytes"] - 100 * PAGE
        refresh_account(r)
        self.assertTrue(start(r, self.case)["budget"])
        r["shared_tables_and_code_bytes"] += 1
        refresh_account(r)
        out = start(r, self.case)
        self.assertFalse(out["budget"])
        self.assertFalse(out["strict"]["hit"])
        self.assertFalse(out["zero_allowance"]["hit"])
        self.assertFalse(out["sensitivity"]["hit"])

        # A normal's ordinary call still must fit, even when its measured
        # whole-normal in-place peak is what the relative cap uses.
        case = dict(suite="core", index=35)
        r = publicize(ordinary(), case, 0)
        limit = r["device_limit_bytes"]
        r["public"]["routes"]["C"]["peak_bytes"] = [limit + 1] * 3
        r["public"]["kept"]["C"]["beside"] = 1
        refresh_account(r)
        self.assertFalse(r["over_the_hard_limit"])
        self.assertFalse(start(r, case)["budget"])
        r = publicize(ordinary(), case, 0)
        r["in_place"]["G"]["peak_bytes"] = [limit + 1] * 3
        refresh_account(r)
        self.assertFalse(start(r, case)["budget"])

    def test_independent_watched_capacity(self):
        r = ordinary()
        r["watched"]["limit_bytes"] = r["watched"]["driver_peak_bytes"]
        r["watched"]["baseline_bytes"] = r["card_bytes"] - r["watched"]["limit_bytes"]
        self.assertTrue(start(r, self.case)["budget"])
        r["watched"]["limit_bytes"] -= 1
        r["watched"]["baseline_bytes"] += 1
        self.assertFalse(start(r, self.case)["budget"])

    def test_mandatory_witness_and_account(self):
        for spoil in (
            lambda r: r.update(instrumented=False),
            lambda r: r.update(inputs_unchanged=False),
            lambda r: r["public"]["contradictions"].update(C="wrong"),
            lambda r: r["public"]["verified"].pop("C"),
            lambda r: r["public"]["verified"]["C"].update(by="unverified"),
            lambda r: r["public"]["verified"]["C"].update(counted=1),
            lambda r: r["public"]["verified"]["C"].update(launches=True),
            lambda r: r["public"]["verified"]["C"].update(agrees=False),
            lambda r: r["public"]["kept"].pop("C"),
            lambda r: r.update(fft_plans_bytes=-1),
            lambda r: r["account"].update(C=r["account"]["C"] + 1),
            lambda r: r["highest"].update(bytes=0),
            lambda r: r.update(over_the_hard_limit=True),
            lambda r: r["watched"].update(limit_bytes=1),
        ):
            r = ordinary()
            spoil(r)
            with self.assertRaises((ValueError, KeyError)):
                start(r, self.case)

    def test_watched_and_first(self):
        for spoil in (
            lambda r: r.pop("watched"),
            lambda r: r["watched"].update(cold_state="warm"),
            lambda r: r["watched"].update(wisdom_empty=False),
            lambda r: r["watched"].update(error=2e-6),
            lambda r: r["watched"].update(hashes={"a": "b" * 64}),
            lambda r: r["first"].update(polled=True),
            lambda r: r["first"].update(plan=["wrong"]),
            lambda r: r.update(cold_peak_bytes=101 * PAGE),
            lambda r: r.update(warm_error=2e-6),
        ):
            r = ordinary()
            spoil(r)
            with self.assertRaises((ValueError, KeyError)):
                start(r, self.case)

    def test_in_place_mandatory_and_correct(self):
        case = dict(suite="core", index=35)
        r = publicize(ordinary(), case, 0)
        r["public"]["routes"]["C"]["peak_bytes"] = [400 * PAGE] * 3
        refresh_account(r)
        self.assertTrue(start(r, case)["strict"]["hit"])
        for spoil in (
            lambda r: r.pop("in_place"),
            lambda r: r["in_place"].pop("C"),
            lambda r: r["in_place"]["C"]["errors"].__setitem__(0, 2e-6),
            lambda r: r["in_place"]["H"]["peak_bytes"].pop(),
            lambda r: r["in_place"]["G"]["plans"]["peak"].__setitem__(1, ["wrong"]),
        ):
            bad = deepcopy(r)
            spoil(bad)
            with self.assertRaises((ValueError, KeyError)):
                start(bad, case)

    def test_alias_exact_plan(self):
        case = dict(suite="core", index=25)
        r = ordinary()
        r["routes"]["short / plan"] = r["routes"].pop("G")
        r["routes"]["given / plan"] = deepcopy(r["routes"]["short / plan"])
        r["generated"] = ["short / plan", "given / plan"]
        r["listed"] = list(r["routes"])
        r["rules"] = "short / plan"
        r = publicize(r, case, 0)
        public = r["public"]
        r["expected_plans"]["short / plan"] = r["expected_plans"]["given / plan"].copy()
        for k in (
            "routes",
            "plans",
            "against",
            "storage",
            "resident_bytes",
            "kept",
            "verified",
        ):
            public[k].pop("short / plan")
        public["setup_order"].remove("short / plan")
        public["refused"] = {"short / plan": "no short form"}
        public["aliases"] = {"short / plan": "given / plan"}
        rng = random.Random(2)
        labels = sorted(public["routes"])
        public["order"] = [rng.sample(labels, len(labels)) for _ in range(9)]
        refresh_account(r)
        self.assertTrue(start(r, case)["strict"]["hit"])
        r["expected_plans"]["short / plan"] = ["not the same"]
        with self.assertRaises(ValueError):
            start(r, case)

    def test_all_shots_checked(self):
        case = dict(suite="composition", index=1, group="motion", shots=3)
        r = publicize(ordinary(), case, 0)
        start(r, case)
        r["public"]["plans"]["G"]["rounds"][0].pop()
        with self.assertRaises(ValueError):
            start(r, case)

    def test_zero_reference(self):
        r = ordinary()
        r["public"]["reference_norms"] = {"C": 0.0, "H": 0.0}
        r.update(first_max_abs=0, warm_max_abs=0)
        r["watched"]["max_abs"] = 0
        start(r, self.case)
        r["public"]["routes"]["G"]["max_abs"] = 1e-12
        with self.assertRaises(ValueError):
            start(r, self.case)

    def test_structural_rule_absence_only(self):
        r = ordinary()
        r.update(
            rules=None,
            rules_absent_reason="structurally absent",
            rules_structurally_absent=True,
        )
        start(r, self.case)
        r["rules_structurally_absent"] = False
        with self.assertRaises(ValueError):
            start(r, self.case)
