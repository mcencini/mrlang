"""Only fabricated case identities and times, no MRLang runtime."""

import unittest
from copy import deepcopy

from bench.schedule_integrity import audit


def fixture():
    frozen = dict(
        commit="build",
        card="synthetic",
        groups_sha256="groups",
        script_sha256="runner",
        libraries_sha256={"lib": "binary"},
    )
    cases = [dict(group="example", ordinal=i, way="A", subset=True) for i in range(2)]
    draws = [dict(size=4, coils=i, seed=7) for i in (1, 2)]
    manifest = dict(frozen=frozen, cases=cases, draws=draws)
    records = []
    for draw in draws:
        header = dict(about="run", frozen=True, cases=cases, **draw, **frozen)
        rows = []
        for case in cases:
            rows.append(
                dict(
                    **case,
                    **draw,
                    run={"commit": "build"},
                    elapsed_s=180,
                    unresolved=False,
                    wisdom_before={"file": False, "winners": 0},
                    used_wisdom=False,
                    first={"off": 0.0},
                    off=0.0,
                    rules_way="plan",
                    rules_peak_bytes=32,
                    peak_bytes=32,
                    by_hand_peak_bytes=32,
                    every_way=dict(
                        selected="plan",
                        controls={"unforced": {"peak_bytes": 32, "ms": [3] * 9}},
                        enumeration_complete=True,
                        wrong_results={},
                        candidates=[dict(name="plan", state="eligible", peak_bytes=32)],
                        evaluation_ms={"plan": [3] * 9},
                        off={"plan": 0.0},
                    ),
                    ms={"plain call": 2, "by hand": 1, "plan": 3},
                    rounds_ms={"plain call": [2] * 9, "by hand": [1] * 9},
                    timing_order=dict(
                        names=["plain call", "plan", "by hand", "unforced"],
                        rounds=[[0, 1, 2, 3] for _ in range(9)],
                    ),
                )
            )
        records.append([header, *rows, dict(about="end", rows=2, missing=[])])
    return manifest, deepcopy(records)


class Integrity(unittest.TestCase):
    def test_complete_even_if_slow(self):
        manifest, files = fixture()
        self.assertEqual(audit(manifest, files), {"expected": 4, "flagged": []})

    def test_duplicate_rows_files_and_missing_draw(self):
        manifest, files = fixture()
        for bad in ([files[0]], files * 2, [files[0], files[0]]):
            with self.assertRaises(ValueError):
                audit(manifest, bad)
        files[0][2] = files[0][1]
        with self.assertRaises(ValueError):
            audit(manifest, files)

    def test_header_cannot_redefine_the_suite(self):
        for key in ("cases", "script_sha256", "libraries_sha256", "card", "seed"):
            manifest, files = fixture()
            files[0][0][key] = "changed"
            with self.assertRaises(ValueError):
                audit(manifest, files)
        manifest, files = fixture()
        manifest["cases"][1].update(ordinal=0, subset=False)
        with self.assertRaises(ValueError):
            audit(manifest, files)

    def test_no_warm_repair_of_cold_image(self):
        manifest, files = fixture()
        row = files[0][1]
        row.update(first={"off": 4e-6}, off=3e-6, off_same_encoding=1e-6)
        issues = audit(manifest, files)["flagged"]
        self.assertEqual(
            issues[0]["problems"], ["first distance unresolved or incorrect"]
        )
        row["first"]["off_same_encoding"] = 1e-6
        self.assertFalse(audit(manifest, files)["flagged"])

    def test_missing_peak_and_timeout_are_visible(self):
        manifest, files = fixture()
        files[0][1].update(rules_peak_bytes=None, elapsed_s=181)
        files[1][1]["stopped"] = "fixture"
        result = audit(manifest, files)
        self.assertEqual(result["expected"], 4)
        one, two = result["flagged"]
        self.assertIn("elapsed", one["problems"])
        self.assertIn("missing or invalid peak", one["problems"])
        self.assertEqual(two["problems"], ["stopped"])

    def test_malformed_timing_evidence(self):
        for change in (
            lambda r: r["timing_order"]["rounds"][0].append(2),
            lambda r: r["ms"].update(plan=4),
            lambda r: r["rounds_ms"]["by hand"].pop(),
            lambda r: r["every_way"]["evaluation_ms"].clear(),
            lambda r: r["every_way"]["evaluation_ms"].update(plan=[float("nan")] * 9),
        ):
            manifest, files = fixture()
            change(files[0][1])
            with self.assertRaises(ValueError):
                audit(manifest, files)
