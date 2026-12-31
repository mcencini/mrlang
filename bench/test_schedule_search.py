"""Offline search tests. PR measurements are fixed witnesses, never dispatch rules."""

import functools
import itertools
import random
import unittest

from bench.schedule_search import native_candidates, retention, search


class NativeCandidates(unittest.TestCase):
    def test_only_declared_eligible_rows(self):
        unknown = dict(name="lines", state="eligible", predicted_s=None)
        first = dict(name="plain", state="eligible", predicted_s=0.1)
        second = dict(name="blocks", state="eligible", predicted_s=0.1)
        rows = [unknown, dict(name="fast", state="over_budget"), first, second]

        def score(row):
            return row["predicted_s"]

        self.assertEqual(native_candidates(rows), [unknown, first, second])
        ranked = native_candidates(rows, score=score)
        self.assertEqual(ranked, [first, second, unknown])
        self.assertEqual(native_candidates(rows, score=score, limit=1), [first])
        forced = native_candidates(rows, force="lines", score=self.fail, limit=1)
        self.assertEqual(forced, [unknown])
        self.assertEqual(native_candidates([unknown], score=score, limit=1), [unknown])

    def test_force_refuses_ineligible_ambiguous_or_missing(self):
        one = dict(name="lines", state="eligible")
        for state in ("illegal", "not_representable", "not_compiled", "over_budget"):
            rows = [dict(name="lines", state=state)]
            self.assertEqual(native_candidates(rows), [])
            with self.assertRaises(ValueError):
                native_candidates(rows, force="lines")
        for rows in ([], [one, one], [dict(one, name="lines/2")]):
            with self.assertRaises(ValueError):
                native_candidates(rows, force="lines")

    def test_bad_trace_or_ranking(self):
        row = dict(name="lines", state="eligible")
        for bad in (None, {}, dict(row, state="maybe"), dict(row, name=" ")):
            with self.assertRaises(ValueError):
                native_candidates([row, bad], force="lines")
        for opts in ({"limit": 0}, {"score": lambda s: float("nan")}):
            with self.assertRaises(ValueError):
                native_candidates([row], **opts)


class ScheduleSearch(unittest.TestCase):
    def test_repeated_real_weight_guard_and_deduplication(self):
        # #332: a repeated real weight can become one square. Different
        # spellings of a square have the same continuation in this fixture.
        axes = {"weight": ["pair", "square", "squared", "pair"], "fuse": [False, True]}

        def key(s):
            return s["weight"] != "pair", s.get("fuse")

        def legal(s):
            square, fuse = key(s)
            return (not square or same_real_weight) and (not fuse or square)

        for same_real_weight in (False, True):
            plans = search(
                axes, lambda s: int(not s.get("fuse")), legal=legal, canonical=key
            )
            self.assertEqual(len(plans), 3 if same_real_weight else 1)
            self.assertEqual(plans[0]["fuse"], same_real_weight)

    def test_reduction_diversity_survives_misleading_prefix_score(self):
        # #372: A40 partial Fourier, 8 coils, ms for global, sum, sum + image.
        # Prefix costs are synthetic and intentionally favor global storage.
        axes = {"tile": [1, 2, 4], "place": ["global", "sum", "both"], "unroll": [1, 2]}

        def score(s, times):
            i = axes["place"].index(s.get("place", "global"))
            if "unroll" not in s:
                return 10 * i + s["tile"]
            return times[i] + (s["tile"] - 1) + (s["unroll"] - 1)

        for times, expected in [
            ([4.46, 3.32, 3.74], "sum"),
            ([10.75, 8.11, 7.19], "both"),
        ]:
            cost = functools.partial(score, times=times)
            oracle = search(axes, cost, legal=lambda s: True)
            greedy = search(axes, cost, legal=bool, width=3)
            diverse = search(
                axes, cost, legal=bool, width=3, family=lambda s: s.get("place")
            )
            self.assertEqual(oracle[0]["place"], expected)
            self.assertEqual(diverse[0], oracle[0])
            self.assertNotEqual(greedy[0], oracle[0])

    def test_boundary_after_legality_and_compiler_feedback(self):
        # #402 spill store/load bytes on sm_80. The tile cliff is synthetic.
        spills = {"branch": 2372 + 3800, "divisions": 16 + 20}
        axes = {"tile": [1, 2, 4, 8, 12, 16], "form": list(spills)}

        def score(s):
            if "form" not in s:
                return s["tile"]
            return spills[s["form"]] + abs(s["tile"] - 8)

        opts = dict(legal=lambda s: s["tile"] != 12)
        oracle = search(axes, score, **opts)
        pruned = search(axes, score, width=3, **opts)
        repaired = search(axes, score, width=3, cliffs={"tile": [8]}, **opts)
        self.assertNotEqual(pruned[0], oracle[0])
        self.assertEqual(repaired[0], {"tile": 8, "form": "divisions"})
        self.assertEqual(repaired[0], oracle[0])
        self.assertEqual({s["tile"] for s in repaired}, {1, 8, 16})

    def test_small_random_spaces_against_cartesian_product(self):
        rng = random.Random(412)
        for _ in range(50):
            names = ("rows", "batch", "unroll")
            axes = {name: range(1, rng.randint(3, 7)) for name in names}
            budget = rng.randint(3, 40)
            calls = []

            def legal(s, budget=budget):
                return s["rows"] * s.get("batch", 1) * s.get("unroll", 1) <= budget

            def score(s, calls=calls):
                calls.append(s)
                return -sum(s.values())

            product = [
                dict(zip(axes, row, strict=True))
                for row in itertools.product(*axes.values())
            ]
            oracle = [s for s in product if legal(s)]
            actual = search(axes, score, legal=legal)
            self.assertEqual(len(actual), len(oracle))
            self.assertCountEqual(actual, oracle)
            best = max(sum(s.values()) for s in oracle)
            self.assertEqual(sum(actual[0].values()), best)
            calls.clear()
            bounded = search(axes, score, legal=legal, width=3)
            self.assertLessEqual(len(calls), 3 * sum(map(len, axes.values())))
            self.assertLessEqual(len(bounded), 3)
            self.assertTrue(all(s in oracle for s in bounded))

    def test_empty_invalid_and_tied(self):
        axes = {"tile": [4, 2, 8]}
        self.assertEqual(search(axes, lambda s: 0, legal=lambda s: False), [])
        self.assertEqual(search(axes, lambda s: 0, legal=bool, width=1), [{"tile": 4}])
        for options in ({"width": 0}, {"width": True}, {"cliffs": {"oops": [3]}}):
            with self.assertRaises(ValueError):
                search(axes, lambda s: 0, legal=bool, **options)
        with self.assertRaises(ValueError):
            search(axes, lambda s: float("nan"), legal=bool)


class NativeRetention(unittest.TestCase):
    def test_workspace_neighbors_and_fallback(self):
        rows = [
            dict(name=str(i), state="eligible", work_bytes=w)
            for i, w in enumerate([20, 2, 4, 8, 8, 15, None])
        ]
        rows[5]["state"] = "over_budget"

        for policy in ("greedy", "exact"):
            study = retention(
                rows,
                fallback="6",
                width=4,
                pressure={"work_bytes": [7]},
                policy=policy,
            )
            self.assertEqual(study["retained"], ["6", "1", "2", "3"])
            self.assertEqual(study["covered"], study["available"])
        for bad in (dict(width=0), dict(width=2, pressure={"work_bytes": [-1]})):
            with self.assertRaises(ValueError):
                retention(rows, fallback="0", **bad)
        with self.assertRaises(ValueError):
            retention(rows, width=2, fallback="5")

    def test_exact_cover_exposes_greedy_miss(self):

        rows = [
            dict(name=name, state="eligible", features=features)
            for name, features in zip("abcd", ["", "1234", "125", "346"], strict=True)
        ]
        opts = dict(fallback="a", width=3, structure=lambda r: r["features"])
        greedy = retention(rows, **opts)
        exact = retention(rows, policy="exact", **opts)
        self.assertEqual(greedy["retained"], ["a", "b", "c"])
        self.assertEqual(greedy["covered"], 5)
        self.assertEqual(exact["retained"], ["a", "c", "d"])
        self.assertEqual(exact["covered"], 6)
        self.assertEqual(exact["available"], 6)
        self.assertEqual(exact["subsets"], 3)

    def test_limit_and_incomplete_pressure(self):
        rows = [dict(name=str(i), state="eligible") for i in range(24)]
        opts = dict(fallback="5", width=12, pressure={"work_bytes": [0]})
        study = retention(rows, **opts)
        self.assertEqual(study["available"], 0)
        self.assertEqual(study["retained"][1], "0")
        with self.assertRaises(ValueError):
            retention(rows, policy="exact", **opts)
        rows[-1]["work_bytes"] = False
        with self.assertRaises(ValueError):
            retention(rows, **opts)
