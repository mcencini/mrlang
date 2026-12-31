"""The cache slot can outlive a measurement, even in one second."""

import unittest
from types import SimpleNamespace

from bench.schedule_origin import reconcile, replay_finalists
from bench.schedule_trace import decision


class TestOrigin(unittest.TestCase):
    def setUp(self):
        self.origin = dict(wisdom_key="a" * 24, trial_id="b" * 32, libraries="c" * 16)
        self.cold = dict(
            level="plan",
            parent="passes",
            case=[["FFT", [8], [8]]],
            origin=self.origin,
            decision="memory",
            selected="a",
            shortlist=["a", "b", "c"],
            trial_ms={"a": 1.010012, "b": 1.0},
            candidates=[
                dict(name=n, state="eligible", predicted_s=0.00123456) for n in "abc"
            ]
            + [
                dict(name="d", state="refused", reason="over budget", predicted_s=0.001)
            ],
        )
        self.hit = dict(
            self.cold,
            decision="wisdom",
            shortlist=None,
            trial_ms={},
            skip_reason="remembered choice",
            candidates=[dict(name="a", state="eligible", predicted_s=None)],
        )
        self.entry = dict(
            what="passes",
            machine="cpu",
            when=42,
            pick="a",
            trial_id=self.origin["trial_id"],
            libraries=self.origin["libraries"],
            ms={"a": 1.01, "b": 1},
            predicted_ms=dict.fromkeys("abc", 1.2346),
        )

    def saved(self, **changes):
        return dict(
            format=1, winners={self.origin["wisdom_key"]: dict(self.entry, **changes)}
        )

    def test_select_by_trial_even_if_slot_time_and_winner_match(self):
        newer = self.saved(trial_id="0" * 32)
        report = reconcile(self.cold, self.hit, [newer, self.saved(), self.saved()])
        self.assertEqual(report["untimed"], ["c"])
        self.assertEqual(report["timed_ms"], self.cold["trial_ms"])
        self.assertEqual(report["policy"], "memory")
        with self.assertRaisesRegex(ValueError, "missing"):
            reconcile(self.cold, self.hit, [newer])

    def test_conflicting_archives(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            reconcile(self.cold, self.hit, [self.saved(), self.saved(pick="b")])

    def test_legacy_and_foreign_origins(self):
        for field in self.origin:
            for replacement in [None, "1" * len(self.origin[field])]:
                origin = self.origin | {field: replacement}
                with (
                    self.subTest(field=field, replacement=replacement),
                    self.assertRaises(ValueError),
                ):
                    reconcile(self.cold, dict(self.hit, origin=origin), [self.saved()])

    def test_archive_disagreement(self):
        for changes in [
            dict(what="blocks"),
            dict(libraries="a" * 16),
            dict(pick="b"),
            dict(ms={"a": 1.0101, "b": 1}),
            dict(ms={"a": 1.01, "b": True}),
            dict(predicted_ms=dict.fromkeys("ab", 1.2346)),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                reconcile(self.cold, self.hit, [self.saved(**changes)])

    def test_forced_missing_or_mixed_evidence(self):
        for cold, hit in [
            (self.cold, dict(self.hit, case="other")),
            (self.cold, dict(self.hit, shortlist=["a"])),
            (self.cold, dict(self.hit, trial_ms={"a": 1})),
            (self.cold, dict(self.hit, decision="forced")),
            (dict(self.cold, shortlist=None), self.hit),
            (dict(self.cold, trial_ms={}), self.hit),
        ]:
            with self.assertRaises(ValueError):
                reconcile(cold, hit, [self.saved()])

    def test_rounds_survive_sorted_wisdom_and_ties(self):
        # The preliminary-only c looks faster than either finalist.
        cold = dict(
            self.cold,
            shortlist=list("bac"),
            preliminary_ms={"a": 0.4, "b": 0.4, "c": 0.51},
            trial_ms={"a": 1.010012, "b": 1, "c": 0.51},
            finalists=list("ba"),
        )
        for c in cold["candidates"]:
            c["work_bytes"] = 0 if c["name"] == "a" else 64 << 20
        entry = dict(
            shortlist=list("bac"),
            preliminary_ms=cold["preliminary_ms"],
            finalists=list("ba"),
            ms={"a": 1.01, "b": 1, "c": 0.51},
        )
        result = reconcile(cold, self.hit, [self.saved(**entry)])
        self.assertEqual(result["finalists"], list("ba"))
        policy = SimpleNamespace(
            MANY=2,
            near=list,
            extension=lambda: SimpleNamespace(taken=lambda t, w: w.index(0)),
        )
        self.assertEqual(replay_finalists(cold, policy), "a")
        with self.assertRaisesRegex(ValueError, "final trial order"):
            replay_finalists(dict(cold, finalists=list("ab")), policy)
        with self.assertRaisesRegex(ValueError, "memory decision"):
            replay_finalists(dict(cold, decision="trial"), policy)
        for change in (
            dict(shortlist=list("abc")),
            dict(finalists=list("ab")),
            dict(preliminary_ms={"a": 0.4, "b": 0.5, "c": 0.51}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconcile(cold, self.hit, [self.saved(**(entry | change))])

    def test_round_coverage(self):
        cold = dict(self.cold, preliminary_ms={}, finalists=["a", "b"])
        result = decision(cold)
        self.assertEqual(result["finalists"], ["a", "b"])
        for change in (
            dict(finalists=[]),
            dict(finalists=["a", "a"]),
            dict(finalists=["b"]),
            dict(finalists=["b", "a"]),
            dict(preliminary_ms=None),
            dict(preliminary_ms={"a": 1}),
            dict(preliminary_ms={"a": 0, "b": 1}),
            dict(preliminary_ms={"a": 1, "b": 0.2}, finalists=["a"]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                decision(cold | change)
        with self.assertRaises(ValueError):
            decision(dict(self.hit, preliminary_ms={}, finalists=["a"]))
        with self.assertRaisesRegex(ValueError, "no recorded finalists"):
            replay_finalists(self.cold, None)

    def test_separate_screening_loss(self):
        row = dict(
            self.cold,
            decision="trial",
            trial_ms={"a": 1, "b": 2, "c": 0.7},
            preliminary_ms={"a": 0.2, "b": 0.4, "c": 0.7},
            finalists=["a", "b"],
        )
        report = decision(row, {"a": [3], "b": [2], "c": [1]})
        self.assertEqual(report["screening_loss"], 1)
        self.assertEqual(report["selection_loss"], 0.5)
        self.assertEqual(report["time_gap"], 2)
        incomplete = decision(row, {"a": [3], "b": [2]})
        self.assertIsNone(incomplete["screening_loss"])
        self.assertEqual(incomplete["selection_loss"], 0.5)
