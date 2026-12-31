"""The cache slot can outlive a measurement, even in one second."""

import unittest

from bench.schedule_origin import reconcile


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
