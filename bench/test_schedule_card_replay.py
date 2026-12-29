"""The recorded plan signature is independent of the observed time."""

import json
import unittest

from bench.schedule_card_replay import key, match
from bench.schedule_score import DATA
from bench.schedule_score_transfer import replay, restrict


class CardReplay(unittest.TestCase):
    def test_recorded_signatures(self):
        def read(name):
            return list(map(json.loads, (DATA / name).read_text().splitlines()))

        rows = read("a40-predictions.jsonl")
        by_key = {key(row): row for row in rows}
        manifest = read("a40-plan-counts.jsonl")
        self.assertEqual(len(by_key), 90)
        self.assertEqual(len(set(map(key, manifest))), 88)
        for record in manifest:
            row = by_key[key(record)]
            form, name, ms = match(row, record)
            self.assertGreater(ms, 0)
            self.assertTrue(name)
            with self.assertRaises(ValueError):
                match(row, dict(record, moved_bytes=-1))
            plans = row["forms"][form]
            with self.assertRaises(ValueError):
                match(dict(row, forms={"a": plans, "b": plans}), record)

    def test_cost_of_one_application(self):
        counts = dict(
            parts=4, passes=4, moved_bytes=512, launches=1, execution="planes"
        )
        plan = dict(counts, name="p", chosen=True, predicted_s=0.01, planes_s=0.002)
        row = dict(forms={"given": [plan]}, generated_s=0.0001)
        self.assertAlmostEqual(match(row, counts)[2], 2.1)
        self.assertAlmostEqual(match(row, dict(counts, execution="launches"))[2], 10.1)
        plan["planes_s"] = None
        with self.assertRaises(ValueError):
            match(row, counts)

    def test_transfer_scope(self):
        data = json.loads((DATA / "cpu-pass-predictions.json").read_text())
        plans = {int(k): v for k, v in data.items()}
        self.assertEqual(sum(map(len, plans.values())), 334)
        for label in ("four", "named"):
            for run in (1, 2):
                result = replay(plans, label, run)
                self.assertEqual(result["all"]["predicted_loss"]["evaluated"], 128)
        with (DATA / "cpu-named-1.jsonl").open() as stream:
            row = json.loads(next(stream))
        for change in (
            dict(wrong_results=None),
            dict(enumeration_complete=False),
            dict(no_reference=True),
        ):
            with self.assertRaises(ValueError):
                restrict(dict(row, **change), plans[row["case"]["seed"]])
        with self.assertRaises(ValueError):
            restrict(row, plans[row["case"]["seed"]] * 2)
