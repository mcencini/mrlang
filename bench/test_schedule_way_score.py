"""Named executions sharing a plan must remain distinct."""

import copy
import unittest

from bench.schedule_rank import cross_fit
from bench.schedule_way_score import prepare, shortlist, study


def trace(seed):
    shape = [4, 6, 8 + seed]
    candidates = [
        dict(
            name=f"3d 2*[round1] / {way}",
            state="eligible",
            moved_bytes=512,
            work_bytes=128,
            passes=2,
            parts=2,
            launches=2,
        )
        for way in ("passes", "parts", "strips", "coils")
    ]
    return dict(
        level="plan",
        automatic=dict(ms=[3, 4, 5]),
        case=dict(seed=seed, input=shape, output=shape, threads=1),
        parent="cpu",
        candidates=candidates,
        selected=candidates[0]["name"],
        evaluation_ms={c["name"]: [4 - i] * 3 for i, c in enumerate(candidates)},
        wrong_results={},
        trial_ms={},
        decision="formula",
        skip_reason="test",
    )


class Named(unittest.TestCase):
    def test_shortlist(self):
        self.assertEqual(shortlist("d", list("abcd")), list("dab"))
        self.assertEqual(shortlist("d", list("da")), list("da"))

    def test_suffix_and_oracle(self):
        data = [trace(i) for i in range(6)]
        repeat = copy.deepcopy(data)
        for row in repeat:
            row["case"]["order_seed"] = 1000 + row["case"]["seed"]
        output = study(data, repeat, trials=1)
        self.assertEqual(output["repeat_split"]["bytes_trial"]["max_loss"], 1)
        with self.assertRaises(ValueError):
            study(data, repeat, trials=2)
        self.assertEqual(output["retained"], 18)
        self.assertEqual(output["pruned_products"], 6)
        for side in ("grouped", "repeat"):
            result = output[side]
            self.assertEqual(result["native"]["max_loss"], 3)
            self.assertEqual(result["bytes_oracle"]["max_loss"], 1)
            self.assertEqual(result["pair_oracle"]["max_loss"], 0)
            self.assertEqual(result["pair"]["max_loss"], 0)

    def test_no_spatial_leakage(self):
        data = [trace(i) for i in range(6)]
        other = trace(8)
        other["case"].update(input=[6, 8, 4], output=[6, 8, 4])
        data.append(other)
        first = cross_fit(prepare(data))
        for row in (data[0], other):
            row["evaluation_ms"][row["selected"]] = [0.01] * 3
        second = cross_fit(prepare(data))
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[0], second[8])

    def test_changed_repeat(self):
        data = [trace(i) for i in range(6)]
        repeat = copy.deepcopy(data)
        repeat[0]["candidates"][0]["work_bytes"] += 1
        with self.assertRaises(ValueError):
            study(data, repeat)

    def test_incomplete_or_inconsistent(self):
        for change in (dict(passes=1), dict(parts=1), dict(launches=3)):
            row = trace(1)
            row["candidates"][0].update(change)
            with self.assertRaises(ValueError):
                prepare([row])
        row = trace(1)
        row["wrong_results"][row["selected"]] = "numerical mismatch"
        with self.assertRaises(ValueError):
            prepare([row])
