"""Small independent fixtures for the offline development decision audit."""

import unittest
from types import SimpleNamespace

from bench.schedule_decisions import replay


class Decisions(unittest.TestCase):
    def setUp(self):
        self.policy = SimpleNamespace(
            leading=lambda costs: [min(costs, key=costs.get)],
            near=lambda costs: sorted(costs, key=costs.get),
            MANY=4,
            extension=lambda: SimpleNamespace(
                taken=lambda times, held: held.index(min(held))
            ),
        )
        self.chosen = "short: P / planes"
        self.order = [self.chosen, "kernels"]
        times = {"kernels": 1.0, self.chosen: 1.02}
        self.told = dict(
            level="plan",
            parent="passes",
            case=["op"],
            selected=self.chosen,
            trial_ms=times,
            decision="memory",
            candidates=[],
        )
        self.row = dict(
            told=self.told,
            shortlist=self.order,
            memory_limit_of_the_choice=10,
            expected_plans={},
            ways=[],
            **{k: self.told[k] for k in ("trial_ms", "selected", "decision")},
        )
        self.add("P", 8, 0.0012, "eligible", None)
        self.add("Q", 10, 0.0014, "refused", "not among the first")
        self.add("R", 20, 0.0007, "refused", "over the limit of memory")
        self.add("S", None, None, "not_representable", "plane too large")
        self.told["candidates"].append(
            dict(
                name="kernels",
                state="eligible",
                reason=None,
                work_bytes=64 << 20,
                predicted_s=0.001,
            )
        )
        alias = "given / P / planes"
        self.row["ways"].append(dict(self.row["ways"][0], name=alias))
        self.row["expected_plans"][alias] = ["plan #1"]

    def add(self, plan, work, cost, state, reason):
        name = plan + " / planes"
        c = dict(
            name="short: " + name,
            state=state,
            reason=reason,
            work_bytes=work,
            predicted_s=cost,
            moved_bytes=work,
            launches=1,
        )
        self.told["candidates"].append(c)
        forced = "short / " + name
        self.row["ways"].append(
            dict(c, name=forced, state="not_compiled" if work is None else "eligible")
        )
        self.row["expected_plans"][forced] = ["plan #1"]

    def test_passes_and_separate_route(self):
        counts = replay(self.row, self.policy)
        for k in (
            "structural refusals",
            "workspace refusals",
            "ranking refusals",
            "kernels above pass limit",
            "shortlists replayed",
            "duplicate forms",
            "full table matches",
            "memory choices",
        ):
            self.assertEqual(counts[k], 1, k)
        self.assertNotIn("final subset unknown", counts)
        self.policy.MANY = 1
        self.assertEqual(replay(self.row, self.policy)["final subset unknown"], 1)

    def test_refusals(self):
        for i in [1, 2, 3]:
            c = self.told["candidates"][i]
            reason = c["reason"]
            c["reason"] = "other"
            with self.assertRaises(ValueError):
                replay(self.row, self.policy)
            c["reason"] = reason

    def test_distinct_routes(self):
        self.row["expected_plans"]["given / P / planes"] = ["plan #2"]
        with self.assertRaisesRegex(ValueError, "independent named route"):
            replay(self.row, self.policy)

    def test_limits_and_order(self):
        self.row["memory_limit_of_the_choice"] = 9
        with self.assertRaisesRegex(ValueError, "workspace exclusion"):
            replay(self.row, self.policy)
        self.row["memory_limit_of_the_choice"] = 10
        self.told["candidates"][0]["predicted_s"] = 0.0008
        with self.assertRaisesRegex(ValueError, "trial order"):
            replay(self.row, self.policy)

    def test_choice(self):
        self.row["selected"] = self.told["selected"] = "kernels"
        with self.assertRaisesRegex(ValueError, "different winner"):
            replay(self.row, self.policy)

    def test_missing_shortlist(self):
        self.row.update(shortlist=[], memory_limit_of_the_choice=None)
        with self.assertRaisesRegex(ValueError, "missing shortlist"):
            replay(self.row, self.policy)
        self.row["launches_of_shots"] = {}
        counts = replay(self.row, self.policy)
        self.assertEqual(counts["shot shortlist unknown"], 1)
        self.assertNotIn("shortlists replayed", counts)

    def test_absence(self):
        absent = dict(trial_ms={}, decision=None, selected=None)
        self.told.update(absent)
        self.row.update(absent, shortlist=[], ways=[])
        self.assertEqual(replay(self.row, self.policy), {"no pass decision": 1})
