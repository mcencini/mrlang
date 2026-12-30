"""Timing-free traversal alternatives and paid opposite-process controls."""

import unittest

from bench.schedule_worker_ties import pick, replay, study


def fixture(parts=4):
    names = [f"3d {parts}*[round1] / {way}" for way in ("strips", "parts")]
    return dict(
        case=dict(seed=1, threads=4, input=[2, 2, 16, 12, 1]),
        shortlist=names,
        candidates={
            n: dict(
                parts=parts,
                passes=parts,
                launches=parts,
                moved_bytes=512,
                work_bytes=8,
                image_error=0,
            )
            for n in names
        },
        evaluation_ms={names[0]: [1.0] * 11, names[1]: [2.0] * 11},
    )


class WorkerTies(unittest.TestCase):
    def test_blind_harm_and_workspace_ceiling(self):
        row = fixture()
        base, alternate = row["shortlist"]
        result = replay([row])
        self.assertEqual(result["harms"], 1)
        self.assertEqual(result["saved_40_ms"], -40)
        plans = row["candidates"]
        plans[alternate]["work_bytes"] = 9
        self.assertEqual(pick(base, plans, row["case"]), base)
        self.assertEqual(pick(base, plans, row["case"], spare_bytes=1), alternate)
        with self.assertRaises(ValueError):
            pick(base, plans, row["case"], spare_bytes=True)
        del plans[alternate]
        self.assertEqual(pick(base, plans, row["case"]), base)

    def test_team_size_and_invalid_evidence(self):
        self.assertEqual(replay([fixture(3)])["changed"], {})
        self.assertEqual(replay([fixture(3)], match_team=False)["harms"], 1)
        for field, value in (
            ("image_error", 2e-5),
            ("work_bytes", -1),
            ("moved_bytes", 42),
            ("state", "unavailable"),
        ):
            row = fixture()
            row["candidates"][row["shortlist"][1]][field] = value
            with self.assertRaises(ValueError):
                replay([row])
        row = fixture()
        with self.assertRaises(ValueError):
            replay([row, row])
        row["evaluation_ms"][row["shortlist"][1]].pop()
        with self.assertRaises(ValueError):
            replay([row])

    def test_recorded_controls(self):
        rows = list(study())
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["both"]["products"] for r in rows], [128] * 2 + [62] * 8)
        for r in rows:
            result = r["both"]
            self.assertEqual(set(result["changed"]), {43217, 43325})
            self.assertEqual(result["within"], result["before"] + 2)
            for x in result["changed"].values():
                self.assertEqual(x["extra_bytes"], 0)
                self.assertLess(x["ratio"], 1)
                self.assertGreaterEqual(x["wins"], 7)
            for arm in r.get("paid", {}).values():
                self.assertEqual(arm["oracle"]["tuned"], 2)
                self.assertLess(arm["oracle"]["net_ms"], 0)
                self.assertAlmostEqual(
                    arm["oracle"]["net_ms"] + arm["oracle"]["wall_ms"],
                    result["saved_40_ms"],
                )
        for rule in ("equal_work", "team"):
            self.assertGreater(max(r[rule]["harms"] for r in rows), 0)
