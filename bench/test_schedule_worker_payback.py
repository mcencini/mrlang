"""Payback requires measured savings beyond the entire selected trial block."""

import json
import unittest

from bench.schedule_worker_payback import DATA, account, admit, read, study


class WorkerPayback(unittest.TestCase):
    def test_hurdle(self):
        self.assertTrue(admit(0.18, 1000))
        self.assertFalse(admit(0.18, 999))

    def test_archived_blocks(self):
        rows = list(study())
        self.assertEqual(len(rows), 20)
        for row in rows:
            self.assertEqual(row["products"], 62)
            clear, gated, oracle = (
                row["rules"][k] for k in ("clear", "gated", "oracle")
            )
            self.assertEqual(clear["wall_ms"], oracle["wall_ms"])
            self.assertGreaterEqual(oracle["net_ms"], clear["net_ms"])
            self.assertLessEqual(gated["wall_ms"], clear["wall_ms"])
            if row["calls"] == 40:
                self.assertEqual(gated["tuned"], 0)
                self.assertEqual(oracle["repaid"], 0)

    def test_charge_failed_search(self):
        with (DATA / "cpu-worker-timer-0.jsonl").open() as f:
            row = json.loads(next(f))
        key = row["case"]["seed"]
        a, b = ({key: read(4, i)[key]} for i in (0, 1))
        block = row["trials"]["fixed"]
        # No plan can gain on the first. Even the oracle pays for search.
        for samples in b[key]["evaluation_ms"].values():
            samples[:] = [1.0] * 11
        result = account([row], a, b, "fixed", 1)
        self.assertEqual(result["clear"]["net_ms"], -block["wall_ms"])
        self.assertEqual(result["oracle"]["repaid"], 0)
        self.assertEqual(result["gated"]["net_ms"], 0)
        with self.assertRaises(ValueError):
            account([row], a, b, "fixed", 0)
        block["wall_ms"] = float("nan")
        with self.assertRaises(ValueError):
            account([row], a, b, "fixed", 1)
