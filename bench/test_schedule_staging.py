"""Check storage and timing coverage without assuming a performance ordering."""

import json
import math
import os
import unittest
from pathlib import Path

from bench import schedule_staging as staging


class StagingTest(unittest.TestCase):
    def check_run(self, row, *, workers=1):
        n = row["size"]
        paired = row["mode"] == "paired"
        self.assertEqual(row["threads"], workers)
        self.assertGreaterEqual(
            row["peak_through_run_bytes"], row["peak_before_bind_bytes"]
        )
        self.assertCountEqual(row["cuts"], staging.CUTS if paired else [row["mode"]])
        for name, result in row["cuts"].items():
            grids = {"whole": 0, "before": 1, "after": 1, "both": 2}[name]
            self.assertEqual(len(result["stages"]), grids + 1)
            self.assertEqual(result["grid_bytes"], grids * 8 * n * n // 4 * 8)
            self.assertEqual(
                result["max_work_bytes"], 8 * max(s["work"] for s in result["stages"])
            )
            self.assertTrue(
                all(math.isfinite(t) and t > 0 for t in result["samples_ms"])
            )
            staging.layout._check(result["relative_error"])

    def test_rotation_and_reversal(self):
        cuts = staging.CUTS
        orders = [staging._order(cuts, i, True) for i in range(8)]
        for i in range(4):
            self.assertEqual(orders[i + 4], orders[i][::-1])
            self.assertEqual(orders[i], staging._order(cuts, i + 4, False))
            self.assertCountEqual([row[i] for row in orders], cuts * 2)

    def test_worker_sweep(self):
        path = Path(__file__).parents[1] / "docs/design/data/cpu-stage-workers.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["size"], r["threads"]) for r in rows],
            [(n, t) for n in (192, 384) for t in (1, 2, 4)],
        )
        self.assertEqual(len({r["library"] for r in rows}), 1)
        for row in rows:
            self.assertEqual(row["mode"], "paired")
            self.assertTrue(row["threads_attached"])
            self.assertTrue(row["counterbalance"])
            self.check_run(row, workers=row["threads"])
            for result in row["cuts"].values():
                self.assertEqual(len(result["samples_ms"]), 16)

    def test_isolated_and_paired(self):
        path = Path(__file__).parents[1] / "docs/design/data/cpu-staging.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertCountEqual(
            [(r["size"], r["mode"]) for r in rows],
            [(n, mode) for n in (256, 512) for mode in ("paired", *staging.CUTS)],
        )
        self.assertEqual(len({r["library"] for r in rows}), 1)
        for row in rows:
            self.check_run(row)
            for result in row["cuts"].values():
                self.assertEqual(
                    len(result["samples_ms"]), 8 if row["mode"] == "paired" else 1
                )

    @unittest.skipUnless(
        os.environ.get("MRLANG_TEST_LAYOUT") == "1", "requires native passes"
    )
    def test_native(self):
        self.check_run(staging.measure(32, "paired", 1))
