"""Pipe the same synthetic native file through both public readers."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def command(module, *args, data=None):
    return subprocess.check_output(
        [sys.executable, "-m", "bench.schedule_" + module, *args], input=data
    )


class Example(unittest.TestCase):
    def test_native_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            records = Path(tmp) / "plans.jsonl"
            manifest.write_bytes(command("example", "--manifest"))
            data = command("example")
            records.write_bytes(data)
            traced = command("trace", "--jsonl", records)
            mixed, refused = map(json.loads, traced.splitlines())
            self.assertAlmostEqual(mixed["selection_loss"], 0.04)
            self.assertIsNone(mixed["candidates"][0]["kernels"][0]["spill_bytes"])
            self.assertIsNone(refused["time_gap"])
            result = json.loads(command("evaluation", manifest, data=data))
            self.assertEqual(
                result, json.loads(command("evaluation", manifest, data=traced))
            )
            self.assertEqual((result["expected"], result["complete"]), (2, 1))
            self.assertFalse(result["point3"])
            self.assertFalse(result["point4"])
            a, b = result["cases"]
            self.assertEqual(a["best"], ["small"])
            self.assertTrue(a["handwritten"]["passes"])
            self.assertEqual(a["refusals"][0]["state"], "over_budget")
            self.assertIn("no selection", b["problems"])
            self.assertEqual(b["refusals"][1]["reason"], "unsupported factor")
