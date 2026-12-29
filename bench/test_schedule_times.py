"""Every way of the cases gives the same image, and the file can be evaluated.

Needs a processor's libraries; no card."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.schedule_evaluation import report

try:
    import torch
    from mrlang import _composed

    from bench import schedule_times

    READY = _composed._library(torch.device("cpu")) is not None
except (ImportError, RuntimeError, AttributeError):
    READY = False


@unittest.skipUnless(READY, "no library of passes for a processor")
class EveryWay(unittest.TestCase):
    def test_images_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, cases = Path(tmp) / "times.jsonl", Path(tmp) / "cases.json"
            given = ["--size", "36", "--coils", "2", "--rounds", "3"]
            given += ["--out", str(out), "--manifest", str(cases)]
            with patch.object(sys, "argv", ["schedule_times", *given]):
                schedule_times.main()
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            suite = json.loads(cases.read_text())
        self.assertEqual(len(rows), 56)
        self.assertEqual([r["case"] for r in rows], suite["cases"])
        for row in rows:
            self.assertEqual(row["wrong_results"], {}, row["name"])
            self.assertEqual(row["missing"], [])
            for control in row["controls"].values():
                self.assertNotIn("reason", control)
                self.assertEqual(len(control["ms"]), 3)
        self.assertGreater(sum(bool(r["evaluation_ms"]) for r in rows), 40)
        result = report(suite, rows)
        self.assertEqual(result["missing_cases"], [])
        # What cannot name every way, or has nothing by hand beside it, does not count.
        whole = [r for r in rows if r["enumeration_complete"] and "reference" in r]
        self.assertEqual(result["complete"], sum(bool(r["selected"]) for r in whole))
        # A processor's memory is not measured, and unknown is not good enough.
        self.assertFalse(result["point4"])


if __name__ == "__main__":
    unittest.main()
