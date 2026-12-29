"""Read files written by the actual wisdom serializer without importing torch."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.schedule_trace import trace


class TestTrace(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "src/mrlang/_wisdom.py"
        wisdom = runpy.run_path(str(path))
        self.key = wisdom["key"]("host", "v", "choice", (24,), ["a", "b", "c"])
        entry = {
            "machine": "host",
            "what": "choice",
            "predicted_ms": {"a": 2, "b": 2.1, "c": 4},
            "ms": {"a": 1.8, "b": 2},
            "pick": "a",
        }
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "wisdom.json"
            with patch.dict("os.environ", {"MRLANG_WISDOM": str(file)}):
                wisdom["put"]("winners", self.key, entry)
            self.saved = json.loads(file.read_text(encoding="utf-8"))
        self.entry = self.saved["winners"][self.key]

    def test_splits_trials_and_evaluation(self):
        observed = trace(self.saved, self.key)
        self.assertIsNone(observed["selection_loss"])
        self.assertEqual(observed["missing"], ["a", "b", "c"])
        self.assertNotIn("portfolio_loss", observed)
        fresh = {**observed["case"], "evaluation_ms": {"a": [3], "b": [2], "c": [1]}}
        result = trace(self.saved, self.key, fresh)
        self.assertEqual(result["ranking_loss"], 1)
        self.assertEqual(result["selection_loss"], 0.5)
        for field in ("key", "machine", "when"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                trace(self.saved, self.key, {**fresh, field: None})

    def test_rejects_non_pick_and_broken_records(self):
        for bad in ({"blocks": [32, 1]}, {"pick": "c"}, {"ms": {"x": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trace({"format": 1, "winners": {self.key: self.entry | bad}}, self.key)
        with self.assertRaises(ValueError):
            trace(self.saved | {"format": 2}, self.key)
