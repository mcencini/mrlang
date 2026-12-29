"""Accounting tests run even before the optional #448 Python sources land."""

import os
import unittest

from bench import schedule_table_storage as storage


class TableStorage(unittest.TestCase):
    def test_shared_storage(self):
        first, second = (1, 68, 20), (2, 12, 12)
        out = storage.summarize({"given": [first, first], "short": [first, second]})
        self.assertEqual(out["forms"]["given"], dict(references=2, tables=1, bytes=68))
        self.assertEqual(out["forms"]["short"], dict(references=2, tables=2, bytes=80))
        self.assertEqual(out["distinct"], 2)
        self.assertEqual(out["allocated_bytes"], 80)
        self.assertEqual(out["grid_bytes"], 32)

    def test_no_table(self):
        out = storage.summarize({"given": []})
        self.assertEqual(out["distinct"], 0)
        self.assertEqual(out["allocated_bytes"], 0)

    def test_invalid_span_or_alias(self):
        for entries in ([(0, 8, 8)], [(1, 12, 16)], [(1, 16, 12), (1, 20, 12)]):
            with self.assertRaises(ValueError):
                storage.summarize({"given": entries})

    @unittest.skipUnless(
        os.environ.get("MRLANG_TEST_TABLE_STORAGE") == "1", "requires #448 sources"
    )
    def test_real_cache_and_alias(self):
        import torch
        from mrlang import _composed

        from bench import groups

        previous = _composed.BESIDE
        _, op, _ = next(groups.lines(36, 2, lambda t: t))
        out = storage.inspect_forms({"given": op, "alias": op}, torch.device("cpu"))
        self.assertIs(_composed.BESIDE, previous)
        self.assertEqual(out["distinct"], 1)
        self.assertEqual(out["grid_bytes"], 4 * (36**2 + 1))
        self.assertEqual(out["allocated_bytes"], out["grid_bytes"])
        self.assertEqual(out["allocated_bytes"], out["forms"]["alias"]["bytes"])
