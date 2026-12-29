"""Audit the recorded development traces without loading any runtime."""

import unittest

from bench.schedule_way_controls import controls, read, transfer


class Controls(unittest.TestCase):
    def test_records(self):
        for run in (1, 2):
            one, four = read("named", run), read("four", run)
            self.assertEqual(controls(one)["metadata_mismatch"], [43249, 43303])
            self.assertEqual(controls(four)["metadata_mismatch"], [])
            self.assertEqual(transfer(one, four)["unavailable"], 9)
            for data, threads, count in ((one, 1, 528), (four, 4, 475)):
                self.assertEqual(set(data), set(range(43200, 43328)))
                self.assertEqual(sum(len(p.vectors) for p in data.values()), count)
                for product in data.values():
                    row = product.row
                    self.assertEqual(row["case"]["threads"], threads)
                    self.assertEqual(len(row["automatic"]["ms"]), 11)
                    self.assertFalse(set(row["refused"]) & product.vectors.keys())
                    self.assertTrue(all(row["refused"].values()))
                    for c in row["candidates"]:
                        self.assertLess(c["image_error"], 2e-5)

    def test_incomplete(self):
        one = read("named", 1)
        one[43200].row["automatic"]["ms"].pop()
        with self.assertRaises(ValueError):
            controls(one)
        four = read("four", 1)
        four[43201].row["case"]["probe"] = "other"
        with self.assertRaises(ValueError):
            transfer(one, four)
