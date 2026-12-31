import unittest

from bench.schedule_work_caps import audit, screen
from bench.test_schedule_a40_rounds import example


class WorkCaps(unittest.TestCase):
    def test_equal_work_different_peak(self):
        row = example()
        other = row["candidates"][1]["name"]
        result = screen(row, 21)
        self.assertEqual(result["same_work"], [dict(name=other, peak=22)])
        self.assertEqual(result["strict_work"], [other])
        self.assertEqual(screen(row, 22)["padded_work"], [])

    def test_extra_workspace(self):
        row = example()
        c = row["candidates"][1]
        c["work_bytes"] = 2
        result = screen(row, 21)
        self.assertEqual(result["strict_work"], [])
        self.assertEqual(result["padded_work"], [c["name"]])
        c["work_bytes"] = 23
        with self.assertRaises(ValueError):
            screen(row, 21)

    def test_unaudited_input(self):
        with self.assertRaises(ValueError):
            audit(b"")
