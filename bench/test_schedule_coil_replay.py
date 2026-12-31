"""Small controls for archived trial sensitivity."""

import unittest

from bench.schedule_coil_replay import read, report


class Replay(unittest.TestCase):
    def test_denominator(self):
        a = read(
            "k47 c00-47 6 ms peak 162 MiB cufft card 5000 us in 35 "
            "add_us 900 in 3 trial {'plain': 1, 'lines': 1.03} plain"
        )
        b = read(
            "k47 c00-47 5 ms peak 116 MiB lines card 4000 us in 24 "
            "add_us 0 in 0 trial - "
        )
        result = report([a, b], 4)
        self.assertAlmostEqual(result["threshold_us"], 40)
        self.assertEqual(result["trials"], 1)
        self.assertEqual(result["residual_card_us"], 100)
        self.assertEqual(result["observed_us"], [300, 300])

    def test_reject(self):
        line = (
            "k47 c01-47 13 ms peak 162 MiB cufft card 11000 us in 71 "
            "add_us 2100 in 7 trial "
        )
        with self.assertRaises(ValueError):
            read(line.replace("in 7 trial", "in 8 trial") + "-")
        with self.assertRaises(ValueError):
            read(line + "{'plain': 1, 'lines': 1.03} lines")
