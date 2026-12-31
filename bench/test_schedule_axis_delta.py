"""Controls for ordered launch pairing."""

import unittest

from bench.schedule_axis_delta import AXIS, SIGNATURE, launches


class Launches(unittest.TestCase):
    def setUp(self):
        shape = dict.fromkeys(SIGNATURE, 1)
        self.a = dict(shape, kernel=AXIS, us=10)
        self.b = dict(shape, kernel="AnyLine<1>", us=20)

    def test_repeated(self):
        result = launches(
            [self.a, self.b, self.a],
            [dict(self.a, us=11), dict(self.b, us=17), dict(self.a, us=15)],
        )
        self.assertEqual(result, dict(axis_us=[1, 5], other_us=-3))

    def test_unmatched(self):
        for other in (
            [self.b, self.a],
            [self.a],
            [dict(self.a, threads=2), self.b],
            [dict(self.a, us=float("nan")), self.b],
        ):
            with self.assertRaises(ValueError):
                launches([self.a, self.b], other)
