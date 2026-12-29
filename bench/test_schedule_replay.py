import unittest

from bench.schedule_replay import replay


class Replay(unittest.TestCase):
    def setUp(self):
        self.row = {
            "commit": "abc",
            "device": "cpu",
            "case": "cine",
            "coils": 4,
            "shape": [8, 8],
            "draw": "1.0",
            "variant": "a",
            "split": "fit",
            "ms": 10,
            "frames": 5,
        }
        self.other = dict(self.row, variant="b", ms=5, peak_MiB=7)
        self.options = dict(commit="abc", device="cpu", variants=["a", "b"])

    def test_strict_matching(self):
        for field, value in (
            ("draw", "1.1"),
            ("frames", 10),
            ("rank", 3),
            ("coils", 7),
            ("shape", [8, 9]),
            ("long", [16, 8]),
            ("splits", 1),
            ("commit", "abcd"),
            ("device", "gpu"),
            ("unknown_input", 0),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay([self.row, {**self.other, field: value}], **self.options)

    def test_only_complete_fit_rows_and_median(self):
        rows = [
            self.row,
            self.other,
            dict(self.other, ms=3),
            dict(self.row, draw="1.2"),
            dict(self.other, split="held", ms=-1),
            dict(self.row, split=None, ms=0),
        ]
        result = replay(rows, **self.options)
        self.assertEqual((result["matched"], result["incomplete"]), (1, 1))
        self.assertEqual(result["curve"][0]["mean_loss"], 1.5)
        self.assertEqual(result["curve"][1]["mean_loss"], 0)

    def test_numeric_draw_zero(self):
        rows = [dict(self.row, draw=0), dict(self.other, draw=0)]
        self.assertEqual(replay(rows, **self.options)["matched"], 1)

    def test_invalid_inputs(self):
        for change in (
            dict(ms=-1),
            dict(ms=True),
            dict(ms=float("nan")),
            dict(draw=None),
            dict(draw=False),
        ):
            with self.assertRaises(ValueError):
                replay([self.row, {**self.other, **change}], **self.options)
        with self.assertRaises(ValueError):
            replay([self.row, self.other], **dict(self.options, variants=["a", "a"]))
