import unittest

from bench.schedule_contention import best, compare, details, overlaps, window


class TestContention(unittest.TestCase):
    def test_outer_bounds_and_adjacent_periods(self):
        period = window({"start": {"between": [2, 3]}, "end": {"between": [4, 5]}})
        self.assertTrue(overlaps((1, 2.1), [period]))
        self.assertTrue(overlaps((4.8, 6), [period]))
        self.assertFalse(overlaps((1, 2), [period]))
        self.assertFalse(overlaps((5, 6), [period]))

    def test_choice_is_wider_than_measured_duration(self):
        row = dict(
            phases={"first call": 1, "warm call": 3},
            first_s=1,
            began_at=0,
            process_s=6,
            watched={"process_s": 1},
            public={
                "routes": {"C": {"ms_at": [4], "ms": [100], "peak_at": [[2.2, 2.4]]}}
            },
        )
        d = details(row, [(2, 4.05), (4.05, 5)], "C")
        self.assertEqual(d["touched"], 1)
        self.assertEqual(d["peaks"], 1)
        self.assertTrue(d["choice_window"])
        self.assertFalse(d["first"])
        self.assertFalse(d["watched_process"])

    def test_public_cap_alias_and_tie(self):
        routes = {
            k: dict(ms=[t] * 3, peak_bytes=[p] * 3)
            for k, t, p in (
                ("C", 4, 1),
                ("H", 5, 1),
                ("given", 3, 10),
                ("Z", 3, 8),
                ("A", 3, 10 + (2 << 20)),
                ("fast", 1, 11 + (2 << 20)),
            )
        }
        row = dict(
            rules="short", public=dict(aliases={"short": "given"}, routes=routes)
        )
        self.assertEqual(best(row), ("A", 3, 4))

    def test_report_multiplicity(self):
        row = dict(window=(1, 2), block=2, id="a", touched=0, total=1, first=True)
        text = "1.0 2.0 | 2 a | 0/1 | True | ignored\n"
        compare(text, [row])
        with self.assertRaises(ValueError):
            compare(text * 2, [row])
