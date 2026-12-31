import copy
import unittest

from bench.schedule_public_transfer import score


def row(block):
    def route(ms):
        return {"ms": [ms] * 9, "peak_bytes": [10] * 3}

    routes = {"K": route(2), "given / launch": route(1), "H": route(3)}
    return dict(
        id="sample",
        block=block,
        hashes={"x": "same"},
        selected="kernels",
        rules="K",
        trial_ms={"kernels": 1, "launch": 2},
        told={
            "candidates": [
                {"name": "K", "work_bytes": 0},
                {"name": "kernels", "work_bytes": 0},
                {"name": "launch", "work_bytes": 1},
            ]
        },
        public={"routes": routes},
        routes=copy.deepcopy(routes),
    )


def pick(times, held):
    return times.index(min(times))


class TransferTest(unittest.TestCase):
    def test_only_the_other_start_scores(self):
        a, b = row(1), row(2)
        b["public"]["routes"]["K"]["ms"] = [0.5] * 9
        got = score(a, b, pick)
        self.assertEqual(got["ratios"]["trial"], 1)
        self.assertEqual(got["ratios"]["public"], 2)
        self.assertEqual(got["picked"]["min4_125"], "given / launch")
        self.assertEqual(got["picked"]["median4_125"], "given / launch")
        b["public"]["routes"]["given / launch"]["peak_bytes"] = [11] * 3
        self.assertIsNone(score(a, b, pick)["ratios"]["public"])

    def test_refuse_changed_data_and_failed_reproduction(self):
        a, b = row(1), row(2)
        with self.assertRaises(ValueError):
            score(a, a, pick)
        b["hashes"] = {}
        with self.assertRaises(ValueError):
            score(a, b, pick)
        a["selected"] = "launch"
        with self.assertRaises(ValueError):
            score(a, row(2), pick)
