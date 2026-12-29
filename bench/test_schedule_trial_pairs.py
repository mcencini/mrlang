import unittest

from bench.schedule_trial_pairs import pair


def fixture():
    name = "given / fast"
    calls = {
        "K": {"ms": [0.25] * 9},
        name: {"ms": [0.375] * 9},
        "slow": {"ms": [0.125] * 9},
    }
    return dict(
        id="sample",
        block=1,
        trial_ms={"kernels": 0.125, "given: fast": 0.25, "slow": 0.5},
        generated=[name, "slow"],
        public=dict(routes=calls, ran={"K": [{"kernel": "kernel<T>"}]}),
        touched={"public": {"K": {"peaks": [1], "ms": []}}},
        routes={"K": {"ms": [0.125] * 9}, name: {"ms": [0.25] * 9}},
    )


class TrialPairTest(unittest.TestCase):
    def test_trial_selects_and_public_evaluates(self):
        row = fixture()
        got = pair(row)
        self.assertEqual(got["route"], "given / fast")
        self.assertEqual(got["paired_us"], 0)
        self.assertFalse(got["touched"])
        self.assertTrue(got["touched_any"])
        row["trial_ms"]["kernels"] = 0.0625
        row["touched"]["public"]["K"]["ms"] = [1]
        self.assertEqual(pair(row)["paired_us"], 62.5)
        self.assertTrue(pair(row)["touched"])

    def test_scope_and_malformed_pairs(self):
        row = fixture()
        row["trial_ms"]["kernels"] = 1
        self.assertIsNone(pair(row))
        row = fixture()
        row["trial_ms"]["fast"] = 0.875
        with self.assertRaises(ValueError):
            pair(row)
        row = fixture()
        row["routes"]["K"]["ms"].pop()
        with self.assertRaises(ValueError):
            pair(row)
