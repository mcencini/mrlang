"""Controls for the final traversal comparison."""

import unittest

from bench.schedule_read_pick import SIGNATURE, calls, pairs


class Compare(unittest.TestCase):
    def setUp(self):
        self.first = dict(dict.fromkeys(SIGNATURE, 1), kernel="line", us=1)
        self.pick = dict(self.first, kernel="any_fold_kernel<6>", us=25)
        self.read = dict(self.first, kernel="any_read_kernel<0>", us=20)

    def test_prefix(self):
        a = [self.first, self.pick]
        b = [self.first, self.read]
        self.assertEqual(calls(a + a, b + b), [5, 5])
        for bad in (b[:1], a, [dict(self.first, threads=2), self.read]):
            with self.assertRaises(ValueError):
                calls(a, bad)

    def test_pair(self):
        p = "short / 3d 4*[pick(1|0) pick(0|2)] / launches 4"
        r = p.replace(" pick(0", " read(0")
        routes = {n: dict(ms=[1.0], peak_bytes=[10]) for n in (p, r, "H")}
        row = dict(
            id="pair",
            block=1,
            generated=[p, r],
            trial_ms={},
            rules=p,
            touched=dict(public={}),
            public=dict(routes=routes, ran={p: [self.pick], r: [self.read]}),
        )
        (result,) = pairs(row)
        self.assertEqual(result["width"], 4)
        self.assertIsNone(result["trial"])
        routes[r]["peak_bytes"] = [11]
        with self.assertRaises(ValueError):
            list(pairs(row))
