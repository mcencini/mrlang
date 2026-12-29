import json
import unittest

from bench.schedule_peak_pairs import compare, plans, replay

try:
    import torch
except ImportError:
    torch = None


def pair():
    case = dict(size=256, coils=8, way="N")
    identity = json.dumps([case, {}, "example"])
    key = identity, "target", 128 << 20
    first = {key: dict(previous="previous", peak=258 << 20)}
    second = {key: dict(previous="previous", peak=498 << 20)}
    return first, second


class PeakPairs(unittest.TestCase):
    def test_signed_changes_and_unmatched_work(self):
        a, b = pair()
        identity, name, work = next(iter(a))
        b[identity, name, 2 * work] = dict(previous=None, peak=258 << 20)
        result = compare(a, b)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["second_only"], 1)
        self.assertEqual(result["deltas"], {240 << 20: 1})
        self.assertEqual(compare(b, a)["deltas"], {-(240 << 20): 1})

    def test_require_known_archive(self):
        with self.assertRaises(ValueError):
            plans(b"", "#440 256")

    @unittest.skipIf(torch is None, "needs CPU torch")
    def test_order_and_correctness(self):
        event = compare(*pair())["events"][0]
        x = torch.tensor([1 + 1j])
        runs = dict(previous=lambda x: x + x, target=lambda x: 2 * x)

        def meter(f, x):
            return f(x), dict(peak_bytes=10)

        readings = replay(event, runs, x, 2 * x, meter=meter)
        self.assertEqual(len(readings), 18)
        self.assertTrue(all(r["off"] == 0 for r in readings))
        orders = [r["order"] for r in readings[::2]]
        self.assertEqual(len(set(orders[::3])), 3)
        self.assertEqual(orders[2], ("target", "target"))
        with self.assertRaises(ArithmeticError):
            replay(event, runs, x, x, meter=meter)
        with self.assertRaises(ValueError):
            replay(event, {}, x, 2 * x, meter=meter)
        event["second"]["previous"] = "different"
        with self.assertRaises(ValueError):
            replay(event, runs, x, 2 * x, meter=meter)
