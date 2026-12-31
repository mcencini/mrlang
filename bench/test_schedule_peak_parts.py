import unittest
from unittest.mock import Mock, patch

from bench.schedule_peak_parts import differences, measure, neighbors, report
from bench.test_schedule_a40_rounds import example


class PeakParts(unittest.TestCase):
    def test_driver_includes_reservations(self):
        before = dict(free=1000, reserved=100, line_bytes=30, cached_bytes=10)
        after = dict(free=600, reserved=200, line_bytes=80, cached_bytes=20)
        result = differences(before, after, 70)
        self.assertEqual(result["peak_bytes"], 370)
        self.assertEqual(result["unexplained"], 240)
        back = differences(after, before, 70)
        self.assertEqual(back["peak_bytes"], 70)
        self.assertEqual(back["unexplained"], -240)

    def test_equal_work_and_boundaries(self):
        row = example()
        row["name"] = "example"
        a, b, c, d, _ = row["candidates"]
        a.update(peak_bytes=100)
        c.update(work_bytes=2)
        d.update(peak_bytes=97)
        first, last = neighbors(row, 74)
        self.assertIsNone(first["previous"])
        self.assertEqual(first["current"]["excess"], 78)
        self.assertEqual(last["previous"]["name"], c["name"])
        self.assertIsNone(last["previous"]["excess"])
        self.assertIsNone(last["following"])
        self.assertEqual(list(neighbors(row, 78)), [])

    def test_require_pinned_export(self):
        with self.assertRaises(ValueError):
            report(b"")

    def test_isolated_repeat(self):
        cuda, runtime = Mock(), Mock()
        cuda.device_count.return_value = 1
        cuda.memory_reserved.side_effect = [100, 200]
        cuda.mem_get_info.side_effect = [(1000, 2000), (600, 2000)]
        cuda.memory_allocated.return_value = 200
        cuda.max_memory_allocated.return_value = 270
        runtime.counters.side_effect = [
            dict(line_bytes=30, cached_bytes=10),
            dict(line_bytes=80, cached_bytes=20),
        ]
        run = Mock(side_effect=["warm", "measured"])
        with patch.dict(
            "sys.modules", {"torch": Mock(cuda=cuda), "mrlang": Mock(_runtime=runtime)}
        ):
            y, result = measure(run, Mock(is_cuda=True))
        self.assertEqual(y, "measured")
        self.assertEqual(result["peak_bytes"], 370)
        self.assertEqual(result["unexplained"], 240)
        runtime._give_back.assert_called_once()
        cuda.reset_peak_memory_stats.assert_called_once()
