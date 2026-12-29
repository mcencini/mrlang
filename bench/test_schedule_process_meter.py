import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench.schedule_process_meter import account, process_meter, snapshot


def row(pid, used):
    return SimpleNamespace(pid=pid, usedGpuMemory=used)


class Processes(unittest.TestCase):
    def test_same_peak_three_possible_sources(self):
        for own, others, expected in [
            (340, 0, (240, 0, 0)),
            (100, 240, (0, 240, 0)),
            (100, 0, (0, 0, 240)),
        ]:
            reading = dict(
                driver_taken=340,
                reserved_delta=30,
                line_delta=60,
                cached_delta=10,
                before=dict(processes=dict(own=1000, others=100)),
                after=dict(processes=dict(own=1000 + own, others=100 + others)),
            )
            split = account(reading)
            self.assertEqual(
                (
                    split["own_unexplained"],
                    split["other_compute_delta"],
                    split["device_unexplained"],
                ),
                expected,
            )

    def test_unknowns_and_releases(self):
        before = snapshot([row(10, 200), row(11, 100)], 10)
        after = snapshot([row(11, 0)], 10)
        reading = dict(
            driver_taken=-300,
            reserved_delta=0,
            line_delta=0,
            cached_delta=0,
            before=dict(processes=before),
            after=dict(processes=after),
        )
        split = account(reading)
        self.assertIsNone(split["own_unexplained"])
        self.assertIsNone(split["device_unexplained"])
        self.assertEqual(split["other_compute_delta"], -100)
        self.assertIsNone(snapshot([row(10, 2**64 - 1)], 10)["own"])
        self.assertIsNone(snapshot([row(11, None)], 10)["others"])

    def test_meter_pairs_snapshots_and_shuts_down(self):
        cuda, nv, runtime = Mock(), Mock(), Mock()
        cuda.device_count.return_value = 1
        cuda.get_device_properties.return_value.uuid = "GPU-abc"
        nv.nvmlDeviceGetComputeRunningProcesses.side_effect = [
            [row(os.getpid(), 1000)],
            [row(os.getpid(), 1150), row(os.getpid() + 1, 240)],
        ]
        cuda.memory_reserved.side_effect = [100, 200]
        cuda.mem_get_info.side_effect = [(1000, 2000), (610, 2000)]
        cuda.memory_allocated.return_value = 200
        cuda.max_memory_allocated.return_value = 270
        runtime.counters.side_effect = [
            dict(line_bytes=30, cached_bytes=10),
            dict(line_bytes=80, cached_bytes=10),
        ]
        with patch.dict(
            "sys.modules",
            {"torch": Mock(cuda=cuda), "pynvml": nv, "mrlang": Mock(_runtime=runtime)},
        ):
            with process_meter() as meter:
                _, r = meter(Mock(), Mock(is_cuda=True))
        nv.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-abc")
        nv.nvmlShutdown.assert_called_once()
        self.assertEqual(r["peak_bytes"], 360)
        self.assertEqual(r["other_compute_delta"], 240)
        self.assertEqual(r["own_unexplained"], 0)
        self.assertEqual(r["device_unexplained"], 0)
