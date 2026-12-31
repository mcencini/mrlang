"""Lightweight traversal checks. Do not assert wall-clock performance."""

import unittest
from dataclasses import replace

from bench.schedule_boundaries import probes


class Traversal(unittest.TestCase):
    def test_paired_control(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy 2")
        if int(np.__version__.split(".")[0]) < 2:
            self.skipTest("requires FFT output buffers from NumPy 2")
        from bench.schedule_cpu_probe import run

        probe = next(probes(parts=2, workers=(1, 2)))
        for workers in (1, 2):
            case = replace(probe, shape=(8, 12, 16), workers=workers)
            result = run(case, 4, 17)
            self.assertEqual(len(result["local_sweep_ms"]), 4)
            for key in ("process_ms", "participating_threads"):
                self.assertEqual(len(result[key]), 4)
                for local, sweep in result[key]:
                    for value in (local, sweep):
                        if key == "process_ms":
                            self.assertGreaterEqual(value, 0)
                        else:
                            self.assertTrue(1 <= value <= workers)
            self.assertEqual(result["nominal_bytes"], 8 * 12 * 16 * 8)
            self.assertGreater(result["median_ratio"], 0)
            self.assertGreaterEqual(result["mad_ratio"], 0)
        with self.assertRaises(ValueError):
            run(replace(probe, parts=3, workers=2), 4, 17)
