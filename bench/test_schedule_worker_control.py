"""Offline checks for four-worker affinity and wait controls."""

import os
import unittest
from unittest.mock import patch

from bench.schedule_trial_order import compare
from bench.schedule_worker_control import MODES, configure, read, study


class WorkerControl(unittest.TestCase):
    @patch.dict(os.environ, {"GOMP_SPINCOUNT": "123", "GOMP_CPU_AFFINITY": "1"})
    def test_explicit_controls(self):
        configure("passive")
        self.assertEqual(os.environ["OMP_WAIT_POLICY"], "PASSIVE")
        self.assertEqual(os.environ["OMP_PROC_BIND"], "CLOSE")
        self.assertEqual(os.environ["OMP_PLACES"], "{0},{1},{2},{3}")
        configure("bound")
        self.assertNotIn("OMP_WAIT_POLICY", os.environ)
        self.assertEqual(os.environ["OMP_PROC_BIND"], "CLOSE")
        configure("shared")
        self.assertNotIn("OMP_PLACES", os.environ)
        self.assertEqual(os.environ["OMP_PROC_BIND"], "FALSE")
        for key in ("GOMP_SPINCOUNT", "GOMP_CPU_AFFINITY"):
            self.assertNotIn(key, os.environ)

    def test_archives(self):
        for mode in MODES:
            report = study(mode)
            self.assertEqual(report["products"], 62)
            for i in (0, 1):
                header, rows = read(mode, i)
                _, base = read("shared", i)
                self.assertEqual(header["library"], "libgomp.so.1")
                self.assertEqual(base.keys(), rows.keys())
                for seed, r in rows.items():
                    self.assertEqual(r["case"], dict(base[seed]["case"], mode=mode))
                    self.assertEqual(r["candidates"], base[seed]["candidates"])
                    self.assertEqual(r["shortlist"], base[seed]["shortlist"])
                delta = header["delta"]
                self.assertGreater(delta["wall_ns"], 0)
                self.assertGreater(delta["cpu_ns"], 0)
                self.assertTrue(all(v >= 0 for v in delta.values()))

    def test_no_cross_configuration_evaluation(self):
        with self.assertRaises(ValueError):
            compare(read("bound", 0)[1], read("passive", 1)[1])
