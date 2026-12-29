"""Synthetic scope/limit witnesses, not measurements of named devices."""

import unittest

from bench.schedule_resources import Fact, check_limits, evidence_key, from_ptxas, units


def fixture(**items):
    return {k: Fact(v, "fixture-v1", "declared") for k, v in items.items()}


class ResourceTests(unittest.TestCase):
    def test_cpu_cache_is_not_a_capacity_limit(self):
        cpu = fixture(
            simd_bytes=32, cache_bytes=32768, workspace=65536, max_workspace=65536
        )
        self.assertEqual(check_limits("cpu", cpu)["exceeded"], [])
        cpu.update(fixture(max_workspace=65535))
        self.assertEqual(check_limits("cpu", cpu)["exceeded"], ["workspace"])

    def test_cuda_ptxas_row(self):
        # #414 machine_code.reported(PTXAS)["pass_kernel"], plus SASS counts.
        facts = from_ptxas(
            {"registers": 62, "spill": 16, "frame": 344, "shared": 5}, "ptxas/v1"
        )
        self.assertEqual(facts["registers"], Fact(62, "ptxas/v1", "compiled"))
        self.assertEqual(facts["spill_stores"].value, 16)
        self.assertEqual(facts["stack_frame"].value, 344)
        self.assertNotIn("group_memory", facts)
        facts.update(fixture(max_registers=255, threads=256, max_threads=1024))
        self.assertEqual(
            check_limits("cuda", facts)["unknown"], ["workspace", "group_memory"]
        )
        self.assertIsNone(from_ptxas({"spill": 0}, "ptxas/v1")["spill_stores"].value)
        self.assertIsNone(from_ptxas({}, "ptxas/v1")["registers"].value)
        self.assertIsNone(from_ptxas({}, "old-parser")["stack_frame"].value)

    def test_calibration_and_residency_are_context(self):
        for backend in ("cpu", "cuda", "hip", "metal"):
            facts = fixture(
                memory_bandwidth=200_000_000_000,
                cache_bytes=8 << 20,
                cache_bandwidth=None,
                launch_ns=4200,
            )
            if backend != "cpu":
                facts.update(fixture(resident_groups=None, group_bandwidth=10**12))
            self.assertEqual(check_limits(backend, facts), check_limits(backend, {}))
            self.assertEqual(units(backend)["launch_ns"], "ns/dispatch")
        with self.assertRaises(ValueError):
            check_limits("cuda", fixture(memory_bandwidth=0))

    def test_hip_scopes(self):
        for width in (32, 64):
            hip = fixture(
                subgroup=width,
                threads=256,
                max_threads=1024,
                vgpr=96,
                max_vgpr=128,
                sgpr=104,
                max_sgpr=102,
                group_memory=65537,
                max_group_memory=65536,
            )
            self.assertEqual(
                check_limits("hip", hip)["exceeded"], ["group_memory", "sgpr"]
            )
        self.assertEqual(units("hip")["max_sgpr"], "SGPR/wave")
        with self.assertRaises(ValueError):
            check_limits("hip", fixture(registers=8))

    def test_metal_unified_memory_and_group_memory_are_separate(self):
        facts = fixture(
            threads=512,
            max_threads=512,
            max_group_memory=32768,
            workspace=1 << 20,
            max_workspace=1 << 30,
        )
        facts["group_memory"] = Fact(33000, "tile model", "estimated")
        result = check_limits("metal", facts)
        self.assertEqual(result["exceeded"], [])
        self.assertEqual(result["estimated_over"], ["group_memory"])
        self.assertEqual(result["unknown"], ["group_memory"])
        facts.update(fixture(group_memory=33000))
        self.assertEqual(check_limits("metal", facts)["exceeded"], ["group_memory"])

    def test_bad_values_and_identity(self):
        for invalid in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                fixture(threads=invalid)
        with self.assertRaises(ValueError):
            check_limits("cuda", fixture(threads=0))
        identity = dict(
            backend="cuda",
            architecture="sm_86",
            device="fixture",
            compiler="nvcc 12.9",
            driver="d",
            runtime="r",
            variant="digest",
            flags=["-O2", "-O3"],
            calibration="run1",
        )
        key = evidence_key(**identity)
        for field in identity:
            change = {"backend": "hip", "flags": ["-O3", "-O2"]}.get(field, "different")
            self.assertNotEqual(key, evidence_key(**{**identity, field: change}))
        with self.assertRaises(ValueError):
            evidence_key(**{**identity, "driver": None})
