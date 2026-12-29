"""Synthetic limit checks and a retrospective A40 occupancy witness."""

import unittest

from bench.schedule_resources import Fact, check_limits, evidence_key, from_ptxas, units
from bench.test_schedule_native import _probe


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

    def test_a40_residency_hypothesis(self):
        # https://github.com/mcencini/mrlang/issues/412#issuecomment-8183606501
        # The driver reports two capacities in different scopes. Their
        # difference is a hypothesis for overhead, not a queried reservation.
        source = "#412/8183606501 A40 sm_86 driver 580.196.07"
        sm = Fact(102400, source + " shared bytes/SM", "queried")
        opt_in = Fact(101376, source + " opt-in bytes/block", "queried")
        reserve = Fact(
            sm.value - opt_in.value, source + " possible bytes/block", "estimated"
        )
        self.assertEqual(reserve.value, 1024)
        # threads, shared bytes, register range, profiler blocks per SM
        rows = [
            (128, 9216, 125, 128, 4),
            (128, 12288, 64, 64, 7),
            (128, 17424, 56, 56, 5),
            (128, 17472, 48, 48, 5),
            (128, 23808, 127, 127, 4),
            (160, 27744, 125, 128, 3),
            (192, 18496, 64, 64, 5),
            (512, 36992, 64, 64, 2),
        ]
        # Use the existing backend for both register and shared limits.
        # Check both edges too: these observations cannot identify 1024.
        cases = [
            (threads, shared, reg, measured)
            for threads, shared, lo, hi, measured in rows
            for reg in range(lo, hi + 1)
        ]
        unit = r"""
#include "../cuda/fitted.h"
#include <iostream>
int main() {
  const auto limits = mrlang_limits_of(8, 6);
  const int cases[][3] = { CASES };
  for (const auto& c : cases) {
    for (int extra : {0, 512, 513, RESERVE, 1792, 1793})
      std::cout << mrlang_warps_held(limits, c[2], c[0], c[1] + extra)
                     / (c[0] / MRLANG_WARP) << ' ';
    std::cout << '\n';
  }
}
"""
        data = ",".join(f"{{{t},{s},{r}}}" for t, s, r, _ in cases)
        output = _probe(
            unit.replace("CASES", data).replace("RESERVE", str(reserve.value))
        )
        for case, line in zip(cases, output.splitlines(), strict=True):
            _, shared, _, actual = case
            with self.subTest(case=case):
                observed = Fact(actual, source + " profiler blocks/SM", "measured")
                base, low, first, guess, last, high = map(int, line.split())
                self.assertEqual(base, actual + (shared == 12288))
                self.assertEqual(low, base)
                self.assertEqual((first, guess, last), (actual,) * 3)
                self.assertEqual(high, actual - (shared == 23808))
                estimate = Fact(
                    guess, source + " fitted.h + assumed 1 KiB/block", reserve.origin
                )
                self.assertEqual(estimate.value, observed.value)
                self.assertNotEqual(estimate, observed)
                for groups in (estimate, observed):
                    facts = {"resident_groups": groups, "max_group_memory": opt_in}
                    self.assertEqual(
                        check_limits("cuda", facts), check_limits("cuda", {})
                    )
