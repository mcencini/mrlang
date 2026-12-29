"""Synthetic allocation contrasts. No numbers here describe a physical card."""

import unittest

from bench.schedule_limits import Pool, bounds
from bench.schedule_portfolio import select
from bench.schedule_resources import Fact, from_ptxas


def fact(value, origin="declared"):
    return Fact(value, "synthetic-v1", origin)


def pool(total, quantum=1):
    return Pool(fact(total), fact(quantum))


def launch(**changes):
    values = dict(
        workspace=1024,
        max_workspace=4096,
        threads=256,
        max_threads=512,
        subgroup=32,
        group_memory=8192,
        max_group_memory=32768,
    )
    return {k: fact(v) for k, v in (values | changes).items()}


class Limits(unittest.TestCase):
    def test_cuda_register_cliff(self):
        pools = dict(
            subgroups=pool(64),
            group_memory=pool(65536, 256),
            registers=pool(65536, 256),
        )
        for count, ceiling in [(64, 4), (65, 3)]:
            facts = launch(max_registers=128)
            facts.update(from_ptxas({"registers": count, "spill": 8}, "fixture"))
            report = bounds("cuda", facts, pools)
            self.assertEqual(report["at_most"], ceiling)
            self.assertEqual(report["groups_per_unit"]["subgroups"], 8)
            self.assertEqual(report["unknown_pools"], [])

    def test_hip_vector_and_scalar_slots_have_different_scopes(self):
        pools = dict(vgpr=pool(65536, 256), sgpr=pool(2048, 16))
        for width, vector, scalar in [(32, 7, 3), (64, 6, 6)]:
            # 257 threads need nine 32-lane waves or five 64-lane waves.
            facts = launch(threads=257, subgroup=width, vgpr=32, sgpr=63)
            report = bounds("hip", facts, pools)
            expected = {"vgpr": vector, "sgpr": scalar}
            self.assertEqual(report["groups_per_unit"], expected)
            self.assertEqual(report["at_most"], min(vector, scalar))
            self.assertEqual(report["unknown_pools"], ["group_memory", "subgroups"])
            self.assertEqual(report["checks"]["unknown"], ["vgpr", "sgpr"])

    def test_metal_unified_workspace_does_not_buy_threadgroup_memory(self):
        pools = {"group_memory": pool(32768, 256)}
        for size, limit in [(16384, 2), (16385, 1), (32769, 0)]:
            facts = launch(subgroup=None, group_memory=size, max_workspace=2**30)
            report = bounds("metal", facts, pools)
            self.assertEqual(report["at_most"], limit)
            self.assertEqual(report["unknown_pools"], ["subgroups"])
        self.assertEqual(report["checks"]["exceeded"], ["group_memory"])

    def test_unknown_or_estimated_values_do_not_veto(self):
        facts = launch(registers=64)
        pools = {"registers": Pool(fact(1, "estimated"), fact(256))}
        report = bounds("cuda", facts, pools)
        self.assertIsNone(report["at_most"])
        self.assertEqual(report["estimated_groups_per_unit"], {"registers": 0})
        facts["registers"] = fact(None)
        self.assertEqual(bounds("cuda", facts, pools)["estimated_groups_per_unit"], {})
        facts["group_memory"] = fact(65536, "estimated")
        pools["group_memory"] = pool(32768)
        pools["subgroups"] = pool(32)
        report = bounds("cuda", facts, pools)
        self.assertEqual(report["at_most"], 4)
        self.assertEqual(report["checks"]["estimated_over"], ["group_memory"])

    def test_missing_partial_and_zero_demands(self):
        self.assertIsNone(bounds("hip", {}, {})["at_most"])
        facts = launch(group_memory=0)
        report = bounds("metal", facts, {"group_memory": pool(0)})
        self.assertEqual(report["unused_pools"], ["group_memory"])
        self.assertIsNone(report["at_most"])
        facts["group_memory"] = fact(0, "estimated")
        self.assertIn("group_memory", bounds("metal", facts, {})["unknown_pools"])
        self.assertEqual(bounds("metal", launch(threads=513), {})["at_most"], 0)
        pools = {"subgroups": pool(7)}
        self.assertEqual(bounds("hip", launch(), pools)["at_most"], 0)
        pools = {"subgroups": Pool(fact(7), fact(None))}
        self.assertIsNone(bounds("hip", launch(), pools)["at_most"])

    def test_bad_scope_or_quantum(self):
        with self.assertRaises(ValueError):
            pool(32, 0)
        with self.assertRaises(ValueError):
            bounds("metal", launch(), {"registers": pool(1)})
        with self.assertRaises(ValueError):
            bounds("cpu", {}, {})
        with self.assertRaises(ValueError):
            bounds("hip", launch(subgroup=0), {})

    def test_synthetic_portfolio_changes_under_tighter_memory(self):
        # Independent fictional costs, not inferred from a residency ceiling.
        variants = [("fallback", 0, 10), ("wide", 49152, 4), ("compact", 16384, 5)]
        costs = {}
        for backend, cap in [("cuda", 65536), ("hip", 49152), ("metal", 32768)]:
            costs[backend] = {}
            for name, size, time in variants:
                facts = launch(group_memory=size, max_group_memory=cap)
                report = bounds(backend, facts, {})
                costs[backend][name] = float("inf") if report["at_most"] == 0 else time
        args = dict(max_variants=2, fallback="fallback", exhaustive=True)
        single = select({"cuda": costs["cuda"]}, **args)
        joint = select(costs, **args)
        self.assertEqual(single["portfolio"], ["fallback", "wide"])
        self.assertEqual(joint["portfolio"], ["fallback", "compact"])
        self.assertEqual(joint["worst_loss"], 0.25)
