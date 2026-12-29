"""Host-only footprint checks for #404 c504bc1d. No backend required."""

import unittest

from bench.schedule_boundaries import MIB, probes


class BoundaryTests(unittest.TestCase):
    def test_fixed_crossed_sweep(self):
        cases = list(probes())
        self.assertEqual(len(cases), 24)
        self.assertEqual(cases, list(probes(workers=(8, 4, 8))))
        self.assertEqual(
            [p.nominal_bytes // 1024 for p in cases if p.workers == 4],
            [1016, 1024, 1032, 4080, 4096, 4112, 4992, 5120, 5248, 7936, 8192, 8448],
        )
        self.assertEqual(
            [(p.workers, p.relation) for p in cases if p.shape == (80, 64, 128)],
            [(4, "below"), (8, "at")],
        )
        self.assertEqual(
            [(p.workers, p.relation) for p in cases if p.shape == (64, 128, 128)],
            [(4, "at"), (8, "above")],
        )

    def test_in_boxes_and_ordinary_planes(self):
        for kwargs, expected in (
            ({"parts": 1}, 5 * MIB),
            ({"clears": True}, 5 * MIB),
            ({"parts": 2}, 16 * MIB),
            ({"parts": 3}, (32 * MIB) // 3),
        ):
            cases = list(probes(**kwargs))
            self.assertEqual(
                {p.cap_bytes for p in cases if p.kind == "volume"}, {expected}
            )
            self.assertEqual(
                {p.cap_bytes for p in cases if p.kind == "plane"}, {4 * MIB}
            )
        ordered = probes(ordered_planes=True)
        self.assertEqual(
            {p.cap_bytes for p in ordered if p.kind == "plane"}, {5 * MIB, 8 * MIB}
        )

    def test_proposed_cache_scaling_and_precision(self):
        cases = probes(
            cache_bytes=MIB, workers=(16,), parts=16, scalar_bytes=8, images=2
        )
        at = {p.kind: p for p in cases if p.relation == "at"}
        self.assertEqual(at["strip"].shape, (32, 512))
        self.assertEqual(at["plane"].shape, (64, 1024))
        self.assertEqual(at["volume"].nominal_bytes, 5 * MIB // 2)
        near = [p for p in probes(parts=3, workers=(4,)) if p.kind == "volume"]
        self.assertEqual({p.relation for p in near}, {"below", "above"})

    def test_permutations_and_observed_footprint(self):
        cases = list(probes(permutations=True))
        self.assertEqual(len(cases), len(set(cases)))
        layouts = [p for p in cases if p.nominal_bytes == 5 * MIB and p.workers == 8]
        self.assertEqual(len(layouts), 6)
        self.assertIn((128, 80, 64), [p.shape for p in layouts])
        case = layouts[0]
        self.assertIsNone(case.observe()["route"])
        self.assertIsNone(case.observe()["relation"])
        result = case.observe(footprint_bytes=5 * MIB + 8, route="staged")
        self.assertEqual(result["relation"], "above")
        self.assertEqual(case.relation, "at")

    def test_invalid_inputs(self):
        for kwargs in (
            {"workers": ()},
            {"workers": (0,)},
            {"parts": -1},
            {"scalar_bytes": 3},
            {"images": True},
            {"cache_bytes": 1},
            {"ordered_planes": True, "clears": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(probes(**kwargs))
