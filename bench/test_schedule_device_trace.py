"""Public execution evidence remains separate from estimated and named calls."""

import json
import unittest
from io import StringIO

from bench.schedule_device_trace import audit


def case(block=1, registers=40):
    plan = ["passes 3d turned #abc"]
    launch = dict(
        kernel="plane", blocks=8, threads=32, registers=registers, shared_bytes=0
    )
    full = [launch, launch]
    signature = [["plane", 8, 32]] * 2
    public = dict(
        routes={"C": {}, "K": {}},
        ran={"C": full, "K": full},
        plans={
            name: dict(peak=[plan] * 3, warm=[plan] * 2, rounds=[plan] * 9)
            for name in ("C", "K")
        },
        second_copies={
            name: dict(plan=plan, signature=signature) for name in ("C", "K")
        },
        launches_said={"C": None, "K": [1, 2]},
        other_launches_than_named=["K"],
    )
    selected = "3d / turned 4"
    return dict(
        id="synthetic",
        block=block,
        selected=selected,
        decision="trial",
        first=dict(plan=plan),
        public=public,
        expected_plans={"C": plan, "K": plan},
        told=dict(selected=selected, candidates=[dict(name=selected, launches=1)]),
        ways=[],
        ran={"C": full, "K": [launch]},
    )


class TestDeviceTrace(unittest.TestCase):
    def test_keep_public_launches_unknown_and_zero(self):
        stream = StringIO()
        stats = audit([case(registers=None)], stream)
        c, k = map(json.loads, stream.getvalue().splitlines())
        self.assertEqual(len(k["kernels"]), 2)
        self.assertFalse(k["same_named_profile"])
        self.assertTrue(c["same_named_profile"])
        self.assertEqual(c["nominal_launches"], 1)
        self.assertEqual(stats["ordinary_count_differences"], {"turned 1 to 2": 1})
        self.assertEqual(stats["counts"]["unknown stack_bytes"], 4)
        self.assertIsNone(k["kernels"][0]["registers_per_thread"])
        self.assertEqual(stats["maxima"]["shared_bytes"], 0)

    def test_same_geometry_different_registers(self):
        stats = audit([case(), case(2, 36)])
        self.assertEqual(stats["plan_keys"], 2)
        self.assertEqual(len(stats["repeated_plan_changes"]), 2)
        for diff in stats["repeated_plan_changes"]:
            self.assertEqual(diff["changes"], {"registers_per_thread": 2})

    def test_shot_totals(self):
        row = case()
        row["launches_of_shots"] = {k: {"0": 1} for k in ("C", "K")}
        row["launches_between_shots"] = {"C": 1, "K": 1}
        row["public"]["second_copies"] = {}
        self.assertEqual(audit([row])["counts"]["launches"], 4)
        row["launches_between_shots"]["K"] = 2
        with self.assertRaisesRegex(ValueError, "shot total"):
            audit([row])

    def test_invalid_evidence(self):
        for section in ("peak", "warm", "rounds"):
            row = case()
            row["public"]["plans"]["C"][section][0] = ["different"]
            with self.assertRaisesRegex(ValueError, "different plan"):
                audit([row])
        for bad in (
            dict(other_launches_than_named=[]),
            dict(launches_said={"C": [1]}),
            dict(routes={"C": {}}),
            dict(second_copies={"C": dict(plan=["other"])}),
        ):
            row = case()
            row["public"].update(bad)
            with self.assertRaises(ValueError):
                audit([row])
        for bad in (True, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "registers"):
                audit([case(registers=bad)])
