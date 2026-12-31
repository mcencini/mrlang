"""The checked-in ELF excerpt works on any host. Regeneration is opt-in."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from bench.schedule_launch_limits import check, requirements

HERE = Path(__file__).with_name("fixtures")
DUMP = (HERE / "launch_bounds_sm86_cuda126.txt").read_text()


class Limits(unittest.TestCase):
    def test_exact_or_maximum(self):
        facts = requirements(DUMP, "sm_86")
        self.assertEqual(facts["bounded"]["max_threads"], 128)
        self.assertEqual(check(facts["bounded"], (128, 1, 1)), "within recorded bounds")
        self.assertEqual(check(facts["bounded"], (64, 2, 2)), "too many threads")
        self.assertEqual(check(facts["fixed"], (16, 8, 2)), "within recorded bounds")
        self.assertEqual(check(facts["fixed"], (32, 8, 1)), "wrong block shape")
        self.assertEqual(check(facts["unknown"], (32, 8, 1)), "unknown")

    def test_reject_ambiguous_evidence(self):
        for bad in (
            DUMP + DUMP,
            DUMP.replace("sm=86", "sm=80"),
            DUMP.replace("toolkit=126", "toolkit=127"),
            DUMP.replace(".nv.info.fixed", ".nv.info.bounded"),
            DUMP.replace("0x40 0x2 0x1", "0x40 0x2"),
            DUMP.replace("0x10 0x8 0x2", "0x10 0x0 0x2"),
        ):
            with self.assertRaises(ValueError):
                requirements(bad, "sm_86")
        for block in [(True, 1, 1), (32, 0, 1), (8, 8), (-1, 4, 1)]:
            with self.assertRaises(ValueError):
                check(requirements(DUMP, "sm_86")["fixed"], block)

    @unittest.skipUnless(
        os.environ.get("MRLANG_CUDA126_BIN"), "optional CUDA 12.6 offline tools"
    )
    def test_offline_regeneration(self):
        tools = Path(os.environ["MRLANG_CUDA126_BIN"])
        with tempfile.TemporaryDirectory() as work:
            cubin = Path(work) / "bounds.cubin"
            subprocess.run(
                [
                    tools / "ptxas",
                    "-arch=sm_86",
                    HERE / "launch_bounds.ptx",
                    "-o",
                    cubin,
                ],
                check=True,
            )
            actual = subprocess.check_output(
                [tools / "cuobjdump", "-elf", cubin], text=True
            )
        self.assertEqual(requirements(actual, "sm_86"), requirements(DUMP, "sm_86"))
