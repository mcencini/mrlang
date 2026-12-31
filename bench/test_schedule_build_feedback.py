"""Static compiler reports. Only opt-in checks invoke build tools."""

import os
import unittest
from pathlib import Path

from bench.schedule_build_feedback import (
    compile_host,
    compile_ptx,
    cuda_usage,
    stack_usage,
)

HERE = Path(__file__).with_name("fixtures")
LOG, sep, tail = (
    (HERE / "pressure_cuda126_sm86.txt").read_text().partition("Resource usage:")
)
USAGE, header, rest = (sep + tail).partition("64bit elf:")
ELF = header + rest


class Feedback(unittest.TestCase):
    def test_stack(self):
        # x86_64, -O3 -mno-red-zone -fstack-usage, fixtures/stack.cpp
        gcc14 = "stack.cpp:1:18:float sample(float, unsigned int)\t272\tstatic"
        clang18 = "stack.cpp:1:sample\t264\tstatic"
        self.assertEqual(
            stack_usage(gcc14)["float sample(float, unsigned int)"]["stack_bound"], 272
        )
        self.assertEqual(stack_usage(clang18)["sample"]["stack_bound"], 264)
        self.assertIsNone(
            stack_usage(clang18.replace("static", "dynamic"))["sample"]["stack_bound"]
        )
        self.assertEqual(
            stack_usage(clang18.replace("static", "dynamic,bounded"))["sample"][
                "stack_bound"
            ],
            264,
        )
        with self.assertRaises(ValueError):
            stack_usage(gcc14 + "\n" + gcc14)

    def test_cuda_126(self):
        self.assertEqual(
            cuda_usage("sm_86", ELF, USAGE, LOG)["pressure"],
            dict(
                required=None,
                max_threads=None,
                registers=51,
                stack=16,
                frame=16,
                local=0,
                static_shared=1024,
                spill_stores=12,
                spill_loads=12,
            ),
        )

    def test_missing_and_helper_data(self):
        partial = USAGE.replace("LOCAL:0", "")
        log = LOG.replace("properties for pressure", "properties for helper")
        facts = cuda_usage("sm_86", ELF, partial, log)["pressure"]
        self.assertEqual(facts["registers"], 51)
        self.assertEqual(facts["stack"], 16)
        for key in ("local", "frame", "spill_stores", "spill_loads"):
            self.assertIsNone(facts[key])
        row = cuda_usage(
            "sm_86",
            ELF,
            "",
            LOG.replace("12 bytes spill stores", "0 bytes spill stores"),
        )["pressure"]
        self.assertIsNone(row["stack"])
        self.assertEqual(row["spill_stores"], 0)
        self.assertEqual(row["spill_loads"], 12)

    def test_ambiguous(self):
        for usage, log in [
            (USAGE + USAGE, LOG),
            (USAGE, LOG + LOG),
            (USAGE.replace("REG:51", "REG:51 REG:51"), LOG),
            (USAGE, LOG.replace("sm_86", "sm_80")),
        ]:
            with self.assertRaises(ValueError):
                cuda_usage("sm_86", ELF, usage, log)

    @unittest.skipUnless(os.environ.get("MRLANG_CUDA126_BIN"), "optional offline tools")
    def test_compiled_cliff(self):
        tools = Path(os.environ["MRLANG_CUDA126_BIN"])
        for arch in ("sm_80", "sm_86"):
            for cap, registers, stack, spill in [
                (None, 54, 0, 0),
                (52, 52, 0, 0),
                (51, 51, 16, 12),
                (32, 32, 168, 164),
            ]:
                with self.subTest(arch=arch, cap=cap):
                    build = compile_ptx(HERE / "pressure.ptx", tools, arch, cap)
                    row = build["functions"]["pressure"]
                    self.assertEqual(
                        [
                            row[k]
                            for k in (
                                "registers",
                                "stack",
                                "frame",
                                "spill_stores",
                                "spill_loads",
                                "local",
                                "static_shared",
                            )
                        ],
                        [registers, stack, stack, spill, spill, 0, 1024],
                    )
        bounds = compile_ptx(HERE / "launch_bounds.ptx", tools, "sm_86", None)[
            "functions"
        ]
        self.assertEqual(bounds["fixed"]["required"], (16, 8, 2))
        self.assertEqual(bounds["bounded"]["max_threads"], 128)
        self.assertIsNone(bounds["unknown"]["max_threads"])

    @unittest.skipUnless(os.environ.get("MRLANG_X86_CXX"), "optional x86 compilers")
    def test_compiled_stack(self):
        for compiler in os.environ["MRLANG_X86_CXX"].split():
            with self.subTest(compiler=compiler):
                build = compile_host(HERE / "stack.cpp", compiler)
                (row,) = build["functions"].values()
                self.assertEqual(row["qualifier"], "static")
                self.assertGreaterEqual(row["stack_bound"], 256)
