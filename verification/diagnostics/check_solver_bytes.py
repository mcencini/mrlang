"""Replay shape, budget and allocator oracles on optimized native machine code."""

import math
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLAGS = (
    "-O3",
    "-std=c++17",
    "-fPIC",
    "-fvisibility=hidden",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-march=x86-64-v3",
)


def run(cxx, folder):
    def build(name, extra=()):
        check = runpy.run_path(str(ROOT / f"compiler/test/test_{name}_sizes.py"))
        exe = folder / name
        text = check["CHECK"]
        if name == "scratch":
            # Observe the actual allocator path, including malloc fallback.
            observations = {
                "static bool deny_allocations": (
                    "static uintptr_t address = 0;\n"
                    "static unsigned page_attempts = 0;\n"
                    "static bool deny_allocations"
                ),
                (
                    "return deny_allocations ? ENOMEM : "
                    "__real_posix_memalign(p, align, size);"
                ): """
  if (deny_allocations || ++page_attempts == 2) return ENOMEM;
  const int result = __real_posix_memalign(p, align, size);
  if (!result) {
    address = reinterpret_cast<uintptr_t>(*p);
    assert(address % align == 0);
  }
  return result;
""",
                "4 * 1024 * 1024": "4 * 1024 * 1024, 4 * 1024 * 1024",
                "mrlang_give(nullptr);": (
                    "assert(page_attempts == 2); mrlang_give(nullptr);"
                ),
                "void *p = mrlang_take(bytes);": (
                    "address = 0;\n    void *p = mrlang_take(bytes);"
                ),
                "assert(p != nullptr);": """
    assert(p != nullptr);
    assert(reinterpret_cast<uintptr_t>(p) % alignof(std::max_align_t) == 0);
    if (bytes == 4 * 1024 * 1024)
      assert((page_attempts == 1) == (address != 0));
    if (address) {
      assert(reinterpret_cast<uintptr_t>(p) == address + header);
      assert(reinterpret_cast<uintptr_t>(p) % 64 == 0);
    }
""",
            }
            for old, new in observations.items():
                if text.count(old) != 1:
                    raise RuntimeError(f"unrecognized allocator probe at {old}")
                text = text.replace(old, new)
        subprocess.run(
            [
                cxx,
                *FLAGS,
                "-I",
                ROOT,
                "-I",
                ROOT / "runtime",
                *extra,
                "-x",
                "c++",
                "-",
                "-o",
                exe,
            ],
            input=text,
            text=True,
            check=True,
        )
        return check, exe

    def compare(exe, cases):
        rows = [" ".join(map(str, row)) for row in cases]
        check = subprocess.run(
            [exe], input="\n".join(rows), text=True, stdout=subprocess.PIPE, check=True
        )
        if int(check.stdout) != len(rows):
            raise RuntimeError("incomplete replay")
        print(cxx, exe.name, len(rows), flush=True)

    def products(check):
        for shape in check["cases"](173):
            size = math.prod(shape)
            kind = 1 if any(s < 0 for s in shape) else 2 if size > check["MAX"] else 0
            want = (-1, -1) if kind else (size, (size + 1) // 2)
            yield len(shape), kind, *want, *shape

    check, exe = build("solver")
    compare(exe, products(check))
    check, exe = build("budget")
    compare(exe, check["cases"](173))
    check, exe = build("training_budget")
    compare(
        exe,
        (
            (*r, check["expected"](r))
            for seed in (173, 283, 20261230)
            for extreme in (False, True)
            for r in check["cases"](seed, extreme)
        ),
    )
    _, exe = build(
        "scratch",
        (ROOT / "runtime/cpu/scratch.cpp", "-Wl,--wrap=malloc,--wrap=posix_memalign"),
    )
    subprocess.run([exe], check=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for compiler in sys.argv[1:] or ["g++"]:
            run(compiler, Path(work))
