"""What a card's kernels became in its machine code: loads that are slower than they
look, and arithmetic that went missing.

    PYTHONPATH=src NVCC=... python tools/machine_code.py FILE.cu ... [--against REF]

Each file, a unit that mri-emit-lines wrote (tools/build_lines.py --emit,
bench/traffic.py --units) or one of runtime/cuda, is compiled to the text we ship, that
for an A40, and read back with cuobjdump. It fails where the text holds instructions of
newer cards only, which a driver refuses. A kernel should have

- no *stack* loads: an array read at a place known only at run time lies in the card's
  memory, up to 8 times slower;
- no *generic* loads: the compiler lost track of which memory a pointer means.

``--against REF`` compiles the same unit with the headers of a commit as well, and tells
which kernels changed. Fewer floating-point operations without a reason means that
ptxas proved code dead and deleted it: PTX does not show that, nor does any test on a
processor. What the older one had too is no fault then. The branch for more than
8 coefficients, which seldom runs and takes the stack, is left out. Only instructions
are counted, not how often they run: that is bench/traffic.py. cuobjdump and nvdisasm
come with CUDA's toolkit or from conda (-c nvidia cuda-cuobjdump cuda-nvdisasm).
"""

import argparse
import io
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: Instructions of a kernel by what they do (Volta and later).
KINDS = {
    "shared": r"\bLDS\b",
    "stored": r"\bSTS\b",
    "card": r"\b(LDG|STG)\b",
    "generic": r"\b(LD|ST)\b",
    "stack": r"\b(LDL|STL)\b",
    "float": r"\b(FFMA|FMUL|FADD)",
}
SLOW = "generic", "stack"
#: For an A40, out of the text that is shipped for every card: its driver refuses the
#: whole file for one instruction that this text's generation does not know.
SHIPPED = "arch=compute_60,code=sm_86"


def counted(sass: str) -> dict[str, dict[str, int]]:
    """Instructions of each kernel in what ``cuobjdump -sass`` printed."""
    kernels: dict = {}
    now = None
    for line in sass.splitlines():
        if "Function :" in line:
            now = kernels.setdefault(line.split()[-1], dict.fromkeys(KINDS, 0))
        elif now is not None and re.match(r"\s+/\*[0-9a-f]{4,}\*/\s", line):
            what = line.split("*/", 1)[1]
            for kind, pattern in KINDS.items():
                now[kind] += bool(re.search(pattern, what))
    return kernels


def machine_code(unit: pathlib.Path, headers: pathlib.Path) -> dict:
    nvcc = os.environ.get("NVCC", "nvcc")
    dump = pathlib.Path(nvcc).with_name("cuobjdump")
    flags = ["-O3", "-std=c++17", "-gencode", SHIPPED]
    flags += ["-ccbin", os.environ.get("CXX", "g++"), "-I", headers]
    with tempfile.TemporaryDirectory() as work:
        obj = pathlib.Path(work) / "unit.o"
        subprocess.run([nvcc, *flags, "-c", unit, "-o", obj], check=True)
        path = f"{dump.parent}{os.pathsep}{os.environ['PATH']}"
        env = os.environ | {"PATH": path}  # it calls nvdisasm
        run = [dump if dump.exists() else "cuobjdump", "-sass", obj]
        said = subprocess.run(run, check=True, stdout=subprocess.PIPE, env=env)
    return counted(said.stdout.decode())


def sources(ref: str | None, out: pathlib.Path) -> pathlib.Path:
    """``runtime`` as it is, or was at a commit, without the branch for any rank."""
    if ref:
        _archive(ref, out)
    else:
        no = shutil.ignore_patterns("*.so", "*.o", "*.a")
        shutil.copytree(ROOT / "runtime", out / "runtime", ignore=no)
    header = out / "runtime" / "cuda" / "lines" / "lines.cuh"
    text = header.read_text()
    header.write_text(re.sub(r"default: middle_tile<0>\(.*?\);", "default:;", text))
    return out


def _archive(ref: str, out: pathlib.Path) -> None:
    run = ["git", "-C", ROOT, "archive", ref, "runtime"]
    packed = subprocess.run(run, check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(packed)).extractall(out, filter="data")


def readable(name: str) -> str:
    said = subprocess.run(["c++filt", name], capture_output=True, text=True)
    name = said.stdout.strip() or name
    return re.sub(r"mrlang_k_\w+?::|mrlang_lines::|\(.*", "", name)[:90]


def faults(now: dict, before: dict | None) -> list[str]:
    least = before or dict.fromkeys(KINDS, 0)
    was = ", {} before" if before else ""
    found = [
        f"{now[k]} {k} loads and stores" + was.format(least[k])
        for k in SLOW
        if now[k] > least[k]
    ]
    if before and now["float"] < 0.99 * before["float"]:
        found.append(f"{now['float']} float operations, {before['float']} before")
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    p.add_argument("unit", nargs="+", type=pathlib.Path)
    p.add_argument("--against", metavar="REF", help="a commit whose headers to compare")
    p.add_argument("--all", action="store_true", help="kernels without a fault as well")
    a = p.parse_args()
    lines, bad = pathlib.Path("runtime", "cuda", "lines"), 0
    with tempfile.TemporaryDirectory() as work:
        new, old = pathlib.Path(work, "new"), pathlib.Path(work, "old")
        sources(None, new)
        if a.against:
            sources(a.against, old)
        for unit in map(pathlib.Path.resolve, a.unit):

            def read(at, unit=unit):
                ours = unit.is_relative_to(ROOT / "runtime")
                return machine_code(
                    at / unit.relative_to(ROOT) if ours else unit, at / lines
                )

            now, before = read(new), read(old) if a.against else {}
            print(f"{unit.name}: {len(now)} kernels")
            for name, has in now.items():
                said = faults(has, before.get(name))
                bad += len(said)
                if said or a.all:
                    each = ", ".join(f"{k} {n}" for k, n in has.items())
                    print(f"  {readable(name)}: {each}")
                for s in said:
                    print(f"    FAULT: {s}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
