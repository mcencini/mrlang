"""Whether NVIDIA's compiler takes the code for a card, without making any: every file
under runtime/cuda, and of the kernels that the compiler generates every N-th.

    python tools/check_cuda.py [--every N] TOOLKIT ...
    python tools/check_cuda.py --fetch 12.6.3 build/cuda-12.6.3

A processor's build cannot see a function for the card that the host calls, as the marks
are empty there, and versions differ in what they refuse.  Only the front ends run (for
the card within ``cudafe++``) and the host's compiler, without code, on what they leave
it: some seconds a file.  ``--fetch`` unpacks the parts of a
toolkit that this needs, some 100 MB; neither a card nor its driver is needed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request

import build_lines
from toolchain import ROOT

SOURCE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# The last two are for tools/machine_code.py.
PARTS = "cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_cuobjdump", "cuda_nvdisasm"
# These need cuFFT's headers as well.
CUFFT = "callbacks.cu", "nufft_callbacks.cu", "nufft_sense.cu"
SKIPPED = re.compile(r"\b(cicc|ptxas|fatbinary|rm)\b")


def fetch(version: str, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{SOURCE}redistrib_{version}.json") as page:
        listed = json.load(page)
    for part in PARTS:
        given = listed[part]["linux-x86_64"]
        with urllib.request.urlopen(SOURCE + given["relative_path"]) as page:
            data = page.read()
        if hashlib.sha256(data).hexdigest() != given["sha256"]:
            sys.exit(f"{part} {version}: not the file that NVIDIA lists")
        unpack = ["tar", "--strip-components=1", "-xJf", "-", "-C", str(out)]
        subprocess.run(unpack, input=data, check=True)


def refused(toolkit: pathlib.Path, unit: pathlib.Path, work: pathlib.Path) -> str:
    """What the front ends of this toolkit say against a file."""
    lines = ROOT / "runtime" / "cuda" / "lines"
    ours = unit.is_relative_to(ROOT / "runtime") and unit.parent != lines
    run = [str(toolkit / "bin" / "nvcc"), "-std=c++17", "-I"]
    run += [str(ROOT / "runtime" if ours else lines), "--dryrun", "-c", str(unit)]
    run += ["-gencode", "arch=compute_60,code=compute_60"]
    with tempfile.TemporaryDirectory(dir=work) as own:
        # It names each step, and the variables that the steps read.
        steps = subprocess.run(
            [*run, "-o", f"{own}/unit.o"], cwd=own, capture_output=True, text=True
        ).stderr
        script, ran = ["set -e"], False
        for step in steps.splitlines():
            step = step.removeprefix("#$ ")
            if given := re.match(r"(\w+)=(.*)", step):
                value = shlex.quote(given[2].strip().strip('"'))
                script.append(f"export {given[1]}={value}")
            elif SKIPPED.search(step.split(" ")[0]):
                continue
            elif "cudafe++" in step or " -E " in step:
                script.append(re.sub(r"/tmp/(?=tmpxft)", f"{own}/", step))
                ran = ran or "cudafe++" in step
                if stub := re.search(r'--stub_file_name "([^"]+)"', step):
                    # What the card's compiler would write, which this does without.
                    script.append(f"touch {shlex.quote(f'{own}/{stub[1]}')}")
            elif re.search(r"cudafe1\.cpp\"? ", step):  # what the host's compiler gets
                step = re.sub(r"/tmp/(?=tmpxft)", f"{own}/", step)
                script.append(step.replace(" -c ", " -fsyntax-only -w ", 1))
        if not ran:
            return f"nvcc names no front end:\n{steps}"
        done = subprocess.run(
            ["bash", "-c", "\n".join(script)], cwd=own, capture_output=True, text=True
        )
        return done.stderr if done.returncode else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("toolkits", nargs="+", type=pathlib.Path)
    parser.add_argument("--fetch", metavar="VERSION", help="unpack a toolkit there")
    parser.add_argument("--every", type=int, default=0, help="generated kernels too")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.fetch, args.toolkits[0])
        return
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        units = sorted((ROOT / "runtime" / "cuda").rglob("*.cu"))
        units = [u for u in units if u.name not in CUFFT]
        if args.every:
            units += build_lines.for_cards(build_lines.emitted(work))[:: args.every]
        jobs = [(t.resolve(), u, work) for t in args.toolkits for u in units]
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            said = list(pool.map(lambda job: refused(*job), jobs))
    bad = 0
    for (toolkit, unit, _), text in zip(jobs, said, strict=True):
        if text:
            bad += 1
            print(f"{toolkit.name} refuses {unit.name}:\n{text}")
    print(f"{len(units)} files, {len(args.toolkits)} toolkits: {bad} refused")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
