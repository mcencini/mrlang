"""Private common-library build for CPU schedule admission."""

import argparse
import json
import subprocess
from pathlib import Path
from time import perf_counter_ns

from bench.schedule_cpu_waits_build import build


def make(dest, compiler):
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[
        0
    ]
    start = perf_counter_ns()
    build(dest, compiler, clean=True, admission=True)
    elapsed = perf_counter_ns() - start
    path = dest / "lines_cpu_x86-64-v4.so"
    meta = dict(
        compiler=compiler,
        version=version,
        build_ns=elapsed,
        library_bytes=path.stat().st_size,
    )
    (dest / "admission.json").write_text(json.dumps(meta))
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--compiler", choices=("g++", "clang++"), required=True)
    args = parser.parse_args()
    make(args.dest, args.compiler)
