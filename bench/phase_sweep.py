"""One fresh process per timing and peak. Never fork a CUDA context."""

import argparse
import itertools
import json
import os
import random
import subprocess
import sys

from .phase_response import KINDS, measure


def cases():
    rows = list(
        itertools.product((17, 48), KINDS, (20, 80), (False, True), (None, 8 << 20))
    )
    random.Random(294254).shuffle(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for n, kind, snr, compact, budget in cases():
        if args.device == "cuda":
            command = [
                sys.executable,
                "-m",
                "bench.phase_response",
                "--device",
                "cuda",
                "--size",
                str(n),
                "--kind",
                kind,
                "--snr",
                str(snr),
            ]
            if compact:
                command.append("--compact")
            if budget is not None:
                command.extend(["--budget", str(budget)])
            subprocess.run(command, check=True)
            continue
        pid = os.fork()
        if pid == 0:
            row = measure(n, kind, snr, compact, 5, budget)
            print(json.dumps(row, allow_nan=False), flush=True)
            os._exit(0)
        if os.waitpid(pid, 0)[1]:
            raise RuntimeError((n, kind, snr, compact, budget))
