"""One Linux child per CPU timing and peak. Fork before native kernels load."""

import itertools
import json
import os
import random

from .phase_response import KINDS, measure


def cases():
    rows = list(
        itertools.product((17, 48), KINDS, (20, 80), (False, True), (None, 8 << 20))
    )
    random.Random(294254).shuffle(rows)
    return rows


if __name__ == "__main__":
    for n, kind, snr, compact, budget in cases():
        pid = os.fork()
        if pid == 0:
            row = measure(n, kind, snr, compact, 5, budget)
            print(json.dumps(row, allow_nan=False), flush=True)
            os._exit(0)
        if os.waitpid(pid, 0)[1]:
            raise RuntimeError((n, kind, snr, compact, budget))
