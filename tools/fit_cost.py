# ruff: noqa: B023, E402, E501, F821, UP038
"""Fit the device numbers of src/mrlang/_cost.py to the timings on record.

    python tools/fit_cost.py

Prints the fitted numbers and, for every measurement, the model's time and
its ratio to the measured one.  Needs scipy.  The numbers go into
``_cost.DEVICES`` by hand: this is a record of how they were found, to be
replaced by a probe that runs on the user's machine.
"""

import itertools
import math
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mrlang import _cost

rows = [(n, s, c, t, math.sqrt(lo * hi)) for n, s, c, t, (lo, hi) in _cost.MEASURED]
found = [_cost.estimate(n, s, c, t) for n, s, c, t, _ in rows]


def residuals(p):
    d = _cost.Device("fit", *np.exp(p))
    return [
        math.log(e.seconds(d) * 1e3 / r[4]) for e, r in zip(found, rows, strict=False)
    ]


best = None
for start in itertools.product(
    [1e9, 1e10, 1e11], [1e8, 1e9, 1e10], [1e9, 1e10, 1e11], [1e-6, 1e-5, 1e-4]
):
    r = least_squares(residuals, np.log(start))
    if best is None or r.cost < best.cost:
        best = r

names = ("bandwidth", "transform", "fused", "launch")
print(", ".join(f"{n} {v:.3g}" for n, v in zip(names, np.exp(best.x), strict=False)))
d = _cost.Device("fit", *np.exp(best.x))
for e, r in zip(found, rows, strict=False):
    t = e.seconds(d) * 1e3
    print(
        f"{r[0]:13s}{str(r[1]):16s} {r[2]} coils  measured {r[4]:7.2f} ms  "
        f"model {t:7.2f} ms  ratio {t / r[4]:.2f}"
    )
