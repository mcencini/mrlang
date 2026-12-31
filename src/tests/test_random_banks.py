"""Banks of coil maps in the compiler's non-uniform transforms (emitGridded), drawn at
random, against direct sums in double precision: maps for every coefficient or one for
all, phases, weights, a basis, storage in 16 bits, any split of the first axis.  And
arrays shorter than the kernel reads: it says so before the first sample is touched.

    MRLANG_BANKS=0:300 python -m pytest src/tests/test_random_banks.py
"""

import collections
import os
import random

import mrlang as mr
import torch
from mrlang._apply import form
from test_gridded import (  # noqa: F401  (fixtures)
    Scan,
    built,
    forms,
    normal,
    off,
    points,
    pytestmark,
)

FIRST, LAST = map(int, os.environ.get("MRLANG_BANKS", "0:12").split(":"))
VOLUMES = [(14, 12, 16), (10, 12, 14), (9, 16, 12), (12, 14, 9), (16, 12, 16)]


def drawn(points, seed):  # noqa: F811
    """An encoding and what it does to an image there, and to samples back."""
    r = random.Random(seed)
    n = r.choice(VOLUMES)
    scan = Scan(points, n, count=r.choice([40, 60, 90]), seed=seed, touch=True)
    coils, rank = r.randint(1, 3), r.randint(2, 6)
    shape = (rank, *n)
    storage = r.choice([None, torch.bfloat16])
    own = r.random() < 0.5  # maps for every coefficient
    raw = scan.noise(coils, rank if own else 1, *n)
    C = mr.Coils(raw, shape, storage)
    if storage:
        raw = torch.view_as_complex(torch.view_as_real(raw).to(storage).float())
    maps, first = raw.cdouble(), C
    if (phase := r.random() < 0.5) and r.random() < 0.85:
        p = scan.noise(*shape)
        first, maps = C @ mr.Multiply(p, n), maps * p.cdouble()
    else:
        phase = False
    w, basis = scan.noise(scan.count), scan.noise(rank, 5)
    rows = (basis.repeat_interleave(scan.count // 5, 1) * w).cdouble()
    A = scan.operator(first, coils, w, basis)

    def there(x):
        return (scan.exact(maps * x) * rows).sum(1)

    def back(y):
        z = maps.conj() * scan.exact_back(y[:, None] * rows.conj())
        return z.sum((0, 1) if phase else 0)

    x = scan.noise(*(n if phase else shape))
    word = ("own" if own else "shared", "phase" if phase else "", str(storage)[6:])
    return scan, A, C, x, scan.noise(coils, scan.count), there, back, word, r


def test_random_banks(points, built, forms):  # noqa: F811
    seen, wrong = collections.Counter(), []
    for seed in range(FIRST, LAST):
        scan, A, C, x, s, there, back, word, r = drawn(points, seed)
        for name, op, given, want in (
            ("A", A, x, there(x)),
            ("A.H", A.H, s, back(s)),
            ("A.N", normal(A), x, back(there(x))),
        ):
            text, args = form(op, device=torch.device("cuda"))
            if text not in forms:
                seen["not shipped", word[0]] += 1
                continue
            how = {"threads": r.choice([1, 8, 32]), "slabs": r.choice([0, 1])}
            got, calls = scan.run(built, op, given, **how)
            seen[name, *word] += 1
            if not off(got, want) < 1e-3:
                wrong.append((seed, name, word, how, off(got, want)))
            # The bank itself, one coil or one coefficient short.
            for axis in (0, 1):
                size = C.weights.shape[axis]
                # One is for all; A.N has as many coils as the bank it is given.
                if size < 3 or (name == "A.N" and axis == 0):
                    continue

                def short(op, axis=axis, size=size, bank=C.weights):
                    lib, args = built(op)
                    return lib, [
                        a.narrow(axis, 0, size - 1) if a is bank else a for a in args
                    ]

                _, calls = scan.run(short, op, given, refused=True, **how)
                seen["refused", "coils" if axis == 0 else "coefficients"] += 1
                assert not calls, (seed, name, axis)
    print(dict(seen))
    assert not wrong, wrong[:5]
    assert sum(n for k, n in seen.items() if k[0][0] == "A") > LAST - FIRST
