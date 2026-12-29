"""Standalone CPU correspondence/diagnostic, not a normative package test.

Read the current helper bodies from uncertainty.py without importing native
MRLang. A null solve context is valid ONLY for this affine PyTorch fixture.
"""

import argparse
import ast
import itertools
import math
from contextlib import nullcontext
from pathlib import Path

import torch


def load(path):
    names = {"_local", "_sets", "_apart"}
    tree = ast.parse(path.read_text())
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in defs} == names
    module = ast.parse("from __future__ import annotations\n")
    module.body.extend(defs)
    env = dict(torch=torch, itertools=itertools, math=math, within=lambda _: nullcontext())
    exec(compile(module, str(path), "exec"), env)
    return env["_local"], env["_sets"], env["_apart"]


def masks(sets, apart):
    for n in (1, 2, 3, 6, 7, 20, 21, 300, 4096, 65536):
        k = sets(n)
        codes = torch.zeros(n, dtype=torch.int64)
        for bit, selected in zip(range(k - 1, -1, -1), apart((n,), k, "cpu"), strict=True):
            codes += selected.long() << bit
        want = sorted(sum(1 << bit for bit in c) for c in itertools.combinations(range(k), k // 2))
        assert codes.tolist() == want[:n]
        assert len(set(codes.tolist())) == n
        assert all(c.bit_count() == k // 2 for c in codes.tolist())
    assert sets(256**2) == 19 and sets(256**3) == 27
    print("10 mask-size cases, including all 65,536 voxel codes; count-only 256^3")


def exact_reference():
    # Each mask has all its basis weights tested, not a single random weight.
    # Three voxels, with distinct singleton codes; rectangular coordinate
    # maps include two real channels at one voxel on each side.
    src, dst = (0, 0, 1, 2), (0, 1, 1, 2)
    import random

    rng = random.Random(173230)
    for trial in range(500):
        matrix = [[rng.randrange(-2, 3) for _ in src] for _ in dst]
        if trial % 2 == 0:
            matrix = [[v if dst[o] == src[i] else 0 for i, v in enumerate(row)] for o, row in enumerate(matrix)]
        block_local = all(matrix[o][i] == 0 for o in range(len(dst)) for i in range(len(src)) if dst[o] != src[i])
        # Explicit basis action, followed by restriction outside the mask.
        universal = True
        for k in range(3):
            for o, v in enumerate(dst):
                if v == k:
                    weight = [int(q == o) for q in range(len(dst))]
                    pulled = [sum(matrix[q][i] * weight[q] for q in range(len(dst))) for i in range(len(src))]
                    universal &= all(pulled[i] == 0 for i, v in enumerate(src) if v != k)
        assert universal == block_local
    print("500 exact multichannel/rectangular-index universal-support checks")


class Outputs:
    space = (6,)
    voxels = 6
    names = [0]
    like = [((6,), torch.float32)]

    def view(self, w, i):
        return w[i]


class Source:
    def _locally(self, space):
        return space == (6,)


class Sensitivity:
    def __init__(self, a, b):
        self.x = torch.ones(6, dtype=torch.float32, requires_grad=True)
        x = self.x
        self.made = [torch.stack((x[0], x[1] + b*x[0], x[2] - a*x[0], x[3], x[4], x[5]))]

    def back(self, w):
        return list(torch.autograd.grad(self.made, [self.x], w, retain_graph=True))


def diagnostic(local, sets, apart):
    # Fixed-seed, deliberately constructed affine program. This does not
    # estimate false-admission rates for ordinary independent MRI programs.
    assert sets(6) == 4
    found = list(apart((6,), 4, "cpu"))
    assert [s.tolist()[:3] for s in found] == [[False, False, False], [False, True, True], [True, False, True], [True, True, False]]
    for seed in range(64):
        host = torch.Generator().manual_seed(seed)
        half = torch.randint(0, 2, (6,), generator=host).bool()
        if not half[0]:
            continue
        torch.randn(6, generator=host)  # rough half
        torch.randn(6, generator=host)  # highest bit
        w = torch.randn(6, generator=host)  # bit 2
        a, b = w[1], w[2]
        if a == 0 or b == 0:
            continue
        j = Sensitivity(a, b)
        admitted = local(j, [Source()], Outputs(), seed, 99)
        rows = torch.stack([j.back([v])[0] for v in torch.eye(6)])
        actual = rows.square().sum(1)
        assumed = j.back([torch.ones(6)])[0].square()
        assert not torch.equal(actual, assumed)
        print(f"seed {seed}, a={a.item()}, b={b.item()}, admitted={admitted}")
        print("true:", actual.tolist(), "all-ones:", assumed.tolist())
        # A later repair SHOULD reject. Never require the old fault to persist.
        return
    raise AssertionError("no eligible diagnostic seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent.parent / "src/mrlang/uncertainty.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    print("PyTorch", torch.__version__)
    local, sets, apart = load(args.source)
    masks(sets, apart)
    exact_reference()
    diagnostic(local, sets, apart)
