"""Scratch: maps packed into 32 bits beside maps as they are (storage=torch.complex64):
check.py product|fista|admm N COILS."""

import json
import sys
import time

import mrlang as mr
import torch
from cases import CASES, _lines
from mrlang import _layout

what, n, coils = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
like = {
    "product": "cg-lines-256x256x256-c8",
    "fista": "fista-wavelet-lines-256x256x256-c8",
    "admm": "admm-tv-lines-192x192x192-c8",
}[what]
case = type(CASES[like])(CASES[like].kind, (n,) * 3, coils)
maps, truth, mask = _lines(case, "cuda")
STORED = {"exact": torch.complex64, "packed": None, "bf16": torch.bfloat16}


def far(a, b):
    return float((a - b).norm() / b.norm())


def encoding(way):
    return mr.Sense(maps, tuple(truth.shape), mask=mask, storage=STORED[way])


def timed(run, times):
    run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before, best = torch.cuda.memory_allocated(), 1e9
    for _ in range(times):
        start = time.perf_counter()
        out = run()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()
    return out, 1e3 * best, peak / 2**20, (peak - before) / 2**20


A = encoding("exact")
b = A.H(A(truth))  # not by the kernels in question
weight, step = 1e-3 * float(b.abs().max()), 0.95 / float(mr.max_eig(A.N, b))
target = torch.roll(truth, 3, 0)
del A


def solve(N, b, iters):
    if what == "fista":
        prior = mr.priors.Wavelet((0, 1, 2), weight)
        return mr.fista(N, b, prior, step=step, iters=iters)
    prior = mr.priors.TotalVariation((0, 1, 2), weight)
    return mr.admm(N, b, prior, iters=iters, cg_iters=5)


found, slopes = {}, {}
for way in STORED:
    N = encoding(way).N
    line = {"what": what, "n": n, "coils": coils, "way": way}
    wavelet = [mr.priors.Wavelet((0, 1, 2), weight)]
    R = _layout.rounded(N, wavelet, torch.device("cuda", 0))
    line["rounds"] = R is not N
    if what == "product":
        found[way], line["ms"], line["peak"], line["own"] = timed(lambda: R(truth), 20)
        z = b / b.norm() * truth.norm()
        p, q = torch.vdot(z.ravel(), R(truth).ravel()), torch.vdot(
            R(z).ravel(), truth.ravel()
        )
        line["not hermitian"] = float((p - q).abs() / p.abs())
        line["apart"] = far(found[way], found["exact"])
        print(json.dumps(line), flush=True)
        continue
    for iters in (5, 40):
        x, line["ms"], line["peak"], line["own"] = timed(
            lambda: solve(N, b, iters), 5 if iters == 5 else 1
        )
        line["iters"] = iters
        found[way, iters] = x.cpu()
        line["apart"] = far(found[way, iters], found["exact", iters])
        line["to the truth"] = far(x, truth)
        print(json.dumps(line), flush=True)
        del x
    given = b.clone().requires_grad_()
    out = solve(N, given, 5)
    (out - target).abs().square().sum().backward()
    slopes[way] = given.grad.cpu()
    line = {"what": "gradient of " + what, "way": way}
    line["apart"] = far(slopes[way], slopes["exact"])
    print(json.dumps(line), flush=True)
    del given, out
