"""One-thread comparison of public CPU plans on rotating two-decay signals."""

from statistics import median
from time import perf_counter

import mrlang as mr
import torch
from mrlang._tune_dictionary import retained_bytes
from test_dictionary import decays, image


def compare(count, k, n):
    atoms = decays(count, k, torch.complex64)
    x, _, _ = image(atoms, (n,), torch.complex64)
    reference = None
    for name, build in (
        ("ordinary", lambda: mr.Dictionary(atoms)),
        ("stream", lambda: mr.CompactDictionary(atoms, native=True)),
        ("compiled", lambda: mr.CompactDictionary(atoms).compile()),
    ):
        start = perf_counter()
        d = build()
        found = d.match(x)
        projected = d.project(x.clone())
        cold = perf_counter() - start
        calls = []
        for _ in range(7):
            buf = x.clone()
            start = perf_counter()
            d.match(x)
            d.project(buf)
            calls.append(perf_counter() - start)
        if reference is None:
            reference = found.index, projected
        changed = int((reference[0] != found.index).sum())
        rel = float((projected - reference[1]).norm() / reference[1].norm())
        print(
            f"{count} x {k}, {n} {name} {retained_bytes(d)} bytes "
            f"{cold*1e3:.3f} ms cold {median(calls)*1e3:.3f} ms warm "
            f"{changed} labels {rel:.3g} rel."
        )
        del d


if __name__ == "__main__":
    torch.set_num_threads(1)
    # Load imports and the native module before any timed construction.
    mr.Dictionary(torch.eye(32)).match(torch.ones(32, 1))
    compare(513, 5, 2048)
    compare(8192, 10, 1024)
