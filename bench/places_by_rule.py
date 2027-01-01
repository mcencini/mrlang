"""Whole solves a few places at a time on a card, cut by the rule of the factors
(runtime/common/cut.h), against the kinds of products that ``_layout.py`` knows (its
``Flat`` and ``Several``) and against all places at once.

    python bench/places_by_rule.py [--device cuda] [--small] [--only phase ...]

A line a case, solver and way: ms an iteration, the peak beside the data in MiB, places
at a time, and how far the image is from that of the whole after ten times the steps.
``kinds``: specialized place and frame layouts; ``rule``: the same by the general rule;
``whole``: all places at once; ``default``: what the planner takes today.
"""

import argparse
import contextlib
import functools

import mrlang as mr
import torch
from around_image import compare, lines, scene, smooth
from mrlang import _items, _places, _stream

SHAPES = [(96, 128, 128), (32, 192, 192), (192, 192, 192), (256, 256, 256)]
PLAN = _places.plan


def by_rule(sizes, normal, priors, b, device, applications, vectors, terms=(), **_):
    device = _stream._device(device)
    made = None
    if b.dtype == torch.complex64 and applications >= 4:
        made = _items.plan(
            normal,
            priors,
            b,
            device,
            applications,
            float(vectors),
            terms,
            sure=True,
            rule_only=True,
        )
    record(sizes, made)
    return made


def record(sizes, made):
    if made is None:
        sizes.append(("whole", 0))
    elif isinstance(made, _items.Items):
        sizes.append(("rule" if made.few is not None else "frames", made.size))
    else:
        sizes.append(("places", made.size))


def by_kinds(sizes, *args, **how):
    made = PLAN(*args, **how)
    record(sizes, made)
    return made


@contextlib.contextmanager
def way(name, sizes, few):
    plan = {
        "rule": functools.partial(by_rule, sizes),
        "kinds": functools.partial(by_kinds, sizes),
        "default": functools.partial(by_kinds, sizes),
        "whole": lambda *a, **k: None,
    }[name]
    asked = few if name in ("kinds", "rule") else -1
    was = _places.plan, _places._asked, _items._few_of
    if name == "kinds":
        # A plain CPU product would otherwise reuse the general rule in
        # both arms. Leave the existing separate-frame binder available.
        _items._few_of = lambda *a, **k: None
    if name == "whole":
        sizes.append(("whole", 0))
    _places.plan, _places._asked = plan, lambda: asked
    try:
        yield
    finally:
        _places.plan, _places._asked, _items._few_of = was


def cases(shape, coils, device):
    image, maps = scene(shape, coils)
    maps, image = maps.to(device), image.to(device)
    mask = lines(shape, 1).to(device)

    def sense(k=1, m=maps):
        return mr.Sense(m, mask=lines(shape, k).to(device))

    def turn(k):
        return mr.Diagonal(smooth(shape, 20 + k).to(device), shape)

    yield "plain", mr.Sense(maps, mask=mask), image
    yield "bfloat16", mr.Sense(maps, mask=mask, storage=torch.bfloat16), image
    yield "phase", mr.Sense(maps, mask=mask) @ turn(0), image
    yield "shots", mr.stack([sense(k) @ turn(k) for k in range(3)]), image
    if max(shape) < 192:
        frames = torch.stack([lines(shape, k) for k in range(6)]).to(device)
        series = mr.Sense(maps, mask=frames, image_shape=(6, *shape))
        yield "frames", series, image.expand(6, *shape).contiguous()
        rank = torch.linalg.qr(torch.randn(6, 3, dtype=torch.complex64))[0].mH
        some = mr.Sense(maps, mask=frames, basis=rank.to(device))
        yield "rank 3", some, image.expand(3, *shape).contiguous()


def solves(A, b, step):
    def fista(n):  # its shifts are drawn anew, the same for every way
        wave = mr.priors.Wavelet((-3, -2), 1e-3)
        return mr.fista(A.N, b, wave, iters=n, step=step)

    return {"cg": lambda n: mr.cg(A.N, b, lam=0.05, iters=n), "fista": fista}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--small", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--coils", type=int, default=8)
    a = p.parse_args()
    torch.manual_seed(151)
    device = torch.device(a.device)
    for shape in [(20, 48, 40)] if a.small else SHAPES:
        for name, A, image in cases(shape, a.coils, device):
            if a.only and name not in a.only:
                continue
            solvers = solves(A, A.H(A(image)), 0.2 if name == "shots" else 0.5)
            for solver, run in solvers.items():
                sizes: dict = {}

                def one(w, n, run=run, sizes=sizes):
                    with way(w, sizes.setdefault(w, []), 4 if a.small else 1):
                        return run(n)

                ways = {
                    w: functools.partial(one, w)
                    for w in ("whole", "kinds", "rule", "default")
                }
                compare(f"{shape} {name} {solver}", ways, a.device, 10)
                routes = {w: sorted(set(s)) for w, s in sizes.items()}
                print("  routes and widths:", routes, flush=True)
                if not any(route == "rule" for route, _ in routes.get("rule", [])):
                    print(
                        "  no general cut: exclude from replacement evidence",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
