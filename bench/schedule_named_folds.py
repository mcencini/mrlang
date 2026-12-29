"""Measure named native CPU plans on six development Sense products.

Use one fresh process per workload with OMP_NUM_THREADS and MKL_NUM_THREADS
set to match --threads. Use --automatic to interleave an unnamed control.
See docs/design/cpu-named-folds.md for the library and reference checks.
"""

import argparse
import json

from bench import schedule_cpu_routes as routes

# workload -> routes key, sampling pattern, acquired lattice points
CASES = {
    "split": ("3x2-control", "shifted", 1408),
    "together": ("3x2-control", "explicit", 1408),
    "pf48": ("pf48", "explicit", 864),
    "pf96": ("pf96", "explicit", 2880),
    "plane256": ("plane256", "explicit", 16384),
    "plane512": ("plane512", "explicit", 65536),
}


def product(workload, context):
    import mrlang as mr
    import torch
    from mrlang import _lattice

    key, pattern, acquired = CASES[workload]
    shape, stride = routes.CASES[key]
    mask = routes._mask(pattern, shape, stride, partial=key.startswith("pf"))
    operator = "adjoint" if key.startswith("plane") else "normal"
    case = dict(
        context,
        workload=workload,
        shape=shape,
        operator=operator,
        pattern=pattern,
        acquired=int(mask.count_nonzero()),
        seed=404,
    )
    fold = routes._grid(_lattice, mask, shape, case)
    if fold != stride * 2 or case["acquired"] != acquired:
        raise routes.Miss("unexpected sampling lattice")
    if len(shape) == 3:
        mask = mask[..., None]
    gen = torch.Generator().manual_seed(case["seed"])

    def random(size):
        return torch.randn(size, dtype=torch.complex64, generator=gen)

    maps = random((8, *shape))
    sense = mr.Sense(maps, mask=mask)
    target = sense.H if operator == "adjoint" else sense.N
    x, before = random(target.ishape), random(target.oshape)
    case.update(input=list(x.shape), output=list(before.shape))
    op = _lattice.stand_in(target, x.device)
    routes._check_folds(_lattice, op, fold, case)
    expected = [3, 2] if workload == "split" else [fold]
    if case["folds"] != expected or case["unfolds"] != expected[::-1]:
        raise routes.Miss("unexpected split of lowered folds")
    want = routes._reference(operator, maps.cdouble(), mask, x.cdouble())
    return op, x, before, want, case


def main():
    import torch
    from mrlang import _runtime

    from bench.schedule_named import library, measure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=CASES)
    parser.add_argument("--library", required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--order-seed", type=int, default=412)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--automatic", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("need at least one CPU worker")
    torch.set_num_threads(args.threads)
    _runtime.runtime("cpu")
    with library(args.library) as context:
        context["order_seed"] = args.order_seed
        row = measure(
            *product(args.workload, context),
            args.repeats,
            args.order_seed,
            automatic=args.automatic,
        )
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
