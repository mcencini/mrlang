"""Stencils on a card: images, times and memory of the ways a plan can take.

    MRLANG_JIT=1 python bench/stencil_walk.py [--sizes 64 128 192 256] [--steps 6]

Needs a built mrlang-opt and LLVM 18.  For each grid and boundary the updates run one at
a time, then with 2, 3, ... of them in one launch; each answer is compared with the same
updates in double precision on the processor.  One line of JSON per way: the seconds the
formula expects (runtime/common/walks.h), the seconds taken, and the memory held beside
the field.
"""

import argparse
import json
import time

import mrlang as mr
import torch


def laplacian(rank, amount=0.1):
    shifts = [(0,) * rank]
    for a in range(rank):
        shifts += [tuple(d * (a == b) for b in range(rank)) for d in (1, -1)]
    return shifts, [1 - 2 * rank * amount] + [amount] * (2 * rank)


def timed(run, repeats):
    run()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def held(run):
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    kept = run()
    peak = torch.cuda.max_memory_allocated() - before
    del kept
    return peak


def main():
    parse = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parse.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 192, 256])
    parse.add_argument("--steps", type=int, default=6)
    parse.add_argument("--repeats", type=int, default=30)
    given = parse.parse_args()
    for rank in (2, 3):
        shifts, taps = laplacian(rank)
        for n in given.sizes:
            generator = torch.Generator().manual_seed(n)
            shape = (n * (4 if rank == 2 else 1),) * rank
            x = torch.randn(shape, dtype=torch.complex64, generator=generator)
            for edge in ("periodic", "clamp"):
                opts = dict(boundary=(edge,) * rank, steps=given.steps)
                exact = mr.plan_stencil_steps(
                    x.to(torch.complex128),
                    torch.tensor(taps, dtype=torch.double),
                    shifts,
                    representation="direct",
                    parts=1,
                    **opts,
                )(x.to(torch.complex128))
                field, w = x.cuda(), torch.tensor(taps, device="cuda")
                chosen = mr.plan_stencil_steps(field, w, shifts, **opts).chosen
                ways = [dict(representation="direct", parts=1)]
                ways += [
                    dict(representation="walk", block=k)
                    for k in range(2, given.steps + 1)
                ]
                for way in ways:
                    try:
                        plan = mr.plan_stencil_steps(field, w, shifts, **way, **opts)
                    except ValueError as why:
                        print(json.dumps(dict(shape=shape, **way, refused=str(why))))
                        continue
                    c = plan.chosen
                    off = (plan(field).cpu() - exact).abs().max() / exact.abs().max()
                    print(
                        json.dumps(
                            dict(
                                shape=shape,
                                edge=edge,
                                way=c.representation,
                                steps_at_once=c.block if c.tile else 1,
                                tile=c.tile,
                                expected=c.score,
                                seconds=timed(
                                    lambda p=plan, x=field: p(x), given.repeats
                                ),
                                memory=held(lambda p=plan, x=field: p(x)),
                                field=field.nbytes,
                                shared=c.tile_bytes if c.tile else 0,
                                error=float(off),
                                chosen=(c.representation, c.block)
                                == (chosen.representation, chosen.block),
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
