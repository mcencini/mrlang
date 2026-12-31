"""Every way through random products by its name, on a real card, against the factors
written out in double precision on the processor (issue 173).

``src/tests/test_every_way.py`` runs the card's code on a processor, where the threads
of a block take turns.  Here the same products run where they do not: anew into memory
that holds nan, added to an image, and anew again.  (Planes in shared memory need
products of over a million places, which these are not.)  ::

    PYTHONPATH=src:src/tests python bench/every_way_on_card.py 0 200
    PYTHONPATH=src:src/tests python bench/every_way_on_card.py 0 200 --families padded
    PYTORCH_NO_CUDA_MEMORY_CACHING=1 PYTHONPATH=src:src/tests \\
        python bench/every_way_on_card.py 0 50

With the last, freed memory goes back to the driver, so that a kernel that is given an
address of an array that is gone stops with an error instead of reading what is left
there.  Launches that are still under way when an array is freed are not caught by that:
the driver waits for them.

It prints how often each way ran, what no way was listed for, the wrong ones and those
that stopped with an error, and goes on after one.  The exit code is 1 if there was any
or none ran.  ``--device cpu`` tries the script.

A way whose launch needs arrays that lie evenly one behind the other (``images``) may be
refused by its name after it was listed: the numbers of a product, such as a scale, are
put into new arrays each time it is asked for, and lie elsewhere then.  The one that was
listed runs instead.
"""

import argparse
import collections
import time

import torch
from mrlang import _composed
from mrlang._linop import _Compose
from test_composed import applied
from test_every_way import FAMILIES, Draw


def off_by(taken, x, want, there, size) -> float:
    """The largest error of a way, or nan."""
    worst = 0.0
    for add in (False, True, False):
        out = there.clone() if add else torch.full_like(there, complex("nan+nanj"))
        got = taken._apply_native(x, out, add=add).cpu()
        found = (got - want - (there.cpu() if add else 0)).abs().max() / size
        # max() of two floats would lose a nan
        worst = float(found) if not float(found) <= worst else worst
        if worst != worst:
            break
    return worst


def room(device: torch.device) -> str:
    """What memory there is, for a launch that was refused."""
    if device.type != "cuda":
        return ""
    free, held = torch.cuda.mem_get_info(device)[0], torch.cuda.memory_reserved(device)
    return f"({free >> 20} MiB free, {held >> 20} held by PyTorch)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--minutes", type=float, default=1e9)
    args = parser.parse_args()
    device = torch.empty(0, device=args.device).device
    _composed.WHOLE_MAPS = 0  # kernels stay kernels
    ran, none, wrong = collections.Counter(), collections.Counter(), []
    moved = 0
    end = time.monotonic() + 60 * args.minutes
    for kind in args.families.split(","):
        for seed in range(args.first, args.last):
            if time.monotonic() > end:
                print("out of time at", kind, seed)
                break
            factors = FAMILIES[kind](Draw(seed))
            if not factors:
                continue
            op = _Compose(list(reversed(factors)), simple=True)
            g = torch.Generator().manual_seed(seed)
            x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
            want, single = x.to(torch.complex128), x
            for f in reversed(op._factors()):
                want = applied(f, want)
                single = applied(f, single).to(torch.complex64)
            # What cancels in exact numbers leaves the rounding of what went in.
            rounding = 1e6 * float((single - want).abs().max())
            size = max(rounding, float(want.abs().max()), 0.1 * float(x.abs().max()))
            there = torch.randn(op.oshape, dtype=torch.complex64, generator=g) * size
            on = _Compose([f.to(device) for f in op.factors], simple=True)
            given, onto = x.to(device), there.to(device)
            listed = _composed.ways(on, device, lacking=False)
            if not listed:
                none[kind] += 1
            for name in listed:
                taken = _composed.composed(on, device, name)
                if isinstance(taken, str):
                    taken, moved = listed[name], moved + 1
                try:
                    off = off_by(taken, given, want, onto, size)
                except RuntimeError as error:
                    wrong.append((kind, seed, name, str(error)))
                    print("ERROR", *wrong[-1], room(device), flush=True)
                    continue
                way = name.split(" / ")[-1]
                ran[kind, way] += 1
                if not off < 3e-5 or not torch.equal(given.cpu(), x):
                    wrong.append((kind, seed, name, off))
                    print("WRONG", *wrong[-1], flush=True)
    for (kind, way), times in sorted(ran.items()):
        print(f"{kind:10} {way:14} {times}")
    print("without a way:", dict(none))
    print("refused by their names once listed:", moved)
    told = f"{len(wrong)} wrong or stopped"
    print(f"{args.device}: {sum(ran.values())} ways ran, {told}")
    return int(bool(wrong) or not ran)


if __name__ == "__main__":
    raise SystemExit(main())
