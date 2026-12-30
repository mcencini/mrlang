"""Count explicit and fused additions through the native slab loop on CPU."""

import json

import torch
from mrlang import _call
from test_call import _Card
from torch.utils._python_dispatch import TorchDispatchMode


class Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.add = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.add_.Tensor:
            self.add += 1
        return func(*args, **(kwargs or {}))


def exercise(n, can_add, onto, cached):
    card = _Card(can_add)
    # Separate launches share the knowledge of whether this form can add.
    launches = [card.launch() for _ in range(n)]
    x = torch.arange(n * 4).to(torch.complex64).view(n, 4)
    walk = _call.extension().Walk(n, 1, n, True, None, ())
    known = launches if cached else [None] * n

    def slab(k, source, target, add):
        return launches[k].run(source, target, False, add)

    for cold in (True, False):
        acc = torch.full((4,), 3 + 0j) if onto else None
        card.told.clear()
        with Count() as count:
            y = walk.run(x, None, acc, None, False, (), (), known, slab, 0, None)
        assert not onto or y is acc
        assert torch.equal(y, (x + 1).sum(0) + (3 if onto else 0))
        flags = [t[-1] for t in card.told if t[0] == "run"]
        required = n if onto else n - 1
        fused = required - int(onto and cold) if can_add else 0
        assert flags == [False] * (n - fused) + [True] * fused
        assert count.add == required - fused
        yield dict(
            slabs=n,
            can_add=can_add,
            onto=onto,
            cached=cached,
            cold=cold,
            fused=fused,
            explicit=count.add,
        )


def main():
    for n in (1, 2, 4, 8):
        for can_add in (False, True):
            for onto in (False, True):
                for cached in (False, True):
                    for row in exercise(n, can_add, onto, cached):
                        print(json.dumps(row))


if __name__ == "__main__":
    main()
