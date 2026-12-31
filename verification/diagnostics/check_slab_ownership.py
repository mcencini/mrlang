"""CPU slab cache correspondence for #173 and #412.

Requires the runtime changes in #814 (tested at a216192c) and CPU native
libraries. Until merged, point PYTHONPATH at that checkout's src directory.
From a matching checkout run both variants in separate Python processes:

    export PYTHONPATH=src MRLANG_WISDOM=0 CUDA_VISIBLE_DEVICES=""
    script=verification/diagnostics/check_slab_ownership.py
    MRLANG_LINES_CPU=1 python "$script"
    MRLANG_LINES_CPU=0 MRLANG_LINES=0 python "$script"

Pin MRLANG_KERNELS to the corresponding build. The diagnostic examines
private cache keys for these examples only. It cannot establish that all
native addresses are owned or that every plan type is safe.
"""

from collections import Counter

import mrlang as mr
import torch
from mrlang import _composed


def reference(which, x, maps, mask):
    """Independent centered unitary transforms on the spatial axes only."""
    axes = (-2, -1)

    def transform(v, fft):
        v = torch.fft.ifftshift(v, dim=axes)
        return torch.fft.fftshift(fft(v, dim=axes, norm="ortho"), dim=axes)

    if which != "H":
        x = mask * transform(maps * x, torch.fft.fft2)
    if which != "A":
        x = (maps.conj() * transform(mask * x, torch.fft.ifft2)).sum(0)
    return x


def inspect_cache(split, maps):
    # _stream.run constructs matching stage and slab_op keys. Check the
    # specific slab operator, not just some entry sharing a launch.
    result = {}
    for key, entry in split.cache.items():
        if not isinstance(key, tuple) or key[0] != "stage":
            continue
        _, width, device, host, buffers, _ = key
        stage = entry[-1]
        if "made" not in stage:
            raise RuntimeError("need the slab owner cache from PR #814")
        launches = stage["launches"]
        assert len(launches) == (len(maps) + width - 1) // width
        pairs = []
        for k, (launch, owner) in enumerate(zip(launches, stage["made"], strict=True)):
            assert launch is not None
            slab = split.cache[width, k, device, host, buffers]
            again = slab._kept["again"]
            assert len(again) == 4 and again[0] is launch
            assert owner is not None and again[-1] is owner
            arrays = _composed._arrays(getattr(owner, "_held", owner), "cpu")
            part = maps[k * width : (k + 1) * width]
            assert any(
                t.shape == part.shape
                and t.data_ptr() == part.data_ptr()
                and torch.equal(t, part)
                for t in arrays
            )
            # Do not keep the owners or launches alive from the diagnostic.
            pairs.append((k, id(launch), id(owner), type(owner).__name__))
        assert pairs and width not in result
        result[width] = (stage["calls"], pairs)
    return result


def check(coils, which, rng):
    def random(shape):
        return torch.randn(shape, dtype=torch.complex64, generator=rng)

    maps = random((coils, 8, 6))
    mask = torch.randn((8, 6), generator=rng)
    A = mr.Sense(maps, mask=mask)
    op = {"A": A, "H": A.H, "N": A.N}[which]
    worst = [0.0, 0.0]

    def compare(i, got, want):
        torch.testing.assert_close(got, want.to(got), rtol=1e-4, atol=2e-5)
        worst[i] = max(worst[i], float((got.detach() - want.detach()).abs().max()))

    # Warm the ordinary whole operator first. The ready guards can be
    # Passes wrappers, so read the actual split retained on the operator.
    x = random(op.ishape)
    compare(0, op(x), reference(which, x.cdouble(), maps.cdouble(), mask.double()))
    split = op._kept["split"]
    assert split.count == coils
    previous = {}
    # Revisit a cached width after another width, include exact and short
    # final slabs and the transition back to a single whole application.
    for width in (1, 2, 3, 2, coils, coils + 1):
        with mr.memory(slab=width):
            for turn in range(3):
                x = random(op.ishape).requires_grad_(turn == 2)
                got = op(x)
                dense = x.detach().cdouble().requires_grad_(turn == 2)
                want = reference(which, dense, maps.cdouble(), mask.double())
                compare(0, got, want)
                now = inspect_cache(split, maps)
                if width < coils:
                    assert width in now
                assert set(now) == (
                    previous.keys() | ({width} if width < coils else set())
                )
                for size, (calls, pairs) in now.items():
                    before, held = previous.get(size, (0, pairs))
                    assert calls == before + (width == size)
                    assert pairs == held
                previous = now
                if turn == 2:
                    seed = random(got.shape)
                    g = torch.autograd.grad(got, x, seed)[0]
                    target = torch.autograd.grad(want, dense, seed.cdouble())[0]
                    compare(1, g, target)
                    # The normal is its own adjoint. Its VJP runs that
                    # same slab cache once more, with no owner changes.
                    if which == "N" and width < coils:
                        calls, pairs = previous[width]
                        previous[width] = calls + 1, pairs
                    assert previous == inspect_cache(split, maps)
    assert previous == inspect_cache(split, maps)
    counts = Counter(pair[-1] for _, pairs in previous.values() for pair in pairs)
    print(coils, which, dict(counts), "max errors output/input VJP", *worst, flush=True)
    return counts


def main():
    if not __debug__:
        raise RuntimeError("run without -O to enable ownership assertions")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(173)
    total = Counter()
    for coils in (4, 5):
        for which in ("A", "H", "N"):
            total.update(check(coils, which, rng))
    print("cached pairs", dict(total))


if __name__ == "__main__":
    main()
