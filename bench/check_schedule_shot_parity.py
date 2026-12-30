"""Probe generated shot entry points on CPU with odd and even line counts."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import card_on_host
import torch
from mrlang._apply import _memref, form
from mrlang._linop import resolved
from test_frontend import _line_unit
from test_lined_on_host import cplx, product, rel


def build(ops, out):
    units = []
    for i, op in enumerate(ops):
        made = _line_unit(op, out)
        if made is None:
            raise RuntimeError("Build build/compiler/mrlang-opt first")
        unit, _ = made
        file = out / f"shot{i}.cu"
        file.write_text(unit.read_text().replace("int k(", f"int shot{i}("))
        units.append(file)
    original = card_on_host._compile

    def quick(command, built):
        original(["-O0" if flag == "-O2" else flag for flag in command], built)

    with patch.object(card_on_host, "_compile", quick):
        sources = card_on_host.RUNTIME / "cuda" / "lines"
        return card_on_host.lines(
            out,
            sources / "support.cu",
            sources / "blocks.cu",
            sources / "acquired.cu",
            *units,
            shared=False,
        )


def main():
    with tempfile.TemporaryDirectory() as temp:
        for across in (False, True):
            op, plain = product((8, 18, 37), "full", across, "many")
            ops = op, op.H, op.H @ op
            path = Path(temp) / str(across)
            path.mkdir()
            lib = build(ops, path)
            for count in (19, 20, 21):
                x = cplx(*op.ishape, seed=6)
                y = cplx(*op.oshape, seed=7)
                y[:, count:] = 0
                expected = plain(x)
                for mode, a in enumerate(ops):
                    weights = [
                        resolved(w)
                        for w in form(
                            a, device=torch.device("cuda"), dtype=torch.complex64
                        )[1]
                    ]
                    # Change the dynamic table extents, preserving the emitted form.
                    assert sum(w.ndim == 1 for w in weights) == 2
                    args = [
                        arg
                        for w in weights
                        for arg in _memref(w[:count] if w.ndim == 1 else w)
                    ]
                    if mode:
                        zero = torch.zeros_like(x, requires_grad=True)
                        rhs = y if mode == 1 else expected.clone()
                        rhs[:, count:] = 0
                        want = torch.autograd.grad(plain(zero), zero, rhs)[0]
                    else:
                        want = expected[:, :count]
                    for pad in (0,) if mode == 2 else (0, 3):
                        storage = torch.full(
                            (op.oshape[0], count + 2 * pad, op.oshape[2]), 7 + 0j
                        )
                        shot = storage[:, pad : pad + count]
                        if mode == 1:
                            shot.copy_(y[:, :count])
                        source = shot if mode == 1 else x
                        target = shot if mode == 0 else torch.full_like(x, 7 + 0j)
                        before = source.clone()
                        fn = getattr(lib, f"shot{mode}")
                        status = fn(*_memref(source), *args, *_memref(target))
                        assert status == 0 and rel(target, want) < 2e-6
                        assert torch.equal(before, source)
                        if pad:
                            assert torch.all(storage[:, :pad] == 7)
                            assert torch.all(storage[:, -pad:] == 7)
                        # Negative control: reject a line tensor with one fewer row.
                        if mode != 2:
                            bad = shot[:, :-1]
                            src, dst = (bad, target) if mode == 1 else (source, bad)
                            snapshot = target.clone()
                            refused = fn(*_memref(src), *args, *_memref(dst))
                            assert refused == 1 and torch.equal(snapshot, target)
                        print(
                            across,
                            count,
                            mode,
                            pad,
                            status,
                            rel(target, want),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
