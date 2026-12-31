"""Measure dictionary component storage precision with exhaustive CPU FP32 scoring."""

import json
from unittest.mock import patch

import torch

from bench.dictionary_tiles import signals


def store(atoms, dtype):
    """Round each raw component once. Reject overflow or rows lost to underflow."""
    parts = torch.view_as_real(atoms) if atoms.is_complex() else atoms
    packed = parts.to(dtype)
    if not torch.isfinite(packed).all() or not packed.flatten(1).any(dim=1).all():
        raise ValueError("unrepresentable dictionary row")
    return packed


def load(packed, complex_rows):
    decoded = packed.float()
    return torch.view_as_complex(decoded) if complex_rows else decoded


def score(atoms, x):
    import mrlang as mr

    d = mr.Dictionary(atoms)
    match = d.match(x)
    reverse = len(atoms) - 1 - mr.Dictionary(atoms.flip(0)).match(x).index
    if (reverse < match.index).any():
        raise AssertionError("inconsistent tie order")
    return match, d.project(x.clone()), reverse


def relative(y, ref):
    return float((y - ref).norm() / ref.norm())


def measure(family, atoms, x):
    from mrlang._runtime import formula_library

    parts = 1 + atoms.is_complex()
    size = formula_library("cpu").mrlang_cpu_formula_cones_size
    native = 4 * size(len(atoms), parts * len(x), parts, False, False)
    ref, proj, last = score(atoms, x)
    for name, dtype in (
        ("fp32", torch.float32),
        ("fp16", torch.float16),
        ("bf16", torch.bfloat16),
    ):
        packed = store(atoms, dtype)
        rows = load(packed, atoms.is_complex())
        got, y, end = score(rows, x)
        ties = got.index != end
        changed = got.index != ref.index
        collision = (rows[got.index] == rows[end]).all(dim=1)
        yield dict(
            family=family,
            complex=x.is_complex(),
            storage=name,
            atoms=len(rows),
            k=len(x),
            voxels=x.shape[1],
            bytes=packed.nbytes,
            native_bytes=native,
            changed=int(changed.sum()),
            ties=int(ties.sum()),
            collisions=int((ties & collision).sum()),
            unique_changed=int((changed & ~ties & (ref.index == last)).sum()),
            scale_rel=relative(got.scale, ref.scale),
            projection_rel=relative(y, proj),
            row_rel=relative(rows, atoms),
        )


def main():
    from mrlang import _equation

    torch.set_num_threads(1)
    with patch.object(_equation.Nearest, "whole", 1):
        for dtype in (torch.float32, torch.complex64):
            for args in signals(dtype):
                for record in measure(*args):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
