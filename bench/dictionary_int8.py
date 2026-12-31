"""Screen one voxel at a time, then rerank with the exhaustive native scorer."""

import json
from unittest.mock import patch

import torch

from bench.toeplitz_int8 import quantize


def encode(unit, width):
    """Separate component blocks. Normalize decoded directions before scoring."""
    real = torch.cat((unit.real, unit.imag), 1) if unit.is_complex() else unit
    if width <= 0 or unit.shape[1] % width:
        raise ValueError("block must divide the number of coefficients")
    decoded, codes, scales = quantize(real.float(), width)
    direction = decoded.double() / decoded.double().norm(dim=1, keepdim=True)
    radius = (real.double() - direction).norm(dim=1).float()
    decoded = direction.float()
    radius = torch.nextafter(radius, torch.full_like(radius, torch.inf))
    rows = torch.complex(*decoded.chunk(2, 1)) if unit.is_complex() else decoded
    return rows, radius, dict(codes=codes, scales=scales, radii=radius.nbytes)


def shortlist(scores, radius, cap):
    """Return original row IDs in order, or None to request exhaustive fallback."""
    if (
        not torch.isfinite(scores).all()
        or not (torch.isfinite(radius) & (radius >= 0)).all()
    ):
        return None
    ids = torch.where(scores + radius >= (scores - radius).max())[0]
    return ids if 0 < len(ids) <= cap else None


def angular(scores, radius):
    """Bound change of absolute correlation for unit directions in exact arithmetic."""
    return radius.square() / 2 + radius * (1 - scores.square()).clamp_min(0).sqrt()


def screen(rows, radius, s, cap):
    wide = torch.complex128 if s.is_complex() else torch.float64
    norm = s.to(wide).norm()
    if not (torch.isfinite(norm) and norm > 0):
        return None, None, None
    voxel = (s.to(wide) / norm).to(s.dtype)
    scores = (rows.to(s.dtype).conj() @ voxel).abs()
    # Empirical slack for the two FP32 paths. No floating-point proof.
    slack = 16 * len(s) * torch.finfo(torch.float32).eps
    return (
        scores,
        shortlist(scores, angular(scores, radius) + slack, cap),
        shortlist(scores, radius + slack, cap),
    )


def measure(kind, family, atoms, x, width, cap):
    import mrlang as mr

    d = mr.Dictionary(atoms)
    ref = d.match(x)
    proj = d.project(x.clone())
    rows, radius, storage = encode(d._unit, width)
    storage.update(
        fp32_rows=atoms.nbytes, unit=d._unit.nbytes, reciprocal=d._over.nbytes
    )
    out = dict(
        kind=kind,
        family=family,
        width=width,
        cap=cap,
        atoms=len(atoms),
        coefficients=len(x),
        voxels=x.shape[1],
        bytes=storage,
        zero=0,
        simple_fallback=0,
        fallback=0,
        reranked=0,
        missed=0,
        changed=0,
        fp64_changed=0,
        top1_misses=0,
        top8_misses=0,
        worst_loss=0.0,
        scale_error=0.0,
        projection_error=0.0,
    )
    for i, s in enumerate(x.mT):
        winner = int(ref.index[i])
        approx, ids, simple = screen(rows, radius, s, cap)
        out["simple_fallback"] += int(simple is None)
        if approx is None:
            out["zero"] += int(not s.any())
        else:
            order = approx.argsort(descending=True, stable=True)
            out["top1_misses"] += int(order[0] != winner)
            out["top8_misses"] += int(winner not in order[:8])
            wide = torch.complex128 if x.is_complex() else torch.float64
            v = s.to(wide)
            exact = (d._unit.to(wide).conj() @ (v / v.norm())).abs()
            out["fp64_changed"] += int(exact.argmax() != winner)
            out["worst_loss"] = max(
                out["worst_loss"], float(exact[winner] - exact[order[0]])
            )
        if ids is None:
            out["fallback"] += 1
            sub = d
        else:
            out["reranked"] += len(ids)
            out["missed"] += int(winner not in ids)
            sub = mr.Dictionary(atoms[ids])
        voxel = s[:, None].contiguous()
        got = sub.match(voxel)
        index = int(got.index[0])
        out["changed"] += int((index if ids is None else int(ids[index])) != winner)
        scale = (got.scale[0] - ref.scale[i]).abs()
        diff = sub.project(voxel.clone())[:, 0] - proj[:, i]
        if not (torch.isfinite(scale) and torch.isfinite(diff).all()):
            raise ValueError("nonfinite verification")
        out["scale_error"] = max(out["scale_error"], float(scale))
        out["projection_error"] = max(out["projection_error"], float(diff.abs().max()))
    return out


def main():
    from mrlang import _equation
    from test_dictionary import decays, image

    torch.set_num_threads(1)
    with patch.object(_equation.Nearest, "whole", 1):
        for kind, a, v in [
            ("real", torch.float32, torch.float32),
            ("phase", torch.float32, torch.complex64),
            ("complex", torch.complex64, torch.complex64),
        ]:
            for family in ("random", "decays", "cluster"):
                g = torch.Generator().manual_seed(7)
                atoms = torch.randn(512, 32, dtype=a, generator=g)
                if family == "cluster":
                    atoms = atoms[:32].repeat_interleave(16, 0) + 1e-4 * atoms
                if family == "decays":
                    atoms = decays(512, 32, a)
                x = image(atoms, (64,), v, noise=0 if family == "cluster" else 0.1)[0]
                x = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
                for width in (8, 32):
                    print(
                        json.dumps(
                            measure(kind, family, atoms, x, width, 8), allow_nan=False
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
