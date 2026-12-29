"""Measure compact three-byte CPU dictionary components against FP32."""

import json
import tempfile
from time import perf_counter_ns

import torch

from bench.dictionary_compact import FORMATS, Compact
from bench.dictionary_half import relative
from bench.dictionary_rescore import split
from bench.dictionary_tiles import signals
from bench.dictionary_timed import ms
from bench.dictionary_workspace import apply, build, workspace


class Three:
    """Keep sign, exponent and 15 fraction bits. One norm per padded row."""

    format = 3

    @torch.no_grad()
    def __init__(self, atoms, budget):
        if (
            atoms.ndim != 2
            or atoms.shape[1] != 32
            or not 1 <= len(atoms) <= 2**24
            or atoms.device.type != "cpu"
            or atoms.layout != torch.strided
            or atoms.dtype not in (torch.float32, torch.complex64)
        ):
            raise ValueError("need 32 real or complex CPU coefficients")
        self.count, self.dtype = len(atoms), atoms.dtype
        groups = (self.count + 63) // 64
        components = 32 * (1 + atoms.is_complex())
        if groups * 64 * (components * 3 + 8) > budget:
            raise MemoryError("three-byte table exceeds budget")
        self.rows = torch.empty(
            (groups, components, 64, 3), dtype=torch.uint8, device="cpu"
        )
        self.norm = torch.empty(groups * 64, dtype=torch.float64, device="cpu")
        for i, dest in enumerate(self.rows):
            raw = split(atoms[64 * i : 64 * i + 64].resolve_neg().resolve_conj())
            n = len(raw)
            if not torch.isfinite(raw).all():
                raise ValueError("nonfinite coefficient")
            bits = raw.view(torch.int32)
            # Round nearest, ties to even. A carry may increment the exponent.
            rounded = (bits + 127 + ((bits >> 8) & 1)) & -256
            for b, shift in enumerate((24, 16, 8)):
                dest[:, :n, b].copy_(rounded.T >> shift)
            decoded = rounded.view(torch.float32)
            if atoms.is_complex():
                decoded = torch.complex(*decoded.chunk(2, dim=1)).to(torch.complex128)
            else:
                decoded = decoded.double()
            norms = self.norm[64 * i : 64 * i + 64]
            torch.linalg.vector_norm(decoded, dim=1, out=norms[:n])
            if not (
                torch.isfinite(norms[:n]).all()
                and torch.isfinite(norms[:n].reciprocal().float()).all()
            ):
                raise ValueError("unrepresentable row norm or reciprocal")
            if n < 64:
                dest[:, n:].copy_(dest[:, n - 1 : n])
                norms[n:].copy_(norms[n - 1 : n])


def reference(atoms):
    # Independent rounding for finite fixture components.
    def rounded(x):
        _, e = torch.frexp(x.double())
        shift = e.clamp_min(-125) - 16
        return torch.ldexp(torch.ldexp(x.double(), -shift).round(), shift).float()

    if atoms.is_complex():
        return torch.complex(rounded(atoms.real), rounded(atoms.imag))
    return rounded(atoms)


def measure(f, family, atoms, x):
    x = x.contiguous()
    tile, room = workspace(x, 24576)
    budget = atoms.nbytes + 8 * len(atoms)
    for name in (*FORMATS, "three"):
        start = perf_counter_ns()
        d = Three(atoms, budget) if name == "three" else Compact(atoms, name, budget)
        prep = ms(start)
        times = []
        for _ in range(4):
            start = perf_counter_ns()
            got = apply(f, d, x, room)
            times.append(ms(start))
        if name == "fp32":
            ref = got
        if name == "three":
            expected = apply(f, Compact(reference(atoms), "fp32", budget), x, room)
            if not all(torch.equal(a, b) for a, b in zip(got, expected, strict=True)):
                raise AssertionError("packed match changed")
        yield dict(
            family=family,
            complex=atoms.is_complex(),
            storage=name,
            table_bytes=d.rows.nbytes + d.norm.nbytes,
            room_bytes=room.nbytes,
            tile=tile,
            changed=int((got[0] != ref[0]).sum()),
            scale_error=relative(got[1], ref[1]),
            projection_error=relative(got[2], ref[2]),
            prepare_ms=prep,
            apply_ms=times[1:],
        )
        del d


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        f = build(folder)
        for dtype in (torch.float32, torch.complex64):
            for family, atoms, x in signals(dtype):
                for record in measure(f, family, atoms, x):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
