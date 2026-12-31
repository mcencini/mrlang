"""Fixed-rank CPU dictionary screens with oneDNN contractions and FP32 recovery."""

import ctypes as ct
import json
import tempfile
import weakref
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench.dictionary_adaptive import upper
from bench.subspace_arithmetic import library, tracked

# In ABI order, matching the oneDNN adapter in subspace_arithmetic.cpp.
FORMATS = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "int8": torch.int8,
}
TILE, BATCH, CAP = 512, 64, 8


def split(x):
    return torch.cat((x.real, x.imag), 1)


def pack(real, dtype):
    """Unit rows to codes, reciprocal lengths and a maximum chord."""
    if dtype == torch.int8:
        scale = real.abs().amax(dim=1, keepdim=True) / 127
        code = (real / scale).round().clamp(-127, 127).to(dtype)
    else:
        code = real.to(dtype)
    wide = code.double()
    length = wide.norm(dim=1, keepdim=True)
    if not ((length > 0) & length.isfinite()).all():
        raise ValueError("unrepresentable direction")
    return (
        code.contiguous(),
        length.reciprocal().float(),
        float((wide / length - real).norm(dim=1).max()),
    )


class Screen:
    """One bounded score tile at a time. Serial, fixed CPU inputs only."""

    def __init__(self, lib, d, mode):
        a = d.atoms
        if (
            a.dtype != torch.complex64
            or a.device.type != "cpu"
            or len(a) >= 2**24
            or len(a) % TILE
            or not 1 <= a.size(1) <= 512
        ):
            raise ValueError("need complete complex CPU tiles of rank 1 through 512")
        self.rank = a.size(1)
        self.table = d
        self.dtype = FORMATS[mode]
        self.code, self.inverse, self.chord = pack(split(d._unit), self.dtype)
        name = ct.c_char_p()
        scratch = ct.c_size_t()
        self._handle = lib.prepare(
            TILE,
            2 * a.size(1),
            2 * BATCH,
            list(FORMATS).index(mode),
            ct.byref(name),
            ct.byref(scratch),
        )
        if not self._handle:
            raise RuntimeError(f"oneDNN refused {mode}")
        weakref.finalize(self, lib.release_product, self._handle)
        self._execute = lib.contract
        self.implementation = name.value.decode()
        self.scratch = scratch.value

    def _ranking(self, q):
        if (
            q.shape != (BATCH, self.rank)
            or q.device.type != "cpu"
            or q.dtype != torch.complex128
            or tracked(q)
        ):
            raise ValueError("unexpected query storage")
        # [a,b] dot [u,v] and [v,-u] gives (a+ib)^H (u+iv).
        code, inv, err = pack(split(q), self.dtype)
        re, im = code.chunk(2, dim=1)
        rhs = torch.cat((code, torch.cat((im, -re), dim=1)), dim=0).mT.contiguous()
        out = torch.empty(
            (TILE, 2 * BATCH),
            device="cpu",
            dtype=torch.int32 if self.dtype == torch.int8 else torch.float32,
        )
        if rhs.shape != (self.rank * 2, 2 * BATCH) or self.code.shape != (
            len(self.table.atoms),
            self.rank * 2,
        ):
            raise ValueError("unexpected correlation dimensions")
        best = None
        for offset in range(0, len(self.code), TILE):
            rows = slice(offset, offset + TILE)
            if self._execute(
                self._handle, self.code[rows].data_ptr(), rhs.data_ptr(), out.data_ptr()
            ):
                raise RuntimeError("oneDNN correlation failed")
            r, i = out.float().chunk(2, dim=1)
            score = torch.hypot(r, i) * self.inverse[rows] * inv.mT
            # Nonnegative FP32 sorts by bits. Low bits favor the first ID.
            index = torch.arange(
                offset, offset + TILE, dtype=torch.int64, device="cpu"
            )[:, None]
            keys = (score.view(torch.int32).long() << 32) + (0xFFFFFFFF - index)
            if best is not None:
                keys = torch.cat((best, keys))
            best = keys.topk(CAP + 1, dim=0).values
        ids = 0xFFFFFFFF - (best & 0xFFFFFFFF)
        scores = (best >> 32).int().view(torch.float32)
        return ids, scores, self.chord + err

    def match(self, x):
        if (
            x.device.type != "cpu"
            or x.dtype != torch.complex64
            or x.shape != (self.table.atoms.size(1), BATCH)
            or tracked(x)
            or not x.isfinite().all()
        ):
            raise ValueError("need a fixed finite complex64 CPU query batch")
        q = x.mT.cdouble()
        length = q.norm(dim=1, keepdim=True)
        invalid = length[:, 0] == 0
        q = q / length.masked_fill(invalid[:, None], 1)
        q[invalid, 0] = 1
        ids, scores, chord = self._ranking(q)
        chosen = ids[:-1].sort(dim=0).values
        original = self.table._unit[chosen].cfloat()
        fp32 = (original.conj() * q.cfloat()).sum(dim=2).abs()
        fixed = chosen.gather(0, fp32.argmax(0, keepdim=True))[0]
        # Bound the next omitted correlation after changes in both directions.
        # Also refuse ambiguous FP32 ordering inside the retained prefix.
        slack = (2 * x.size(0) + 8) * torch.finfo(torch.float32).eps * 2
        ceiling = upper(scores[-1].double() + slack, chord) + slack
        first, second = fp32.topk(2, dim=0).values
        accepted = (first > ceiling) & (first > second + 2 * slack) & ~invalid
        result = fixed.clone()
        if not accepted.all():
            result[~accepted] = self.table.match(x[:, ~accepted]).index.long()
        return dict(
            prefix=chosen,
            raw=ids[0].masked_fill(invalid, 0),
            fixed=fixed.masked_fill(invalid, 0),
            final=result,
            fallback=~accepted,
            tie=scores[-1] == scores[-2],
        )


def fixture(family, count=4096):
    from test_dictionary import decays, image

    g = torch.Generator().manual_seed(7)
    a = torch.randn(count, 32, dtype=torch.complex64, generator=g)
    if family == "decays":
        a = decays(count, 32, torch.complex64)
    elif family in ("cluster", "near"):
        delta = 1e-4 if family == "cluster" else 1e-3
        a = a[: count // 64].repeat_interleave(64, 0) + delta * a
    elif family != "random":
        raise ValueError("unknown fixture")
    x = image(a, (BATCH,), a.dtype, noise=0 if family in ("cluster", "near") else 0.1)[
        0
    ]
    return a, x


def compare(lib, family, rounds=5):
    import mrlang as mr

    a, x = fixture(family)
    d = mr.Dictionary(a)
    ref = d.match(x).index
    modes = {"exhaustive": d.match}
    stats = {"exhaustive": {}}
    for mode in FORMATS:
        start = perf_counter_ns()
        screen = Screen(lib, d, mode)
        setup = (perf_counter_ns() - start) / 1e6
        modes[mode] = screen.match
        result = screen.match(x)
        fixed = result["fixed"] != ref
        omitted = ~(result["prefix"] == ref).any(dim=0)
        if not torch.equal(result["final"], ref):
            raise ArithmeticError("guarded labels differ from exhaustive")
        stats[mode] = dict(
            setup_ms=setup,
            implementation=screen.implementation,
            scratch_bytes=screen.scratch,
            packed_bytes=screen.code.nbytes + screen.inverse.nbytes,
            top1_misses=int((result["raw"] != ref).sum()),
            fixed_misses=int(fixed.sum()),
            omitted=int(omitted.sum()),
            retained_but_changed=int((fixed & ~omitted).sum()),
            cutoff_ties=int(result["tie"].sum()),
            misses_without_cutoff_tie=int((fixed & ~result["tie"]).sum()),
            fallback=int(result["fallback"].sum()),
            final_misses=int((result["final"] != ref).sum()),
        )
    times = {m: [] for m in modes}
    for i in range(rounds):
        names = list(modes)
        start = i % len(names)
        for key in names[start:] + names[:start]:
            before = perf_counter_ns()
            answer = modes[key](x)
            times[key].append((perf_counter_ns() - before) / 1e6)
            del answer
    for m in modes:
        stats[m].update(median_ms=median(times[m]), warm_ms=times[m])
    return dict(
        family=family,
        threads=torch.get_num_threads(),
        atoms=len(a),
        rank=len(x),
        queries=BATCH,
        tile=TILE,
        cap=CAP,
        original_bytes=a.nbytes + d._unit.nbytes + d._over.nbytes,
        results=stats,
    )


if __name__ == "__main__":
    from mrlang import _equation

    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(_equation.Nearest, "whole", 1),
    ):
        lib = library(folder)
        for family in ("random", "decays", "near", "cluster"):
            print(json.dumps(compare(lib, family), allow_nan=False), flush=True)
