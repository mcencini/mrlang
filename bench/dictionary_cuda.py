"""Fixed-rank device matching with native wide GEMMs, outside production dispatch.

Run from the root with PYTHONPATH=src:src/tests python -m bench.dictionary_cuda.
The pure tensor parts also run on CPU for reference and test purposes.
"""

import argparse
import contextlib
import json
from functools import partial
from statistics import median
from time import perf_counter

import torch

from bench.dictionary_arithmetic import BATCH, CAP, FORMATS, TILE, fixture, pack, split


@contextlib.contextmanager
def arithmetic():
    """Don't let the FP32 baseline use TF32, or low formats reduce in low precision."""
    backend = torch.backends.cuda.matmul
    with contextlib.ExitStack() as stack:
        # Keep the caller's split-K policy. On recent PyTorch setting just
        # a boolean also unconditionally enables split-K, even on restore.
        for fmt in ("fp16", "bf16"):
            name = f"allow_{fmt}_reduced_precision_reduction"
            old = getattr(backend, name)
            split = getattr(backend, name + "_split_k", None)
            previous = old if split is None else (old, split)
            stack.callback(setattr, backend, name, previous)
            setattr(backend, name, False if split is None else (False, split))
        # Half accumulation has a separate switch from reduced reductions.
        if hasattr(backend, "allow_fp16_accumulation"):
            name = "allow_fp16_accumulation"
            stack.callback(setattr, backend, name, getattr(backend, name))
            setattr(backend, name, False)
        if hasattr(backend, "fp32_precision"):
            stack.callback(setattr, backend, "fp32_precision", backend.fp32_precision)
            backend.fp32_precision = "ieee"
        else:
            stack.callback(
                torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
            )
            torch.set_float32_matmul_precision("highest")
        with (
            torch.autocast("cuda", enabled=False),
            torch.autocast("cpu", enabled=False),
        ):
            yield


def contract(rows, columns):
    """Integer sums fit exactly even after conversion to FP32 for K <= 512."""
    if rows.dtype == torch.int8:
        product = torch._int_mm(rows, columns)
        if product.dtype != torch.int32:
            raise RuntimeError("expected an int32 correlation")
        return product.float()
    if rows.dtype == torch.float32:
        return rows @ columns
    if not rows.is_cuda:
        return rows.float() @ columns.float()  # software oracle only
    return torch.mm(rows, columns, out_dtype=torch.float32)


def padded(code):
    # Both complex components are already present. Append zeros after both.
    return torch.nn.functional.pad(code, (0, -code.size(1) % 32))


class Screen:
    """A bounded prefix with separate empirical and exact decisions.

    Exact mode calls the public exhaustive matcher whenever no machine-level
    certificate covers the complete scoring path. A fixed prefix, including
    one with no ties, cannot serve as that certificate.
    """

    def __init__(self, table, mode, device):
        if (
            table.atoms.dtype != torch.complex64
            or not 1 <= table.atoms.size(1) <= 512
            or not CAP < len(table) < 2**24
        ):
            raise ValueError("need complex64, 1..512 coefficients and 9..2^24-1 rows")
        self.table = table
        self.unit = table._unit.to(device=device, dtype=torch.complex64)
        self.over = table._over[:, 0].to(device)
        self.dtype = FORMATS[mode]
        code, inv, self.error = pack(split(table._unit), self.dtype)
        self.rows = padded(code).to(device)
        self.inv = inv.to(device)

    def ranking(self, q):
        code, inv, error = pack(split(q), self.dtype)
        real, imag = code.chunk(2, 1)
        columns = padded(torch.cat((code, torch.cat((imag, -real), 1)))).T
        batch = len(q)
        best = None
        for start in range(0, len(self.rows), TILE):
            stop = min(start + TILE, len(self.rows))
            rows = self.rows[start:stop]
            # cuBLAS integer products require aligned sizes, even on a short tile.
            if len(rows) % 32:
                rows = torch.nn.functional.pad(rows, (0, 0, 0, -len(rows) % 32))
            re, im = contract(rows, columns)[: stop - start].split(batch, 1)
            scores = torch.hypot(re, im) * self.inv[start:stop] * inv.T
            index = torch.arange(start, stop, device=q.device)[:, None]
            keys = (scores.view(torch.int32).long() << 32) + (0xFFFFFFFF - index)
            if best is not None:
                keys = torch.cat((best, keys))
            best = keys.topk(CAP + 1, dim=0).values
        ids = 0xFFFFFFFF - (best & 0xFFFFFFFF)
        scores = (best >> 32).int().view(torch.float32)
        return ids, scores, self.error + error

    def match(self, x, *, exact=True):
        if (
            x.ndim != 2
            or x.size(0) != self.unit.size(1)
            or not x.size(1)
            or x.size(1) > BATCH
            or x.dtype != torch.complex64
            or x.device != self.unit.device
            or x.requires_grad
            or not x.isfinite().all()
        ):
            raise ValueError(
                "expected 1..64 finite complex64 queries on the screen device"
            )
        count = x.size(1)
        q = x.T.cdouble()
        length = q.norm(dim=1, keepdim=True)
        invalid = length[:, 0] == 0
        q = q / length.masked_fill(invalid[:, None], 1)
        q[invalid, 0] = 1
        # The second dimension of a tile is twice the padded query count.
        qpad = torch.cat((q, q[:1].expand(-count % 16, -1)))
        ids, scores, error = self.ranking(qpad)
        ids, scores = ids[:, :count], scores[:, :count]
        chosen = ids[:-1].sort(dim=0).values
        fp32 = (self.unit[chosen].conj() * q.cfloat()).sum(dim=2).abs()
        fixed = chosen.gather(0, fp32.argmax(0, keepdim=True))[0]
        first, second = fp32.topk(2, dim=0).values
        # In real arithmetic the triangle inequality bounds the omitted
        # directions by their rounded-unit score plus the two chord errors.
        # The additional FP32 margin is diagnostic, not a proof of GEMM order.
        margin = 4 * (2 * x.size(0) + 8) * torch.finfo(torch.float32).eps
        ceiling = scores[-1].double() + error + margin
        safe = (first > ceiling) & (first > second + margin) & ~invalid
        safe &= torch.isfinite(scores).all(0) & torch.isfinite(fp32).all(0)
        fallback = torch.ones_like(safe) if exact else ~safe
        result = fixed.clone()
        by = (self.unit[fixed].conj() * q.cfloat()).sum(dim=1)
        scale = (by.cdouble() * length[:, 0] * self.over[fixed]).cfloat()
        if fallback.any():
            found = self.table.match(x[:, fallback])
            result[fallback] = found.index.long()
            scale[fallback] = found.scale
        return dict(
            prefix=chosen,
            raw=ids[0].masked_fill(invalid, 0),
            fixed=fixed.masked_fill(invalid, 0),
            final=result,
            scale=scale,
            fallback=fallback,
            cutoff_tie=scores[-1] == scores[-2],
            ceiling=ceiling,
        )


def audit(atoms, x, result):
    """Check all omitted directions against the diagnostic bound, outside timings.

    Start with original CPU atoms, not precomputed normalized or packed data.
    One tile of correlations at a time. This empirical check cannot certify
    unseen calls or the reduction order of a different hardware kernel.
    """
    prefix = result["prefix"].cpu()
    query = x.cpu().cdouble()
    length = query.norm(dim=0)
    query /= length.masked_fill(length == 0, 1)
    columns = torch.arange(query.size(1)).expand_as(prefix)
    omitted = torch.zeros_like(length)
    for start in range(0, len(atoms), TILE):
        rows = atoms[start : start + TILE].cpu().cdouble()
        unit = rows / rows.norm(dim=1, keepdim=True)
        scores = (unit.conj() @ query).abs()
        local = prefix - start
        inside = (local >= 0) & (local < len(rows))
        scores[local[inside], columns[inside]] = 0
        omitted = torch.maximum(omitted, scores.max(dim=0).values)
    slack = result["ceiling"].cpu() - omitted
    if not torch.isfinite(slack).all():
        raise ArithmeticError("nonfinite exclusion audit")
    accepted = ~result["fallback"].cpu()
    return dict(
        ceiling_violations=int((slack < 0).sum()),
        accepted_violations=int(((slack < 0) & accepted).sum()),
        min_ceiling_slack=float(slack.min()),
        min_accepted_slack=float(slack[accepted].min()) if accepted.any() else None,
    )


def measured(run):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    value = run()
    torch.cuda.synchronize()
    return (
        value,
        1000 * (perf_counter() - start),
        torch.cuda.max_memory_allocated(),
    )


def repeated(run, rounds):
    times, peaks = [], []
    for _ in range(rounds):
        value, ms, peak = measured(run)
        times.append(ms)
        peaks.append(peak)
        del value
    return median(times), max(peaks)


def compare(family, count, rounds, modes):
    import mrlang as mr

    a, x = fixture(family, count)
    d, x = mr.Dictionary(a), x.cuda()
    baseline, first, peak = measured(lambda: d.match(x))
    ref, scale = baseline.index.cpu(), baseline.scale.cpu()
    del baseline
    warm, warm_peak = repeated(lambda: d.match(x), rounds)
    yield dict(
        family=family,
        method="public",
        first_ms=first,
        first_peak=peak,
        warm_ms=warm,
        warm_peak=warm_peak,
    )
    for mode in modes:
        screen, setup, setup_peak = measured(partial(Screen, d, mode, x.device))
        trial = partial(screen.match, x, exact=False)
        got, first, peak = measured(trial)
        got = {name: value.cpu() for name, value in got.items()}
        warm, warm_peak = repeated(trial, rounds)
        checked, exact_ms, exact_peak = measured(partial(screen.match, x))
        if not torch.equal(ref, checked["final"].cpu()) or not torch.equal(
            scale, checked["scale"].cpu()
        ):
            raise ArithmeticError("exhaustive fallback differs from the public labels")
        missed = ~((got["prefix"] == ref).any(dim=0))
        yield dict(
            family=family,
            method=mode,
            setup_ms=setup,
            setup_peak=setup_peak,
            resident_bytes=sum(
                t.nbytes for t in (screen.rows, screen.inv, screen.unit, screen.over)
            ),
            first_ms=first,
            first_peak=peak,
            warm_ms=warm,
            warm_peak=warm_peak,
            exact_ms=exact_ms,
            exact_peak=exact_peak,
            scale_rel=float((got["scale"] - scale).norm() / scale.norm()),
            scale_misses=int(
                (~torch.isclose(got["scale"], scale, atol=2e-6, rtol=2e-5)).sum()
            ),
            raw_misses=int((got["raw"] != ref).sum()),
            omitted=int(missed.sum()),
            omitted_without_tie=int((missed & ~got["cutoff_tie"]).sum()),
            rerank_misses=int((got["fixed"] != ref).sum()),
            guarded_misses=int((got["final"] != ref).sum()),
            fallback=int(got["fallback"].sum()),
            exact_fallback=int(checked["fallback"].sum()),
            **audit(a, x, got),
        )
        del trial, screen, got, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--atoms", type=int, default=4096)
    parser.add_argument("--mode", choices=FORMATS)
    parser.add_argument("--family", choices=["random", "decays", "near", "cluster"])
    args = parser.parse_args()
    if args.rounds < 1 or not 64 <= args.atoms < 2**24 or args.atoms % 64:
        parser.error("use positive rounds and a positive multiple of 64 atoms")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error("the four-format comparison needs an Ampere or newer CUDA device")
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
                rank=32,
                atoms=args.atoms,
                queries=BATCH,
                rounds=args.rounds,
            )
        )
    )
    from unittest.mock import patch

    from mrlang import _equation

    with arithmetic(), torch.no_grad(), patch.object(_equation.Nearest, "whole", 1):
        for family in (
            [args.family] if args.family else ["random", "decays", "near", "cluster"]
        ):
            for row in compare(
                family, args.atoms, args.rounds, [args.mode] if args.mode else FORMATS
            ):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
