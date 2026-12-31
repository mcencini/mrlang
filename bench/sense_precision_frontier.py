"""Cartesian SENSE precision comparison on synthetic CPU data."""

from dataclasses import replace
from statistics import median
from time import perf_counter

import mrlang as mr
import torch
from mrlang._precision_program import _schedules

from bench.volume_mrf import collect, elapsed, peak


def fixture(n):
    g = torch.Generator().manual_seed(25420)
    maps = torch.randn(8, n, n, generator=g, dtype=torch.complex64)
    maps /= maps.norm(dim=0)
    mask = (torch.rand(n, n, generator=g) > 0.35).float()
    x = torch.randn(n, n, generator=g, dtype=torch.complex64)
    axes = (-2, -1)

    def forward(y):
        return (
            torch.fft.fftshift(
                torch.fft.fft2(
                    torch.fft.ifftshift(y * maps.cdouble(), dim=axes), norm="ortho"
                ),
                dim=axes,
            )
            * mask
        )

    def adjoint(z):
        signals = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(z * mask, dim=axes), norm="ortho"),
            dim=axes,
        )
        return (maps.cdouble().conj() * signals).sum(0)

    return maps, mask, x, forward(x).cfloat(), forward, adjoint


def lower(operator, probe, method, cap):
    if method == "auto":
        plan = mr.tune_precision(
            operator, probe, expected_uses=12, max_error=0.02, max_bytes=cap
        )
        row = plan.report["candidates"][plan.report["selected"]]
        name = "".join("b" if r["storage"] == "bf16" else "f" for r in row["operands"])
        return (
            plan.operator,
            plan.retained_bytes,
            plan.workspace_bytes,
            plan.error_bound,
            name,
        )
    original = next(_schedules(operator, 0.02, 12, None, 1, (), []))
    if [o.logical for o in original.operands] != ["complex64", "float32"]:
        raise RuntimeError("expected maps followed by a real mask")
    operands = tuple(
        (
            replace(o, storage="bf16", coefficient_bytes=o.coefficient_bytes // 2)
            if flag == "b"
            else o
        )
        for o, flag in zip(original.operands, method, strict=True)
    )
    return (*replace(original, operands=operands).lower(operator, 0.02, cap), method)


@torch.no_grad()
def measure(method, tight, n=192):
    maps, mask, x, y, forward, adjoint = fixture(n)
    cap = 44 * n * n if tight else None
    with mr.memory(budget=8 * n * n * 8 if tight else None):
        start = perf_counter()
        A = (
            mr.Sampling(mask, maps.shape)
            @ mr.FFT(maps.shape, axes=(-2, -1))
            @ mr.Coils(maps, (n, n))
        )
        N = A.N
        rhs = A.H(y)
        init = elapsed(start)
        start = perf_counter()
        normal, held, work, bound, choice = lower(N, rhs, method, cap)
        setup = elapsed(start)
        records = []
        for i in range(6):
            start = perf_counter()
            if i:
                rhs = A.H(y)
            z = mr.cg(normal, rhs, iters=12, check=12, lam=0.01)
            records.append(elapsed(start))
        high = peak()
        b = adjoint(y.cdouble())
        residual = float(
            (adjoint(forward(z.cdouble())) + 0.01 * z - b).norm() / b.norm()
        )
        image = float((z - x).norm() / x.norm())
        if not (residual < 0.002 and image < 0.02 and bound <= 0.02):
            raise ArithmeticError((residual, image, bound))
        return dict(
            n=n,
            method=method,
            choice=choice,
            cap=cap,
            bound=bound,
            retained=held,
            work=work,
            init_ms=init,
            setup_ms=setup,
            solves_ms=records,
            first_ms=round(init + setup + records[0], 4),
            warm_ms=median(records[1:]),
            peak_kib=high,
            residual=residual,
            image=image,
        )


def jobs():
    return [
        (m, t)
        for t in (True, False)
        for m in ("auto", "ff", "fb", "bf", "bb")
        if not t or m not in ("ff", "fb")
    ]


if __name__ == "__main__":
    collect(jobs(), measure)
