"""Cross-check CPU admission in the native choice and in actual solves."""

import itertools

import mrlang as mr
import pytest
import torch
from mrlang import _call


def _bytes(n, m):
    # Image and sample vector counts, including the answer.
    return {
        "lsmr": 8 * (5 * n + 2 * m),
        "lsqr": 8 * (4 * n + 2 * m),
        "cg": 8 * (4 * n + m),
    }


@pytest.mark.parametrize("m,n", [(3, 7), (5, 5), (11, 4), (6, 3), (3, 1)])
@pytest.mark.parametrize(
    "implicit,normal", list(itertools.product([False, True], repeat=2))
)
def test_native_admission_matches_solutions(m, n, implicit, normal):
    """The feasible set follows from vector lifetimes and permission for A.H A."""
    ext = _call.extension()
    gen = torch.Generator().manual_seed(95100 + m * 100 + n)
    w = torch.randn((m, n), generator=gen, dtype=torch.complex64)
    b = torch.randn((m, 2), generator=gen, dtype=w.dtype)[:, 1].requires_grad_(implicit)
    a = mr.Mix(w, (n,))
    h = w.cdouble().mH
    inv = torch.linalg.solve(h @ h.mH + torch.eye(n, dtype=h.dtype), h)
    sizes = _bytes(n, m)
    pair = {k: max(v, _bytes(m, n)[k]) if implicit else v for k, v in sizes.items()}
    assert tuple(ext.solver_sizes(8 * n, 8 * m, implicit)) == tuple(pair.values())
    caps = sorted({0, *(v - d for v in pair.values() for d in (0, 1))})
    for cap in [None, *caps]:
        desc = (8 * n, 8 * m, normal, implicit, False, -1 if cap is None else cap, None)
        legal = {
            method
            for method, size in pair.items()
            if (normal or method != "cg") and (cap is None or size <= cap)
        }
        if normal and cap is None:
            legal.add("direct")
        opts = dict(
            method="auto",
            damp=1.0,
            check=1,
            allow_normal=normal,
            implicit=implicit,
            max_state_bytes=cap,
        )
        if not legal:
            with pytest.raises(MemoryError):
                ext.solver_admit(desc)
            with pytest.raises(MemoryError):
                mr.least_squares(a, b, **opts)
            continue
        reasons, chosen = ext.solver_admit(desc)
        names = (*sizes, "direct")
        assert {k for k, why in zip(names, reasons, strict=True) if not why} == legal
        r = mr.least_squares(a, b, **opts)
        assert r.method == chosen and chosen in legal and r.converged
        torch.testing.assert_close(
            r.x.cdouble(), inv @ b.cdouble(), atol=2e-5, rtol=3e-5
        )
        if implicit:
            g = torch.ones_like(r.x)
            (data_grad,) = torch.autograd.grad(r.x, b, g)
            torch.testing.assert_close(
                data_grad.cdouble(), inv.mH @ g.cdouble(), atol=2e-5, rtol=3e-5
            )
