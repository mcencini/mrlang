"""Halo exchange against an unpartitioned Python Jacobi recurrence."""

import itertools
import sys
from datetime import timedelta

import mrlang as mr
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mrlang import _runtime
from test_stencil import compiler  # noqa: F401


def reference(x, w, offsets, edges, steps):
    for _ in range(steps):
        values = []
        for p in itertools.product(*(range(n) for n in x.shape)):
            value = x.new_zeros(())
            for t, delta in enumerate(offsets):
                index = []
                for a, n in enumerate(x.shape):
                    q = p[a] + delta[a]
                    if edges[a] == "zero" and not 0 <= q < n:
                        break
                    index.append(
                        q % n if edges[a] == "periodic" else min(max(q, 0), n - 1)
                    )
                else:
                    value = value + x[tuple(index)] * (
                        w[t] if w.ndim == 1 else w[(t, *p)]
                    )
            values.append(value)
        x = torch.stack(values).reshape_as(x)
    return x


def problem(sitewise):
    gen = torch.Generator().manual_seed(287)
    if sitewise:
        offsets = [(0, 0), (1, -1), (-1, 1)]
        x = torch.randn(11, 3, generator=gen, dtype=torch.complex128)
        w = torch.randn(3, 11, 3, generator=gen, dtype=torch.double) / 3
        w[:, 5, 1] = 0
        edges, steps = ("periodic", "clamp"), 5
    else:
        offsets = [(0,), (1,)]
        x = torch.randn(7, generator=gen, dtype=torch.double)
        w = x.new_tensor([0.2, 0.7])
        edges, steps = ("zero",), 3
    return x.requires_grad_(), w.requires_grad_(), offsets, edges, steps


def check(sitewise, rank):
    x, w, offsets, edges, steps = problem(sitewise)
    probe = x.detach().flip(0)
    expected = reference(x, w, offsets, edges, steps)
    dx, dw = torch.autograd.grad(expected, (x, w), probe)
    if rank is None:
        own = slice(None)
        kwargs = dict(parts=2)
    else:
        own = slice(len(x) * rank // 2, len(x) * (rank + 1) // 2)
        kwargs = dict(group=dist.group.WORLD)
    a, b = x[own].clone(), w[:, own].clone() if sitewise else w
    result = mr.stencil_steps(
        a, b, offsets, boundary=edges, steps=steps, block=2, **kwargs
    )
    da, db = torch.autograd.grad(result.x, (a, b), probe[own])
    torch.testing.assert_close(result.x, expected[own], atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(da, dx[own], atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(
        db, dw[:, own] if sitewise else dw, atol=1e-13, rtol=1e-13
    )
    if rank is not None:
        with torch.inference_mode():
            inference = mr.stencil_steps(
                a, b, offsets, boundary=edges, steps=steps, block=2, **kwargs
            )
            torch.testing.assert_close(inference.x, expected[own])
    assert result.field_exchanges == (steps + 1) // 2
    assert result.weight_exchanges == int(sitewise)
    if sitewise:
        # Ten complex field rows, two rows of three real coefficients.
        assert (
            result.sent_bytes
            == result.received_bytes
            == 624 * (2 if rank is None else 1)
        )
    else:
        # One endpoint receives only, the other sends only.
        assert result.sent_bytes == (0 if rank == 0 else 24)
        assert result.received_bytes == (0 if rank == 1 else 24)


def worker(rank, root):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{root}/store",
        timeout=timedelta(seconds=30),
    )
    try:
        assert not _runtime.jit_enabled()
        with mr.use_stencils(root / "bundle"):
            for sitewise in (True, False):
                check(sitewise, rank)
        assert _runtime.jit_compile_count() == 0
        x, w, offsets, edges, steps = problem(False)

        def run(a, b, depth=1):
            return mr.stencil_steps(
                a,
                b,
                offsets,
                boundary=edges,
                steps=steps,
                group=dist.group.WORLD,
                block=depth,
            )

        with pytest.raises(ValueError, match="disagree"):
            run(x, w, rank + 1)
        with pytest.raises(ValueError, match="disagree"):
            run(x, w + rank)
        with pytest.raises(ValueError, match="ownership"):
            run(x[:5] if not rank else x[:2], w)
        with pytest.raises(ValueError, match="weights"):
            run(x, w if rank else w[:1])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available() or sys.platform == "win32",
    reason="requires Gloo and dynamic binding",
)
@pytest.mark.usefixtures("compiler")
def test_exchange_and_transpose_without_compiler(tmp_path, monkeypatch):
    with mr.build_stencils(tmp_path / "bundle"):
        for sitewise in (True, False):
            check(sitewise, None)
    monkeypatch.setenv(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo"
    )
    monkeypatch.setenv("MRLANG_JIT", "0")
    mp.spawn(worker, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("edge", ["periodic", "clamp", "zero"])
@pytest.mark.usefixtures("compiler")
def test_distant_owners_and_partial_block(edge):
    gen = torch.Generator().manual_seed(258)
    x = torch.randn(9, generator=gen, dtype=torch.double, requires_grad=True)
    w = torch.randn(3, 9, generator=gen, dtype=torch.double, requires_grad=True)
    offsets = [(0,), (3,), (-2,)]
    expected = reference(x, w, offsets, (edge,), 4)
    want = torch.autograd.grad(expected.sum(), (x, w))
    for block in (1, 3, 6):
        result = mr.stencil_steps(
            x, w, offsets, boundary=(edge,), steps=4, block=block, parts=4
        )
        torch.testing.assert_close(result.x, expected)
        torch.testing.assert_close(torch.autograd.grad(result.x.sum(), (x, w)), want)
        assert result.field_exchanges == (4 + block - 1) // block


@pytest.mark.usefixtures("compiler")
def test_unsplit_axis_and_huge_reach():
    x = torch.arange(8, dtype=torch.double).reshape(4, 2)
    w = x.new_tensor([0.5, 0.25])
    edges = ("periodic", "zero")
    for d in (0, 2**63 - 1):
        offsets = [(d, 1), (-d, 0)]
        result = mr.stencil_steps(
            x, w, offsets, boundary=edges, steps=2, block=2, parts=2
        )
        torch.testing.assert_close(result.x, reference(x, w, offsets, edges, 2))
        assert result.field_exchanges == int(bool(d))
        assert result.sent_bytes == result.received_bytes == (64 if d else 0)


def test_refuse_other_update_orders():
    x = torch.ones(3)

    def run(**kwargs):
        return mr.stencil_steps(x, x[:1], [(1,)], boundary=("clamp",), **kwargs)

    with pytest.raises(ValueError, match="Jacobi"):
        run(steps=1, order="gauss-seidel")
    with pytest.raises(ValueError, match="block"):
        run(steps=1, block=0)
    with pytest.raises(ValueError, match="steps"):
        run(steps=True)
    with pytest.raises(ValueError, match="shared"):
        run(steps=1, parts=4)
    result = run(steps=0)
    torch.testing.assert_close(result.x, x)
    assert result.x.data_ptr() != x.data_ptr()
    assert result.evaluated_sites == result.sent_bytes == 0
