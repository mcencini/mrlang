"""Generated CPU products from one coded voxelwise matrix and a shared tail."""

from concurrent.futures import ThreadPoolExecutor

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _runtime

pytestmark = pytest.mark.skipif(_runtime.cpu_lines() is None, reason="needs CPU lines")


def fixture():
    generator = torch.Generator().manual_seed(960)
    w = torch.randn(5, 3, 7, 9, generator=generator)
    w[0] *= 0.02
    w[1, :, 2:5] *= 0.01
    w[-1].zero_()
    x = torch.randn(3, 7, 9, generator=generator, dtype=torch.complex64)
    y = torch.randn(5, 7, 9, generator=generator, dtype=torch.complex64)
    return w, x, y


def effective(w, storage, scaling):
    if storage != "int8":
        return w.to(
            dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)[storage]
        ).cdouble()
    out = torch.empty_like(w, dtype=torch.complex128)
    flat = w.flatten(2)
    for i in range(flat.size(2)):
        begin = i // 13 * 13
        block = flat[..., begin : begin + 13] if "block" in scaling else flat
        for row in range(len(flat)):
            peak = (block[row] if "row" in scaling else block).abs().max()
            gain = peak / 127 if peak > 0 else 1.0
            out.flatten(2)[row, :, i] = (flat[row, :, i] / gain).round().double() * gain
    return out


@pytest.mark.parametrize(
    "storage,scaling",
    [
        ("fp32", None),
        ("fp16", None),
        ("bf16", None),
        *(("int8", scale) for scale in ("global", "row", "block", "row_block")),
    ],
)
def test_paired_products_and_gradient(storage, scaling):
    w, x, y = fixture()
    q = effective(w, storage, scaling)
    plan = mr.plan_tiled_mix(
        mr.Mix(w, x.shape), tile=13, storage=storage, scaling=scaling, max_error=1
    )
    w.zero_()
    x.requires_grad_()
    actual = plan(x)
    expected = (q * x.cdouble()).sum(1)
    adj = (q * y.cdouble()[:, None]).sum(0)
    normal = (q * expected[:, None]).sum(0)
    for got, want in [(actual, expected), (plan.vjp(y), adj), (plan.normal(x), normal)]:
        torch.testing.assert_close(got.cdouble(), want, atol=6e-6, rtol=2e-6)
    assert torch.equal(plan.normal(x), plan.vjp(actual))
    assert torch.vdot(x.flatten(), plan.normal(x).flatten()).real >= 0
    (grad,) = torch.autograd.grad(actual, x, y)
    assert torch.equal(grad, plan.vjp(y))
    with torch.autograd.forward_ad.dual_level():
        dx = x.detach() * 1j
        z = plan(torch.autograd.forward_ad.make_dual(x, dx))
        assert torch.equal(
            torch.autograd.forward_ad.unpack_dual(z).tangent, plan.jvp(dx)
        )
    loss = 0.5 * plan(x).abs().square().sum()
    (first,) = torch.autograd.grad(loss, x, create_graph=True)
    (second,) = torch.autograd.grad(first, x, x.detach())
    torch.testing.assert_close(second, plan.normal(x), atol=1e-5, rtol=5e-6)
    # Both directions must reference the same staged allocation.
    expected_ptr = {plan._matrix.data_ptr()}
    if plan._gain is not None:
        expected_ptr.add(plan._gain.data_ptr())
    for op in (plan._push, plan._pull):
        assert {
            a.data_ptr() for a in _composed._arrays(op._held, "cpu")
        } == expected_ptr


def test_reuse_and_limits():
    w, x, y = fixture()
    op = mr.Mix(w, x.shape)
    args = dict(storage="int8", tile=31, max_error=1)
    with torch.inference_mode():
        plan = mr.plan_tiled_mix(op, **args)
    assert plan.retained_bytes == w.numel() + 5 * 3 * 4 + 5 * 3 * 31 * 2 + 5 * 31 * 4
    cap = plan.retained_bytes + plan.workspace_bytes
    mr.plan_tiled_mix(op, max_bytes=cap, **args)
    with pytest.raises(MemoryError):
        mr.plan_tiled_mix(op, max_bytes=cap - 1, **args)
    with pytest.raises(ValueError, match="exceeds budget"):
        mr.plan_tiled_mix(op, max_normal_error=plan.normal_error_bound * 0.5, **args)
    with pytest.raises(ValueError, match="exceeds budget"):
        mr.plan_tiled_mix(op, storage="fp16")
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(plan.normal, x)
        b = pool.submit(plan.vjp, y)
        assert torch.equal(a.result(), plan.normal(x))
        assert torch.equal(b.result(), plan.vjp(y))


def test_invalid_plan_and_overflow():
    w, x, _ = fixture()
    with pytest.raises(ValueError, match="fixed"):
        mr.plan_tiled_mix(mr.Mix(w.clone().requires_grad_(), x.shape))
    with pytest.raises(ValueError, match="overflow"):
        mr.plan_tiled_mix(mr.Mix(w * 1e8, x.shape), storage="fp16")
    with pytest.raises(ValueError, match="scaling"):
        mr.plan_tiled_mix(mr.Mix(w, x.shape), storage="bf16", scaling="row")
    with pytest.raises(ValueError, match="scale"):
        mr.plan_tiled_mix(mr.Mix(torch.full_like(w, 1e-45), x.shape), storage="int8")
    plan = mr.plan_tiled_mix(mr.Mix(w, x.shape), storage="int8", tile=17, max_error=1)
    with pytest.raises(FloatingPointError):
        plan(torch.full_like(x, 1e38))
    with pytest.raises(ValueError, match="complex64"):
        plan(x.cdouble())
