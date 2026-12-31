"""CPU-only #230 diagnostic; source-selected _Sensitivity initializer, not package.

The isolated-copy variant is a feasibility control, not a proposed default.
No native calls or timing. Pinned uncertainty.py blob 89e4be23296c26ed2a5b48e298e4e8a1e0b443dd.
"""

import contextlib
import itertools

import torch


def current(program, sources):
    # Exact data/grad setup and call of _Sensitivity.__init__ (source selected).
    at = [s.view_as(s).requires_grad_() for s in sources]
    with torch.enable_grad():
        made = program(*(t.view_as(t) for t in at))
    return at, made


def isolated(program, sources):
    at = [s.view_as(s).requires_grad_() for s in sources]
    with torch.enable_grad():
        made = program(*(t.clone() for t in at))
    return at, made


def run():
    failures = ordinary = copied = 0
    for dtype, shape, outer, kind in itertools.product(
        (torch.float32, torch.complex64),
        ((4,), (2, 3)),
        (contextlib.nullcontext, torch.no_grad),
        ("add", "multiply", "square"),
    ):
        x = torch.linspace(0.25, 1, shape[0] if len(shape) == 1 else 6).reshape(shape)
        if dtype == torch.complex64:
            x = x + 0.25j * x
        x = x.to(dtype)
        saved = x.clone()
        coefficient = 2 if dtype == torch.float32 else 2 + 0.5j
        if kind == "add":
            mutation = lambda t: t.add_(coefficient)
            reference = lambda t: t + coefficient
        elif kind == "multiply":
            mutation = lambda t: t.mul_(coefficient)
            reference = lambda t: t * coefficient
        else:
            mutation = lambda t: t.square_()
            reference = lambda t: t.square()
        with outer():
            try:
                current(mutation, [x])
            except RuntimeError as err:
                assert ("view of a leaf Variable" in str(err) or "created in no_grad mode" in str(err)), err
                failures += 1
            else:
                raise AssertionError("expected leaf-view rejection")
            assert torch.equal(x, saved)
            ref_at, ref_y = current(reference, [x])
            got_at, got_y = isolated(mutation, [x])
        assert torch.equal(got_y, ref_y)
        assert torch.equal(x, saved)
        with torch.enable_grad():
            w = torch.full_like(ref_y, 0.75, requires_grad=True)
            u = torch.full_like(x, 0.5)
            ref_vjp = torch.autograd.grad(ref_y, ref_at, w, create_graph=True)[0]
            got_vjp = torch.autograd.grad(got_y, got_at, w, create_graph=True)[0]
            ref_jvp = torch.autograd.grad(ref_vjp, w, u, retain_graph=True)[0]
            got_jvp = torch.autograd.grad(got_vjp, w, u)[0]
        torch.testing.assert_close(got_vjp, ref_vjp, atol=0, rtol=0)
        torch.testing.assert_close(got_jvp, ref_jvp, atol=0, rtol=0)
        ordinary += 1
        copied += 1
    print(f"{failures} leaf-view rejections; {ordinary} out-of-place controls; "
          f"{copied} isolated-copy value/VJP/JVP controls; torch {torch.__version__}")


if __name__ == "__main__":
    run()
