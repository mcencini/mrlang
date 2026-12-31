"""Public nonlinear mechanics against a two-node bar with one free endpoint."""

import mrlang as mr
import pytest
import torch
from test_stencil import compiler  # noqa: F401


def bar():
    return dict(
        material="stvk",
        axes=(0,),
        boundary=("clamp",),
        spacing=(1.0,),
        scheme="forward",
        stiffness=torch.ones(1),
        shift=torch.tensor(3.0),
        iters=6,
        cg_iters=10,
        tol=1e-5,
    )


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("stvk", [True, False])
def test_bar_derivatives(stvk):
    # The clamped end has zero gradient stencil. Only the element
    # connecting prescribed v to free u contributes to internal forces.
    args = torch.tensor(
        [0.05, 0.12, 0.015, 0.95, 2.7, 0.2, 0.03, 1.3, 0.01 if stvk else 0.6],
        dtype=torch.double,
    )
    direction = torch.linspace(-0.2, 0.4, len(args), dtype=args.dtype)

    def generated(q):
        _, _, v, h, shift, k, a, c, d = q
        load = q[:2].reshape(1, 2)
        settings = bar()
        settings.update(shift=shift, spacing=h[None], tol=1e-11)
        if stvk:
            settings.update(stiffness=c[None], eigenstrain=d.expand_as(load))
        else:
            settings.pop("stiffness")
            settings.update(material="neo_hookean", lam=c, mu=d)
        u, r = mr.elastic_equilibrium(
            load,
            **settings,
            prescribed=torch.tensor([[True, False]]),
            values=v.expand_as(load),
            springs=(k.expand_as(load), a.expand_as(load)),
            return_reaction=True,
        )
        return torch.cat([u.flatten(), r.flatten()])

    def explicit(q):
        left, right, v, h, shift, k, a, c, d = q

        def force(u):
            f = 1 + (u - v) / h
            if stvk:
                strain = (f * f - 1) / 2 - d
                return c * strain * f / h, c * (strain + f * f) / h**2
            stress = d * f + (c * f.log() - d) / f
            tangent = d + (c + d - c * f.log()) / f**2
            return stress / h, tangent / h**2

        u = v
        for _ in range(7):
            stress, tangent = force(u)
            u = u - (stress + shift * u + k * (u - a) - right) / (tangent + shift + k)
        reaction = shift * v + k * (v - a) - left - force(u)[0]
        return torch.stack((v, u, reaction, torch.zeros_like(u)))

    def products(fn):
        def objective(q):
            return fn(q).square().sum()

        y, dy = torch.func.jvp(fn, (args,), (direction,))
        grad, hv = torch.func.jvp(torch.func.grad(objective), (args,), (direction,))
        z = args.clone().requires_grad_()
        (reverse,) = torch.autograd.grad(objective(z), z, create_graph=True)
        (twice,) = torch.autograd.grad(reverse, z, direction)
        mixed = torch.func.grad(
            lambda v: torch.func.jvp(objective, (v,), (direction,))[1]
        )(args)
        return y, dy, grad, hv, reverse, twice, mixed

    torch.testing.assert_close(
        products(generated), products(explicit), rtol=1e-8, atol=2e-10
    )


@pytest.mark.usefixtures("compiler")
def test_translation_and_start():
    load = torch.tensor([0.12, -0.09])[:, None, None].expand(2, 2, 3)
    start = torch.zeros_like(load, requires_grad=True)
    shift = torch.tensor(3.0, requires_grad=True)
    u = mr.elastic_equilibrium(
        load,
        material="neo_hookean",
        axes=(-1, 0),
        spacing=(1.0, 2.0),
        boundary=("periodic", "clamp"),
        scheme="central",
        shift=shift,
        lam=torch.tensor(1.0),
        mu=torch.tensor(0.5),
        x0=start,
        iters=2,
        cg_iters=3,
        tol=1e-5,
    )
    torch.testing.assert_close(u, load / shift)
    dx, ds = torch.autograd.grad(u.sum(), (start, shift), allow_unused=True)
    assert dx is None
    torch.testing.assert_close(ds, -load.sum() / shift**2)


@pytest.mark.parametrize(
    "change,error,match",
    [
        (dict(material="hooke"), ValueError, "material"),
        (dict(lam=torch.tensor(1.0)), ValueError, "no Lamé"),
        (dict(material="neo_hookean"), ValueError, "stiffness"),
        (dict(material="neo_hookean", stiffness=None), ValueError, "lam and mu"),
        (
            dict(material="neo_hookean", stiffness=None, eigenstrain=torch.zeros(1, 2)),
            ValueError,
            "eigenstrain",
        ),
        (dict(stiffness=torch.tensor([-1.0])), ValueError, "dominant"),
        (dict(shift=torch.tensor(0.0)), ValueError, "positive"),
        (dict(tol=1e-9), ValueError, "tolerance"),
        (dict(spacing=(0.0,)), ValueError, "spacing"),
        (dict(return_reaction=True), ValueError, "prescribed"),
        (dict(axes=(0, 0)), ValueError, "distinct"),
    ],
)
def test_refuse(change, error, match):
    with pytest.raises(error, match=match):
        mr.elastic_equilibrium(torch.zeros(1, 2), **(bar() | change))


def test_unavailable_transforms():
    x = torch.zeros(1, 2)

    def solve(load):
        return mr.elastic_equilibrium(load, **bar())

    with torch.autocast("cpu"), pytest.raises(NotImplementedError, match="autocast"):
        solve(x)
    with pytest.raises(NotImplementedError, match="vmap"):
        torch.vmap(solve)(x.unsqueeze(0))
    with pytest.raises(NotImplementedError, match="one forward"):
        torch.func.jvp(lambda z: torch.func.jvp(solve, (z,), (x,))[1], (x,), (x,))
    fw = torch.autograd.forward_ad
    with fw.dual_level(), pytest.raises(NotImplementedError, match="torch.func.jvp"):
        solve(fw.make_dual(x, x))


@pytest.mark.usefixtures("compiler")
def test_nonlinear_checks_reach_the_caller():
    load = torch.tensor([[0.0, 0.1]])
    settings = bar()
    with pytest.raises(RuntimeError, match="Newton.*residual"):
        mr.elastic_equilibrium(load, **(settings | dict(iters=1)))
    settings.pop("stiffness")
    settings.update(material="neo_hookean", lam=torch.tensor(1.0), mu=torch.tensor(1.0))
    with pytest.raises(ValueError, match="positive determinant"):
        mr.elastic_equilibrium(load, **settings, x0=torch.tensor([[0.0, -1.1]]))
    with pytest.raises(ArithmeticError, match="stable shifted"):
        mr.elastic_equilibrium(load, **settings, x0=torch.tensor([[0.0, -0.7]]))
