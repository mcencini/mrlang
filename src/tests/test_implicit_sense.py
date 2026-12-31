"""Full and regular Cartesian fits against a dense real Newton solve."""

import mrlang as mr
import pytest
import torch


def _reference(y, prior, times, maps, lam, gains=None, *, mask):
    def fourier(n):
        axis = torch.arange(n, dtype=times.dtype) - n // 2
        return torch.exp(-2j * torch.pi * torch.outer(axis, axis) / n) / n**0.5

    dft = torch.kron(*(fourier(n) for n in maps.shape[1:]))

    def unpack(v):
        return torch.view_as_complex(v.view(*prior.shape, 2))

    def objective(v):
        rate, water = unpack(v)
        echoes = water * torch.exp(-25 * times[:, None, None] * rate.real)
        samples = (echoes[:, None] * maps).flatten(-2) @ dft.T
        prediction = samples.view_as(y)
        if gains is not None:
            prediction = prediction * gains[..., None, None]
        residual = (prediction if mask is None else prediction * mask) - y
        penalty = torch.view_as_real(unpack(v) - prior).square().sum()
        return (torch.view_as_real(residual).square().sum() + lam * penalty) / 2

    gradient = torch.func.grad(objective)
    hessian = torch.func.jacrev(gradient)
    start = torch.stack((prior[0], torch.zeros_like(prior[1])))
    v = torch.view_as_real(start).flatten()
    for _ in range(8):
        v = v - torch.linalg.solve(hessian(v), gradient(v))
    assert gradient(v).norm() < 1e-12
    return unpack(v)


@pytest.mark.parametrize("gain_dtype", [None, torch.float32, torch.complex64])
@pytest.mark.parametrize(
    "shape,axis,offset",
    [
        ((2, 3), None, None),
        ((4, 3), 0, 0),
        ((2, 6), 1, 0),
        ((2, 6), 1, 1),
        ((2, 3), "weighted", None),
        ((2, 6), "third", 2),
        ((2, 8), "fourth", 1),
        ((4, 4), "product", 1),
    ],
)
def test_sense_implicit_products(shape, axis, offset, gain_dtype):
    gen = torch.Generator().manual_seed(294)

    def image(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=gen)

    mask = None
    if axis == "weighted":
        mask = torch.tensor([0.5, -0.5, 0.5])
    elif axis == "third":
        mask = torch.zeros(6)
        mask[offset::3] = torch.tensor([-0.75, 0.75])
    elif axis == "fourth":
        mask = torch.arange(8) % 4 == offset
    elif axis == "product":
        mask = torch.zeros(2, 4, 4)
        mask[:, offset::2, ::2] = torch.tensor([0.5, 1.0])[:, None, None]
        mask[0, 1, 2] *= -1
    elif axis is not None:
        mask = torch.arange(shape[axis]) % 2 == offset
        if axis == 0:
            mask = mask[:, None]
    prior = image(2, *shape)
    prior[0] = 0.5 + 0.1 * prior[0].real
    times = torch.tensor([0.005, 0.014, 0.028])
    maps = image(2, *shape)
    maps[:, 0, 1] = 0
    y = image(3, 2, *shape)
    inputs = y, prior, times, maps, torch.tensor(4.0)
    if gain_dtype is not None:
        gains = torch.randn(2, 3, dtype=gain_dtype, generator=gen).T * 0.6
        gains[1, 0] = 0
        inputs += (gains,)
    directions = tuple(
        torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in inputs
    )
    directions[2].mul_(0.005)

    def products(fit, args, *, tangent=False):
        for a in args:
            a.requires_grad_()
        z = fit(*args)
        shifted = tuple(d.to(a) for a, d in zip(args, directions, strict=True))
        if tangent:
            # Transpose the dense solution pullback for an independent JVP.
            probe = torch.zeros_like(z, requires_grad=True)
            pull = torch.autograd.grad(z, args, probe, create_graph=True)
            (dz,) = torch.autograd.grad(pull, probe, shifted, retain_graph=True)
        g = torch.autograd.grad(
            torch.view_as_real(z - 0.25).square().mean(), args, create_graph=True
        )
        hv = torch.autograd.grad(g, args, shifted)
        out = (z, *g, *hv)
        return (out, dz) if tangent else out

    expected, want_dz = products(
        lambda *inputs: _reference(*inputs, mask=mask),
        tuple(a.cdouble() if a.is_complex() else a.double() for a in inputs),
        tangent=True,
    )
    candidate = expected[0].detach().cfloat()

    def fit(y, prior, times, maps, lam, gains=None):
        model = mr.MultiEcho(times, shape, field=False, scale={"R2": 25.0})
        return mr.implicit_echo_fit(
            model,
            y,
            prior,
            solution=candidate,
            lam=lam,
            encoding=mr.Sense(maps, mask=mask),
            gains=gains,
        )

    actual = products(fit, inputs)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want.to(got), rtol=5e-4, atol=2e-5)
    _check_forward(fit, inputs, directions, expected, want_dz)
    fixed = fit(y, prior, times, maps.detach(), *inputs[4:])
    torch.testing.assert_close(
        torch.autograd.grad(fixed, y, fixed.detach())[0],
        torch.autograd.grad(fit(*inputs), y, fixed.detach())[0],
    )
    with torch.no_grad():
        torch.testing.assert_close(fit(*inputs), candidate)
        with pytest.raises(ArithmeticError, match="stationarity"):
            fit(y * 2, *inputs[1:])


def _check_forward(fit, inputs, directions, expected, want_dz):
    fw = torch.autograd.forward_ad
    for record in (True, False):
        with torch.set_grad_enabled(record), fw.dual_level():
            duals = tuple(
                fw.make_dual(a, d) for a, d in zip(inputs, directions, strict=True)
            )
            z = fit(*duals)
            point, dz = fw.unpack_dual(z)
            torch.testing.assert_close(point, expected[0].to(point))
            torch.testing.assert_close(dz, want_dz.to(dz), rtol=5e-4, atol=2e-5)
            if record:
                loss = torch.view_as_real(z - 0.25).square().mean()
                first = torch.autograd.grad(
                    fw.unpack_dual(loss).tangent, inputs, retain_graph=True
                )
                second = tuple(
                    fw.unpack_dual(v).tangent for v in torch.autograd.grad(loss, duals)
                )
                for result in (first, second):
                    for got, want in zip(result, expected[-len(inputs) :], strict=True):
                        torch.testing.assert_close(
                            got, want.to(got), rtol=5e-4, atol=2e-5
                        )
            else:
                assert not dz.requires_grad


def test_implicit_encoding_guards():
    model = mr.MultiEcho([0.01, 0.02], (2, 3), field=False)
    prior = model.initial()
    maps = torch.ones(2, 2, 3, dtype=prior.dtype)
    data = torch.zeros(2, 2, 2, 3, dtype=prior.dtype)

    def fit(op):
        return mr.implicit_echo_fit(
            model, data, prior, lam=1, solution=prior, encoding=op
        )

    torch.testing.assert_close(fit(mr.Sense(maps, mask=torch.ones(2, 3))), prior)
    # A single acquired sample would couple all six sites.
    pattern = torch.zeros(2, 3)
    pattern[0, 0] = 1
    with pytest.raises(NotImplementedError, match="regular grid"):
        fit(mr.Sense(maps, mask=pattern))
    fw = torch.autograd.forward_ad
    with fw.dual_level():
        weights = torch.ones(2, 3)
        mask = fw.make_dual(weights, weights)
        with pytest.raises(NotImplementedError, match="fixed sampling"):
            fit(mr.Sense(maps, mask=mask))


def test_alias_condition_and_mask_guards():
    model = mr.MultiEcho([0.01, 0.02], (4, 3), field=False)
    prior = model.initial()
    maps = torch.ones(1, 4, 3, dtype=prior.dtype)
    data = torch.zeros(2, 1, 4, 3, dtype=prior.dtype)
    mask = torch.tensor([1.0, 0.0, 1.0, 0.0])[:, None]

    def fit(pattern, limit=4):
        return mr.implicit_echo_fit(
            model,
            data,
            prior,
            solution=prior,
            lam=1,
            encoding=mr.Sense(maps, mask=pattern),
            max_condition=limit,
        )

    # At zero water the rate block is I. The two echoes make the water
    # block [[2,1],[1,2]] per pair, giving condition 3. Checking only
    # the diagonal entries would miss the violation of the 2.5 limit.
    torch.testing.assert_close(fit(mask), prior)
    with pytest.raises(ArithmeticError, match="ill-conditioned"):
        fit(mask, 2.5)
    for pattern in (
        torch.tensor([1.0, 0.0, 1.0]),
        mask * torch.tensor([0.5, 0.7, 0.8, 0.9])[:, None],
        torch.tensor([1.0, 1.0, 0.0, 0.0])[:, None],
    ):
        with pytest.raises(NotImplementedError, match="regular grid"):
            fit(pattern)
    with pytest.raises(NotImplementedError, match="fixed sampling"):
        fit(mask.requires_grad_())


@pytest.mark.parametrize("vary_maps", [False, True])
def test_one_live_input_under_no_grad(vary_maps):
    # A single water-only echo. Unit samples backproject to a DC impulse
    # of height sqrt(6). At zero maps, only the adjoint data changes.
    model = mr.MultiEcho([0.0], (2, 3), field=False, decay=False)
    fit = model.initial()
    maps = torch.zeros(2, 2, 3, dtype=fit.dtype)
    data = torch.zeros(1, 2, 2, 3, dtype=fit.dtype)
    fw = torch.autograd.forward_ad
    with torch.no_grad(), fw.dual_level():
        if vary_maps:
            maps = fw.make_dual(maps, torch.full_like(maps, 1j))
            data.fill_(1)
            scale = -2j
        else:
            maps.fill_(1)
            data = fw.make_dual(data, torch.ones_like(data))
            scale = 2 / 3
        z = mr.implicit_echo_fit(
            model, data, fit, solution=fit, lam=1, encoding=mr.Sense(maps)
        )
        want = torch.zeros_like(fit)
        want[0, 1, 1] = scale * 6**0.5
        torch.testing.assert_close(
            fw.unpack_dual(z).tangent, want, rtol=2e-6, atol=2e-6
        )


def test_gain_guards():
    model = mr.MultiEcho([0.01, 0.02], (2, 3), field=False)
    prior = model.initial()
    op = mr.Sense(torch.ones(3, 2, 3, dtype=prior.dtype))
    data = torch.zeros(2, 3, 2, 3, dtype=prior.dtype)

    def fit(gains, encoding=op):
        return mr.implicit_echo_fit(
            model,
            data if encoding is not None else data[:, 0],
            prior,
            lam=1,
            solution=prior,
            encoding=encoding,
            gains=gains,
        )

    with pytest.raises(ValueError, match="encoding"):
        fit(torch.ones(2, 3), None)
    with pytest.raises(ValueError, match="shape"):
        fit(torch.ones(3, 2))
    with pytest.raises(TypeError, match="float32"):
        fit(torch.ones(2, 3, dtype=torch.double))
    with pytest.raises(ValueError, match="finite"):
        fit(torch.full((2, 3), complex(1, float("inf"))))


def test_gain_only_under_no_grad():
    # At zero gains the adjoint data tangent survives, the normal tangent vanishes.
    model = mr.MultiEcho([0.0], (2, 3), field=False, decay=False)
    fit = model.initial()
    op = mr.Sense(torch.ones(2, 2, 3, dtype=fit.dtype))
    y = torch.ones(1, 2, 2, 3, dtype=fit.dtype)
    fw = torch.autograd.forward_ad
    with torch.no_grad(), fw.dual_level():
        gains = torch.zeros(1, 2, dtype=fit.dtype)
        z = mr.implicit_echo_fit(
            model,
            y,
            fit,
            solution=fit,
            lam=1,
            encoding=op,
            gains=fw.make_dual(gains, torch.full_like(gains, 1j)),
        )
        want = torch.zeros_like(fit)
        want[0, 1, 1] = -2j * 6**0.5
        torch.testing.assert_close(
            fw.unpack_dual(z).tangent, want, rtol=2e-6, atol=2e-6
        )
