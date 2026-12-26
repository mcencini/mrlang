"""The deciding rules of runtime/common/rules.h, asked through the library
the wheel ships (the compiler asks the same source when it writes the
kernels: tests/test_frontend.py, the generated line kernels)."""

import mrlang as mr
import pytest
import torch
from mrlang import _rules
from mrlang._linop import Pad

pytestmark = pytest.mark.skipif(
    _rules.rules_library() is None, reason="rules_cpu_*.so is not built"
)


def parts(op):
    found = _rules.passes(op)
    return None if found is None else (found.state, [p for p, _ in found.parts])


def test_forward_adjoint_and_normal_of_a_cartesian_encoding():
    maps = torch.randn(3, 6, 8, 10, dtype=torch.complex64)
    E = mr.Sense(maps, mask=torch.ones(6, 8, 10))
    assert parts(E) == ("forward", ["load", "transform", "store"])
    assert parts(E.H) == ("adjoint", ["load", "transform", "store"])
    state, found = parts(E.N)
    assert state == "normal"
    assert found[:2] == ["load", "transform"] and found[-2:] == ["back", "store"]
    assert set(found[2:-2]) == {"middle"}


def test_wave_encoding_is_two_stages():
    maps = torch.randn(3, 6, 8, 10, dtype=torch.complex64)
    psf = mr.wave_psf(20, (6, 8), 4.0, 18000.0, 3, 2.0, 0.1)
    E = mr.Wave(maps, 20, psf)
    found = _rules.passes(E)
    assert found.state == "forward" and found.stages == 2
    assert found.parts == (
        ("load", 0),
        ("fill", 0),
        ("transform", 0),
        ("store", 0),  # the wave's phase along y, and along z
        ("store", 0),
        ("transform", 1),
    )
    found = _rules.passes(E.H)
    assert found.state == "adjoint" and found.stages == 2
    assert [p for p, _ in found.parts] == [
        "transform",
        "store",
        "store",
        "transform",
        "crop",
        "tail",
    ]
    assert "Coils.H: tail of stage 2" in found.text(list(reversed(E.H._factors())))


def test_the_zero_filled_convolution():
    n, big = (6, 8), (12, 16)
    Z = Pad(n, big, corner=True)
    F = mr.FFT(big, axes=(0, 1), centred=False)
    K = mr.Diagonal(torch.rand(big), big)
    op = Z.H @ F.H @ K @ F @ Z
    assert parts(op) == ("normal", ["fill", "transform", "middle", "back", "crop"])
    # Zero-filled lines are transformed uncentred, and there and back.
    assert (
        parts(Z.H @ mr.FFT(big, axes=(0, 1)).H @ K @ mr.FFT(big, axes=(0, 1)) @ Z)
        is None
    )
    assert parts(F @ Z) is None


def test_what_the_rules_refuse():
    shape = (8, 8)
    F = mr.FFT(shape, axes=(0, 1))
    w = mr.Diagonal(torch.rand(shape), shape)
    assert parts(w) is None  # no transform
    assert parts(F @ F) is None  # the same axes twice
    ax0, ax1 = mr.FFT(shape, axes=(0,)), mr.FFT(shape, axes=(1,))
    assert parts(ax0 @ w @ ax1) == ("forward", ["transform", "store", "transform"])
    # Directions that differ: a chain that turns, a stage for each.
    assert _rules.passes(ax0.H @ ax1).stages == 2


def labels(f):
    return [_rules.LABELS[k] for k in _rules.along(f)]


def test_every_operator_axis_by_axis():
    maps = torch.randn(3, 6, 8, 10, dtype=torch.complex64)
    assert labels(mr.Coils(maps, (6, 8, 10))) == ["each"] * 4
    # (Multiply copies a weight out along an inner axis of length one, so
    # "same" is seen along leading axes only, for now.)
    one = mr.Diagonal(torch.rand(8, 10), (3, 6, 8, 10))
    assert labels(one) == ["same", "same", "each", "each"]
    F = mr.FFT((3, 6, 8, 10), axes=(1, 3))
    assert labels(F) == ["same", "mixes", "same", "mixes"]
    assert labels(F.H) == labels(F)
    Z = Pad((3, 6, 8, 10), (3, 6, 8, 20))
    assert labels(Z) == ["same", "same", "same", "resizes"]
    M = mr.Mix(torch.randn(4, 2, 6, 8), (2, 6, 8), axis=0)
    assert labels(M) == ["mixes", "each", "each"]
    assert labels(mr.Wavelet((16, 16))) == ["unknown"] * 2


def test_axes_a_product_can_run_in_pieces_along():
    maps = torch.randn(3, 6, 8, 10, dtype=torch.complex64)
    E = mr.Sense(maps, mask=torch.ones(6, 8, 10))
    # Every coil on its own; no place of k-space without the whole image.
    assert _rules.separable(E) == (True, False, False, False)
    assert _rules.separable(E.H) == (False, False, False)
    frames = mr.FFT((5, 6, 8, 10), axes=(2, 3))
    assert _rules.separable(frames) == (True, True, False, False)
    M = mr.Mix(torch.randn(4, 2, 6, 8), (2, 6, 8), axis=0)
    assert _rules.separable(M) == (False, True, True)
    psf = mr.wave_psf(20, (6, 8), 4.0, 18000.0, 3, 2.0, 0.1)
    assert _rules.separable(mr.Wave(maps, 20, psf)) == (True, False, False, False)
    assert _rules.separable(mr.Wavelet((16, 16))) == (False, False)


@pytest.mark.parametrize("coils", [2, 5])
def test_the_labels_agree_with_the_slab_planner(coils):
    """Where today's planner (``_stream.find_split``, a method per operator
    class) splits along a leading axis that reaches the output, the rule
    that reads the labels allows it too."""
    from mrlang import _stream

    maps = torch.randn(coils, 8, 12, dtype=torch.complex64)
    ops = [
        mr.Sense(maps, mask=torch.ones(8, 12)),
        mr.FFT((coils, 8, 12), axes=(1, 2)) @ mr.Diagonal(maps, (coils, 8, 12)),
        mr.Diagonal(maps, (coils, 8, 12)),
    ]
    for op in ops:
        split = _stream.find_split(op)
        if split is not None and not split.summed:
            assert _rules.separable(op)[0]


def _steps(op):
    """The numbered steps of ``op``'s plan."""
    lines = [ln.strip() for ln in op.plan().splitlines()]
    return [ln.split(". ", 1)[1] for ln in lines if ln[:1].isdigit()]


def test_a_torch_operator_in_the_middle_leaves_both_sides_fused():
    """A function of the user's stands between two runs of factors: each
    run is still one kernel, forward and adjoint, and in the normal
    operator everything between the function and its adjoint is one."""
    torch.manual_seed(0)
    n = 16
    maps = torch.randn(4, n, n, dtype=torch.complex64)
    mask = (torch.rand(n, n) > 0.5).float()
    ramp = torch.exp(1j * torch.linspace(0, 1, n))
    E = mr.Sense(maps, mask=mask)
    T = mr.TorchOp(lambda x: x * ramp, (n, n), (n, n))
    before = mr.Diagonal(torch.rand(n, n))
    A = E @ T @ before

    forward, adjoint, normal = _steps(A), _steps(A.H), _steps(A.N)
    assert len(forward) == 3 and forward[1].startswith("TorchOp(")
    assert forward[2].startswith("Sampling @ FFT @ Coils")
    assert len(adjoint) == 3 and adjoint[1].startswith("TorchOp.H(")
    assert adjoint[0].startswith("Coils.H @ FFT.H @ Sampling.H")
    # one kernel on each side, the function, and one kernel for E^H E:
    # exactly the kernel E.N is by itself
    assert len(normal) == 5
    assert normal[1].startswith("TorchOp(") and normal[3].startswith("TorchOp.H(")
    assert normal[2] == _steps(E.N)[0]

    x = torch.randn(n, n, dtype=torch.complex64)
    want = E.H(E(T(before(x))))
    want = before.H(T.H(want))
    assert torch.allclose(A.N(x), want, rtol=1e-4, atol=1e-4)


def test_a_torch_operator_keeps_the_toeplitz_normal_between_its_sides():
    torch.manual_seed(0)
    n = 16
    maps = torch.randn(4, n, n, dtype=torch.complex64)
    traj = (torch.rand(600, 2) - 0.5) * n
    E = mr.Sense(maps, traj=traj)
    T = mr.TorchOp(lambda x: 2 * x, (n, n), (n, n))
    normal = _steps((E @ T).N)
    assert normal[0].startswith("TorchOp(") and normal[-1].startswith("TorchOp.H(")
    assert len(normal) == 3 and "ZeroFill" in normal[1]  # one convolution
    assert not any("NUFFT" in s for s in normal)  # no gridding: the function


def test_the_readout_rule_moves_the_transform_to_the_data():
    """A mask that is the same along the readout: the transform along it
    is applied to the data once, and what is left runs in pieces along the
    readout (Anderson, Tamir et al., arXiv 1809.04195)."""
    torch.manual_seed(0)
    nz, ny, nx = 6, 8, 10
    maps = torch.randn(3, nz, ny, nx, dtype=torch.complex64)
    mask = (torch.rand(nz, ny, 1) > 0.4).float()  # phase encodes only
    E = mr.Sense(maps, mask=mask)
    assert _rules.separable(E) == (True, False, False, False)
    assert _rules.readout(E)[:3] == (None, None, None)
    assert _rules.readout(E)[3] is not None

    reduced, to_data, axes = _rules.decouple(E)
    assert axes == (3,)
    assert _rules.separable(reduced) == (True, False, False, True)
    x = torch.randn(nz, ny, nx, dtype=torch.complex64)
    y = E(x)
    assert torch.allclose(reduced(x), to_data(y), rtol=1e-4, atol=1e-5)
    assert torch.allclose(reduced.H(to_data(y)), E.H(y), rtol=1e-4, atol=1e-5)
    assert torch.allclose(reduced.N(x), E.N(x), rtol=1e-4, atol=1e-5)

    # a mask that varies along every axis: nothing moves
    full = mr.Sense(maps, mask=(torch.rand(nz, ny, nx) > 0.4).float())
    assert _rules.decouple(full) is None
