"""Both smooth-map passes in one joint-fit normal and its inner solve."""

from types import SimpleNamespace

import pytest
import torch

import mrlang as mr
from mrlang import _joint, _native


@pytest.mark.parametrize("spatial", [(13, 17), (2, 9, 13), (4, 6)])
def test_joint_maps(spatial, monkeypatch):
    if _native.solver_library("cpu") is None:
        pytest.skip("needs CPU solver module")
    random = torch.Generator().manual_seed(15131)

    def image(*size):
        return torch.randn(*size, *spatial, dtype=torch.complex64, generator=random)

    times = torch.linspace(0.1, 1, 4)
    full = spatial == (4, 6)
    smooth = mr.SmoothMaps(3, spatial, a=0) if full else None
    coils = mr.JointCoils(
        mr.LookLocker(times, spatial), 3, smooth=smooth, slices=len(spatial) == 3
    )
    wide = (coils.maps + coils.coils, *spatial)
    # Isolate the two ends of the normal, with unit weight between them.
    step = SimpleNamespace(
        G=coils,
        shape=coils.ishape,
        wide=wide,
        few=None,
        density=None,
        spectrum=None,
        fused=lambda *_: mr.Identity(wide),
    )
    real = mr.RealPart((coils.maps, *spatial), 1, image())
    normal = _joint._FramedNormal(step, image(3), image(4), image(4, coils.maps), real)
    b = image(coils.ishape[0])
    assert (b[coils.maps :].numel() == coils.coefficients(b).numel()) == full
    plan = mr.solver_plan(normal, None, b)
    assert "stays in C++" in plan, plan

    def unexpected(*args):
        pytest.fail("the framed solve called Python for a smooth map")

    with monkeypatch.context() as patch:
        patch.setattr(normal, "before", unexpected)
        patch.setattr(normal, "after", unexpected)
        x = mr.cg(normal, b, lam=0.8, iters=40, check=1, tol=1e-6)
    # The independent path uses torch.tensordot on the two small transforms
    # and explicitly clears unused coefficients in the final page.
    torch.testing.assert_close(
        normal._apply_native(x) + 0.8 * x, b, rtol=2e-5, atol=2e-5
    )

    # A reversed square transform has the same shape but different phases.
    if full:
        normal.smooth = coils.smooth.H
        assert normal._map_program(b.device) is None
        normal.smooth = coils.smooth
    # A custom transform without reusable tables still gets the original path.
    del coils.smooth._smooth_tables
    assert normal._map_program(b.device) is None
