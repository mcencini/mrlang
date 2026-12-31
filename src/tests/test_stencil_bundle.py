"""Deploy generated stencils and both adjoints without a local compiler."""

import os
import subprocess
import sys
from pathlib import Path

import mrlang as mr
import pytest
import torch
from mrlang import _runtime
from mrlang._differences import difference
from mrlang._stencil import stencil
from mrlang._stencil_response import read
from test_stencil import compiler  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")


def apply(x, w):
    return stencil(x, w, [(1, -1), (0, 1)], [False, True], clamp=[True, False])


def replay(directory):
    assert not _runtime.jit_enabled()
    with mr.use_stencils(directory):
        # New values, spatially varying real weights and complex data.
        rng = torch.Generator().manual_seed(287)
        x = torch.randn(3, 5, dtype=torch.complex64, generator=rng, requires_grad=True)
        w = torch.randn(2, 3, 5, generator=rng, requires_grad=True)
        probe = torch.randn(x.shape, dtype=x.dtype, generator=rng)
        expected = w[0] * x[[1, 2, 2]].roll(1, 1) + w[1] * x.roll(-1, 1)
        result = apply(x, w)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(
            torch.autograd.grad(result, (x, w), probe),
            torch.autograd.grad(expected, (x, w), probe),
        )
        _, tangent = torch.func.jvp(apply, (x, w), (x, w))
        torch.testing.assert_close(tangent, 2 * expected)

        # The bundle observed only one forward difference, with another
        # spacing. Use it now in a full Newton solve and its adjoint.
        u = torch.tensor([0.01, 0.03, -0.01, 0.02], dtype=torch.double)
        stretch = 1 + torch.diff(u, append=u[-1:]) / 1.25
        stress = (0.7 * stretch + (0.5 * stretch.log() - 0.7) / stretch) / 1.25
        load = (3 * u + stress.roll(1) - stress).unsqueeze(0).requires_grad_()
        actual = mr.elastic_equilibrium(
            load,
            material="neo_hookean",
            axes=(0,),
            spacing=(1.25,),
            boundary=("clamp",),
            scheme="forward",
            shift=u.new_tensor(3.0),
            lam=u.new_tensor(0.5),
            mu=u.new_tensor(0.7),
            iters=6,
            cg_iters=30,
            tol=1e-10,
        )
        torch.testing.assert_close(actual[0], u, rtol=0, atol=1e-10)
        # Summing the equations cancels the internal stresses.
        (grad,) = torch.autograd.grad(actual.sum(), load)
        torch.testing.assert_close(grad, torch.full_like(load, 1 / 3))
    assert _runtime.jit_compile_count() == 0


@pytest.mark.usefixtures("compiler")
def test_stencil_bundle(tmp_path):
    directory = tmp_path / "bundle"
    x = torch.ones(3, 5, dtype=torch.complex64)
    w = torch.ones(2, 3, 5)
    with mr.build_stencils(directory):
        apply(x, w)
        difference(
            torch.ones(4, dtype=torch.double),
            0,
            spacing=(1.0,),
            boundary=("clamp",),
            scheme="forward",
        )
    with mr.use_stencils(directory):
        with pytest.raises(RuntimeError, match="stencil bundle has no"):
            stencil(x, w, [(1, -1), (0, 1)], [False, True])
        with pytest.raises(RuntimeError, match="nest"):
            with mr.build_stencils(tmp_path / "nested"):
                pass

    # Leaving the scope restores ordinary lookup. Even with this new
    # shape now available in the JIT cache, the bundle must refuse it.
    apply(x[:2], w[:, :2])
    with (
        mr.use_stencils(directory),
        pytest.raises(RuntimeError, match="stencil bundle has no"),
    ):
        apply(x[:2], w[:, :2])

    cache = tmp_path / "consumer"
    env = dict(
        os.environ,
        MRLANG_JIT="0",
        MRLANG_CACHE=str(cache),
        MRLANG_OPT=str(tmp_path / "missing"),
        PATH="",
        PYTHONPATH=str(Path(mr.__file__).resolve().parents[1]),
    )
    subprocess.run([sys.executable, __file__, str(directory)], env=env, check=True)
    assert not cache.exists()


@pytest.mark.usefixtures("compiler")
def test_a_bundle_for_a_card_is_made_without_one(tmp_path):
    x, w = torch.ones(3, 5, dtype=torch.complex64), torch.ones(2, 3, 5)
    with mr.build_stencils(tmp_path / "card", kinds="cuda"):
        apply(x, w)
    assert [f.name for f in (tmp_path / "card").iterdir()] == ["stencils_cuda.so"]
    with (
        mr.use_stencils(tmp_path / "card"),
        pytest.raises(RuntimeError, match="not built for cpu"),
    ):
        apply(x, w)

    # A card's double precision has roots, but no exponentials.
    u = torch.ones(4, dtype=torch.double)
    for function in (torch.exp, lambda u: torch.sin(u) + 1):
        with pytest.raises(NotImplementedError, match="single precision only"):
            with mr.build_stencils(tmp_path / "double", kinds=("cpu", "cuda")):
                response = read(function, u.dtype)
                stencil(u, u[:1], [(1,)], [True], response=response)
    assert not (tmp_path / "double").exists()
    with pytest.raises(ValueError, match="kinds"):
        with mr.build_stencils(tmp_path / "double", kinds="metal"):
            pass


def test_empty_or_failed_build(tmp_path):
    directory = tmp_path / "bundle"
    with pytest.raises(ValueError, match="nonempty"):
        with mr.build_stencils(directory):
            stencil(torch.empty(0), torch.ones(1), [(1,)], [True])
    with pytest.raises(ValueError, match="no stencils"):
        with mr.build_stencils(directory):
            pass
    assert not directory.exists()


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
