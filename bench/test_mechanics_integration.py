"""Small independent checks on the two stages of the load sequence."""

import os
import shutil

import pytest
import torch
from mrlang import _compile

from bench.mechanics_integration import frame, replay, run, setup, verify


def test_regularized_equilibrium(tmp_path, monkeypatch):
    opt = _compile._ROOT / "build" / "compiler" / "mrlang-opt"
    if not shutil.which(os.environ.get("MRLANG_OPT", str(opt))):
        pytest.skip("needs mrlang-opt")
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    n = 8
    x, y, grad, params = setup(n)
    data = frame(x, y, 0)
    result, info = run(data, grad, params, None)
    load, u, reaction = result
    # Independent periodic inverse for each component.
    wave = 4 * torch.sin(torch.pi * torch.fft.fftfreq(n, dtype=torch.float64)).square()
    expected = torch.fft.ifft2(
        torch.fft.fft2(data) / (1 + 0.49 * wave[:, None] + 0.16 * wave)
    )
    torch.testing.assert_close(torch.complex(*load), expected, rtol=0, atol=1e-10)
    assert info["smooth_cg"] > 0
    assert verify(data, params, *result)["min_det"] > 0
    assert reaction[:, 0].norm() > 0
    with pytest.raises(ArithmeticError):
        verify(data, params, load, u, -reaction)
    with pytest.raises(ArithmeticError):
        verify(data, params, load, 0.9 * u, reaction)

    # Reusing the same frame's converged state needs no Newton correction.
    repeated, _ = run(data, grad, params, u)
    assert torch.equal(u, repeated[1])
    counts = replay(data, grad, params, u, repeated)
    assert counts["newton"] == 0 and counts["inner_cg"] == []
    assert counts["live_bytes"] >= u.nbytes + data.nbytes
