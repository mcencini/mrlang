"""Route identity and uncompressed MultiEcho references for #1018."""

import pytest
import torch

from bench import echo_routes as routes

CPU = torch.device("cpu")


@pytest.mark.parametrize("shape", [(8, 10), (6, 8, 10)])
def test_staged(shape):
    result = routes.compare("staged", shape, CPU, 2)
    assert result["cuts"] == [2, 8]
    assert len(result["passes"]) == 3
    assert result["relative_error"] < 2e-5


@pytest.mark.parametrize("shape", [(8, 10), (6, 8, 10)])
def test_listed(shape):
    op, _, _ = routes.problem(shape, CPU)
    text, _ = routes.form(op, device=CPU)
    symbol = routes._runtime.symbol(text, op._even())
    plain = any(
        hasattr(lib, symbol) for lib in routes._runtime._libraries("cpu", False)
    )
    if not plain and not routes._runtime.compiled(op, CPU):
        pytest.skip("needs installed model catalogue")
    result = routes.compare("listed", shape, CPU, 2)
    assert result["listed_kernel"] in ("plain", "line")
    assert result["relative_error"] < 2e-5


def test_apart_cuts_without_card(monkeypatch):
    op, x, reference = routes.problem((8, 10), CPU)
    # Only the split decision sees a CUDA descriptor and a memory limit.
    # Run the separate products on their original CPU tensors.
    monkeypatch.setattr(routes._apply._stream, "available", lambda device: 1 << 30)
    call, info = routes.apart(op, torch.device("cuda"))
    assert info["parts"] == [[12, 8, 10], [12, 8, 10], [3, 8, 10]]
    torch.testing.assert_close(call(x).cdouble(), reference(), rtol=2e-4, atol=2e-5)


def test_absent_routes_never_substitute(monkeypatch):
    op, _, _ = routes.problem((8, 10), CPU)
    monkeypatch.setattr(routes._runtime, "_libraries", lambda *_: [])
    monkeypatch.setattr(routes._runtime, "_panel_kernel", lambda *_: None)
    with pytest.raises(RuntimeError, match="listed"):
        routes.listed(op, CPU)
    with pytest.raises(RuntimeError, match="_model_apart"):
        routes.apart(op, CPU)
    monkeypatch.setattr(routes._composed, "composed", lambda *_: "absent")
    with pytest.raises(RuntimeError, match="absent"):
        routes.staged(op, CPU)
