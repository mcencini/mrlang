"""Odd-centering plans do not allocate unused phase volumes."""

import pytest
import torch

import mrlang as mr
from mrlang import _apply, _choices
from mrlang._linop import FFT, Later, _Compose, form, resolved


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_deferred_phases_have_the_same_form_and_weights(dtype):
    # The FFT and its adjoint share the same two arrays, including in the
    # ordinary spelling of an odd transform.
    F = FFT((2, 5, 7, 9), (1, 2, 3))
    D = mr.Diagonal(torch.ones(5, 7, 9), F.oshape)
    N = _Compose([F.H, D, F])
    text, deferred = form(N, dtype=dtype, defer_phases=True)
    assert not F._phase_cache
    assert sum(isinstance(w, Later) for w in deferred) == 2

    want_text, want = form(N, dtype=dtype)
    assert text == want_text
    assert len(deferred) == len(want)
    for w, expected in zip(deferred, want, strict=True):
        assert resolved(w) is expected
    assert all(w.dtype == dtype for w in want if w.is_complex())


@pytest.mark.parametrize("way", ["callbacks", "plain"])
def test_odd_mode_probes_do_not_make_phases(monkeypatch, way):
    F = FFT((2, 5, 7, 9), (1, 2, 3))
    D = mr.Diagonal(torch.ones(5, 7, 9), F.oshape)
    N = _Compose([F.H, D, F])
    plain, callback = object(), object()
    monkeypatch.setattr(_apply, "kernel", lambda *a, **k: plain)
    monkeypatch.setattr(
        _apply, "odd_kernel", lambda op, device: (callback, form(op, True)[1])
    )
    monkeypatch.setattr(_choices, "kernel_of", lambda *a, **k: way)
    monkeypatch.delenv("MRLANG_LINES", raising=False)

    def never(*a, **k):
        pytest.fail("A catalog probe made actual phase arrays")

    monkeypatch.setattr(FFT, "_phases", never)
    assert _apply._there(N, torch.device("cuda"), torch.complex64)
    step = _apply._step(N, torch.device("cuda"), torch.complex64)
    assert step.fn is (callback if way == "callbacks" else plain)
    assert sum(isinstance(w, Later) for w in step.weights) == (
        0 if way == "callbacks" else 2
    )
    assert not F._phase_cache
