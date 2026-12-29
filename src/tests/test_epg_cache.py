"""Versioned projection reuse and ownership of EPG table artifacts."""

import gc
import weakref

import torch

from mrlang._epg import Tables
from mrlang._repeats import outputs


def _tables():
    return Tables(
        pulse_ints=torch.tensor([[0, 0, i] for i in range(1, 5)], dtype=torch.int32),
        pulse_values=torch.zeros(4, 8),
        sample_ints=torch.zeros(4, 3, dtype=torch.int32),
        sample_times=torch.zeros(4, 2),
        factors=torch.tensor([1 + 1j, 2 - 1j, 3 + 2j, 4 - 2j], dtype=torch.complex128),
        phased=False,
        states=1,
        analytic=False,
        parts=2,
    )


def _cold(basis):
    # Independent reference, including the repeated parts and conjugation.
    return (_tables().factors[:, None] * basis.conj().repeat(2, 1)).to(torch.complex64)


def test_versioned_basis_edits_reuse_only_unchanged_projection():
    tables, device = _tables(), torch.device("cpu")
    # Views and their base share an ordinary PyTorch version counter.
    base = torch.tensor([[1 + 1j, 0, 7], [0, 2 - 1j, 8]], dtype=torch.complex64)
    basis = base[:, :2]
    first = tables.on(device, basis)
    assert tables.on(device, basis) is first
    torch.testing.assert_close(torch.view_as_complex(first[4]), _cold(basis))
    base[0, 1] = 3 + 2j
    second = tables.on(device, basis)
    assert second is not first
    assert tables.on(device, basis) is second
    torch.testing.assert_close(torch.view_as_complex(second[4]), _cold(basis))
    assert not torch.equal(first[4], second[4])
    assert tables.on(device, None) is tables.on(device, None)


def test_inference_basis_edits_recompute_projection():
    tables, device = _tables(), torch.device("cpu")
    with torch.inference_mode():
        base = torch.tensor([[1 + 1j, 0, 7], [0, 2 - 1j, 8]], dtype=torch.complex64)
        basis = base[:, :2]
        assert basis.is_inference()
        before = len(tables._on), len(tables._kept)
        first = tables.on(device, basis)
        torch.testing.assert_close(torch.view_as_complex(first[4]), _cold(basis))
        # A view/base edit has no observable version counter in inference mode.
        base[0, 1] = 3 + 2j
        second = tables.on(device, basis)
        torch.testing.assert_close(torch.view_as_complex(second[4]), _cold(basis))
        assert not torch.equal(first[4], second[4])
        assert (len(tables._on), len(tables._kept)) == before
        # Repeat edits: temporary numerical artifacts are not retained.
        for value in (0, 2, -1, 3):
            base[1, 0] = value * 1j
            fresh = tables.on(device, basis)
            torch.testing.assert_close(torch.view_as_complex(fresh[4]), _cold(basis))
        assert (len(tables._on), len(tables._kept)) == before


def test_uncompressed_outputs_do_not_keep_the_factors_alive():
    enabled = gc.isenabled()
    gc.disable()
    try:
        # Dense factors cannot be projected as a single output per sample.
        factors = torch.ones((3, 2, 2))
        ref = weakref.ref(factors)
        fixed = (None, None, torch.zeros((3, 3), dtype=torch.int32), None, factors)
        result = outputs(fixed)
        assert result[0] is fixed and result[1]
        assert outputs(fixed)[0] is fixed
        # It is the eligibility, not another call's tuple, that is kept.
        other = (None, None, fixed[2].clone(), None, factors)
        assert outputs(other)[0] is other
        del other, result, fixed, factors
        assert ref() is None
    finally:
        if enabled:
            gc.enable()


def test_compressed_outputs_still_reuse_eligible_projection():
    factors = torch.view_as_real(
        torch.tensor([[1 + 2j, 0], [0, 0], [0, 3 - 4j]], dtype=torch.complex64)
    )
    fixed = (None, None, torch.zeros((3, 3), dtype=torch.int32), None, factors)
    first, projected = outputs(fixed)
    assert not projected
    assert outputs(fixed)[0] is first
    torch.testing.assert_close(
        first[2][:, 2], torch.tensor([0, 0, 1], dtype=torch.int32)
    )
    torch.testing.assert_close(
        torch.view_as_complex(first[4])[:, 0], torch.tensor([1 + 2j, 0, 3 - 4j])
    )
