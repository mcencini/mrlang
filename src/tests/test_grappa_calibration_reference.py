"""Complex calibration sensitivities of the actual GRAPPA ridge solve.

The reference gathers scalar samples and differentiates the defining
linear system, not MRLang's blocked Gram or Cholesky implementation.
This does not yet test differentiation of an encoding built from the kernels.
"""

import numpy as np
import pytest
import torch
from mrlang._grappa import _calibrated


def reference(acs, tangent, cell, size, lam):
    coils, n = acs.shape
    half = size // 2
    offsets = range(-half, half + 1)
    W = np.zeros((coils, coils, size), dtype=np.complex128)
    dW = np.zeros_like(W)
    W[:, :, half] = np.eye(coils)

    def gather(x, which):
        return np.array(
            [
                [x[c, p + o] for p in range(half, n - half)]
                for c in range(coils)
                for o in which
            ]
        )

    T, dT = (gather(x, [0]) for x in (acs, tangent))
    for t, on in enumerate(cell):
        if on:
            continue
        which = [o for o in offsets if cell[(t + o) % len(cell)]]
        S, dS = (gather(x, which) for x in (acs, tangent))
        N = S @ S.conj().T
        dN = dS @ S.conj().T + S @ dS.conj().T
        eye = np.eye(len(S))
        H = N + lam * np.trace(N).real / len(S) * eye
        dH = dN + lam * np.trace(dN).real / len(S) * eye
        B = S @ T.conj().T
        dB = dS @ T.conj().T + S @ dT.conj().T
        X = np.linalg.solve(H, B)
        dX = np.linalg.solve(H, dB - dH @ X)
        for k, o in enumerate(which):
            W[:, :, o + half] = X.conj().T[:, k :: len(which)]
            dW[:, :, o + half] = dX.conj().T[:, k :: len(which)]
    return W, dW


@pytest.mark.parametrize("seed", [15, 1234, 728490])
@pytest.mark.parametrize(
    "cell,size,lam",
    [
        ((True, False), 5, 0.07),
        ((False, True, False), 7, 0.2),
        ((True, False), 3, 0.0),
    ],
)
def test_calibration_sensitivity(cell, size, lam, seed):
    rng = np.random.default_rng(seed)

    def random(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    a, da = random((3, 21)), random((3, 21))
    w, dw = reference(a, da, cell, size, lam)
    eps = 2e-6
    fd = (
        reference(a + eps * da, da, cell, size, lam)[0]
        - reference(a - eps * da, da, cell, size, lam)[0]
    ) / (2 * eps)
    np.testing.assert_allclose(fd, dw, atol=2e-8, rtol=2e-6)

    x = torch.tensor(a, requires_grad=True)
    dx, mask = torch.tensor(da), torch.tensor(cell)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, dx)
        v, dv = torch.autograd.forward_ad.unpack_dual(
            _calibrated(dual, mask, (size,), lam)
        )
        np.testing.assert_allclose(v.detach().numpy(), w, rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(dv.detach().numpy(), dw, rtol=2e-10, atol=2e-10)

    cot = random(w.shape)
    v = _calibrated(x, mask, (size,), lam)
    g = torch.autograd.grad(v, x, torch.tensor(cot))[0]
    np.testing.assert_allclose(
        np.vdot(g.numpy(), da).real,
        np.vdot(cot, dw).real,
        rtol=2e-10,
        atol=2e-10,
    )
