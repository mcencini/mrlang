"""Checked Fourier scaling for matrix-free scalar CPU NUFFT least squares."""

import math

import torch

from . import _least_squares as ls
from . import _precond, _stream
from ._jacobi_solve import Attempt, scaled
from ._linop import Coils, _Compose
from ._nufft import NUFFT


def eligible(a):
    """Cheap structural screen. The actual pair is checked again for setup."""
    if type(a) not in (NUFFT, _Compose):
        return False
    factors = a._factors()
    if tuple(map(type, factors)) not in ((NUFFT,), (NUFFT, Coils)):
        return False
    n = factors[0]
    return (
        not n.adjoint
        and not n.toeplitz
        and n.basis is None
        and a.ishape == n.spatial
        and len(a.ishape) in (2, 3)
    )


def layout(a, b, method):
    """Setup and iteration envelopes excluding operator and library scratch."""
    image = math.prod(a.ishape) * b.element_size()
    coils = math.prod(a._factors()[0].ishape) * b.element_size()
    # Full-map fallback can retain one autocorrelation per spatial corner.
    # Allow corner impulses and answers for all coils and full-size work
    # arrays for correlation, FFT, wrapping, probe, RHS and scalar spectrum.
    setup = (20 + 2 ** len(a.ishape)) * image + 2 * coils + b.nbytes
    panel = image + b.nbytes
    state = ls._state_sizes(image, panel)[method] + panel + 6 * image
    return setup, state


@torch.no_grad()
def attempt(a, b, policy, cap, method):
    if not eligible(a):
        return Attempt(None, "circulant requires scalar direct NUFFT or SENSE")
    if policy.minimal:
        return Attempt(None, "circulant skipped for memory optimization")
    if policy.iters < _precond._LEAST or math.prod(a.ishape) < _precond._SMALL:
        return Attempt(None, "circulant skipped for short solve or small image")
    # A thin sample grid can have a large null space invisible to the
    # directional probe. Leave this case to measured trials or a pin.
    if not policy.circulant and b.numel() < math.prod(a.ishape):
        return Attempt(None, "circulant needs calibration on undersampled systems")
    setup, state = layout(a, b, method)
    peak = max(setup, state)
    if peak > cap:
        return Attempt(None, f"circulant needs {peak} bytes", over_budget=True)
    if not _precond._direct_encoding(a, a.N):
        return Attempt(None, "circulant needs a verified direct pair")
    lam = policy.damp**2
    with _stream.reserve(b, math.prod(a.ishape) / b.numel()):
        rhs = a.H(b).contiguous()
        initial = float(torch.linalg.vector_norm(rhs, dtype=torch.complex128))
        if not 0 < initial < math.inf:
            return Attempt(
                None, "circulant needs a finite nonzero right side", setup, 1
            )
        # Rayleigh quotient on the current normal RHS, not a spectral bound.
        norm = float(torch.linalg.vector_norm(a(rhs), dtype=torch.complex128))
        top = (norm / initial) ** 2
        plan = _precond.cg_plan(
            a, rhs, lam=lam, iters=policy.iters, top=top, precond="auto"
        )
    if not plan.eligible:
        return Attempt(None, "circulant: " + plan.reason, setup, 1, forwards=1)
    made = plan.precond
    if made.coupled or made.layout is not None or made.spectrum.shape != a.ishape:
        return Attempt(None, "circulant needs a scalar spectrum", setup, 1, forwards=1)
    # Consume this one-shot spectrum. The floor affects the change of
    # coordinates alone. Preserve the actual shift in the augmented row.
    spectrum = made.spectrum.add_(lam).clamp_(min=made.floor * made.largest)
    lo, hi = torch.aminmax(spectrum)
    if not 0 < float(lo) <= float(hi) < math.inf:
        return Attempt(None, "unsafe circulant inverse", setup, 1, forwards=1)
    spread = float(hi) / float(lo)
    scale = spectrum.rsqrt_()
    if spread <= 2:
        return Attempt(
            None, "circulant shifted spread bounded by two", setup, 1, forwards=1
        )
    reason = (
        f"circulant scaling, directional ratio {top/lam:.4g}, "
        f"shifted spectral spread {spread:.4g}, {2**made.ndim} corner responses"
    )
    if policy.preview:
        from ._precision_solve import _Proposal

        return Attempt(_Proposal(method, reason), "", peak=peak)
    fourier = _precond._centred(a.ishape, made.ndim)
    return scaled(
        a, b, policy, method, rhs, scale, state, peak, reason, fourier=fourier, probes=1
    )
