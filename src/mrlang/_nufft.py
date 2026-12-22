"""The non-uniform Fourier transform: FINUFFT on the CPU.

The transform itself is FINUFFT's code (the commit bartorch ships, with
bartorch's defaults: tolerance 1e-3 and an oversampled grid of 1.25), built
once per instruction level and linked into a module beside the kernels.  Its
normal operator does not grid at all: it is the Toeplitz form, one fused
compiled kernel (pad, FFT, multiply by a transfer function, inverse FFT,
crop), with the transfer function computed once from the trajectory.
"""

from __future__ import annotations

import ctypes
import math
import weakref
from typing import Sequence

import torch

from ._linop import FFT, Linop, Multiply, Pad
from ._runtime import nufft_library

TOLERANCE = 1e-3     # bartorch's default
UPSAMPLING = 1.25    # bartorch's default


class _Points:
    """The sample coordinates held by the runtime, with the FINUFFT plans
    made for them (one per direction and batch size, made on first use)."""

    def __init__(self, traj: torch.Tensor, spatial: tuple[int, ...], tolerance: float, upsampling: float):
        lib = nufft_library()
        ndim = len(spatial)
        k = traj.detach().reshape(-1, ndim).to("cpu", torch.float32)
        # Grid units (kx, ky[, kz]) to radians per pixel; x is the last image axis.
        sizes = tuple(reversed(spatial))
        comps = [(k[:, i] * (2 * math.pi / sizes[i])).contiguous() for i in range(ndim)]
        modes = (ctypes.c_int64 * 3)(*sizes, *([1] * (3 - ndim)))
        ptrs = [ctypes.c_void_p(c.data_ptr()) for c in comps] + [None] * (3 - ndim)
        self.count = k.shape[0]
        self.lib = lib
        self.handle = lib.mrlang_cpu_nufft_create(ndim, modes, self.count, *ptrs, tolerance, upsampling,
                                                  torch.get_num_threads())
        if not self.handle:
            raise RuntimeError(lib.mrlang_cpu_nufft_last_error().decode())
        weakref.finalize(self, lib.mrlang_cpu_nufft_destroy, ctypes.c_void_p(self.handle))

    def run(self, adjoint: bool, batch: int, image: torch.Tensor, samples: torch.Tensor) -> None:
        if self.lib.mrlang_cpu_nufft_apply(self.handle, int(adjoint), batch, image.data_ptr(), samples.data_ptr()):
            raise RuntimeError(self.lib.mrlang_cpu_nufft_last_error().decode())


class NUFFT(Linop):
    """Image to non-Cartesian k-space samples.

    ``y_j = 1/sqrt(voxels) * w_j * sum_r x[r] exp(-2 pi i k_j . r / N)`` with
    ``r`` centered, as BART's and bartorch's ``nufft``.

    Parameters
    ----------
    traj : tensor ``(*samples, ndim)``
        Trajectory in grid units (``kx, ky[, kz]``, each within ``-N/2 .. N/2``).
    image_shape : ``(*batch, [z,] y, x)``
        Leading batch axes (coils, frames) share the trajectory and are
        transformed together.
    weights : real or complex tensor broadcasting over ``samples``, optional
        Applied on the forward and conjugated on the adjoint.
    toeplitz : bool
        Apply ``A.N`` (and ``A.H @ A`` inside a product) without gridding.
    tolerance, upsampling : float
        FINUFFT's requested accuracy and oversampling of its fine grid.
    """

    _native = True

    def __init__(self, traj: torch.Tensor, image_shape: Sequence[int], weights: torch.Tensor | None = None,
                 toeplitz: bool = True, tolerance: float = TOLERANCE, upsampling: float = UPSAMPLING) -> None:
        ndim = traj.shape[-1]
        if ndim not in (1, 2, 3) or len(image_shape) < ndim:
            raise ValueError(f"a trajectory {tuple(traj.shape)} does not sample an image of shape {tuple(image_shape)}")
        self.traj = traj
        self.spatial = tuple(image_shape[-ndim:])
        self.batch = tuple(image_shape[:-ndim])
        self.samples = tuple(traj.shape[:-1])
        self.ishape = tuple(image_shape)
        self.oshape = (*self.batch, *self.samples)
        self.toeplitz = toeplitz
        self.tolerance, self.upsampling = tolerance, upsampling
        self.adjoint = False
        scale = 1.0 / math.sqrt(math.prod(self.spatial))
        if weights is None:
            self.weights = None
            self._scale = scale
        else:
            self.weights = (torch.broadcast_to(weights, self.samples).to(torch.complex64) * scale).contiguous()
            self._scale = None
        self._points = _Points(traj, self.spatial, tolerance, upsampling)

    @property
    def H(self) -> Linop:
        if "_H" not in self.__dict__:
            other = object.__new__(NUFFT)
            other.__dict__.update({k: v for k, v in self.__dict__.items() if k not in ("_N", "_plans")})
            other.adjoint = not self.adjoint
            other.ishape, other.oshape = self.oshape, self.ishape
            other._H = self
            self._H = other
        return self._H

    @property
    def N(self) -> Linop:
        if "_N" not in self.__dict__:
            if self.adjoint or not self.toeplitz:
                self._N = self.H @ self
            else:
                self._N = self._toeplitz()
        return self._N

    def _toeplitz(self) -> Linop:
        """A^H A as a convolution with the point-spread function, on a grid
        of twice the size: no gridding and no samples at run time."""
        ndim = len(self.spatial)
        big = tuple(2 * n for n in self.spatial)
        # The point-spread function, once, at a tighter tolerance than the
        # transform itself: its error would otherwise repeat every iteration.
        psf_points = _Points(self.traj * 2.0, big, min(self.tolerance, 1e-6), 2.0)
        if self.weights is None:
            energy = torch.full((self._points.count,), self._scale ** 2, dtype=torch.complex64)
        else:
            energy = (self.weights.cpu().abs() ** 2).to(torch.complex64).reshape(-1).contiguous()
        psf = torch.empty(big, dtype=torch.complex64)
        psf_points.run(True, 1, psf, energy)
        axes = tuple(range(ndim))
        transfer = torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(psf, dim=axes), dim=axes), dim=axes)
        transfer = transfer.to(self.traj.device)
        full = (*self.batch, *big)
        P = Pad(self.ishape, full)
        F = FFT(full, axes=tuple(range(len(self.batch), len(full))), centered=True)
        return P.H @ F.H @ Multiply(transfer, ishape=full) @ F @ P

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu":
            raise NotImplementedError(
                "the non-uniform FFT runs on the CPU only so far (cuFINUFFT is not built in yet); "
                "its normal operator A.N runs on CUDA")
        batch = math.prod(self.batch)
        out = torch.empty(self.oshape, dtype=torch.complex64)
        if self.adjoint:
            if self.weights is not None:
                x = x * self.weights.conj()
            elif not x.is_contiguous():
                x = x.contiguous()
            self._points.run(True, batch, out, x)
            if self.weights is None:
                out.mul_(self._scale)
        else:
            self._points.run(False, batch, x, out)
            out.mul_(self.weights if self.weights is not None else self._scale)
        return out

    def __repr__(self) -> str:
        name = "NUFFT.H" if self.adjoint else "NUFFT"
        return f"{name}({tuple(self.ishape)} -> {tuple(self.oshape)})"
