"""Readouts sampled on the gradient's ramps, as a linear operator.

``ramp_matrix`` is bartorch's ``epi_ramp_operator``
(src/bartorch/tools/_correct/_epi.py) and ``RampResampling`` its operator
(src/bartorch/linop/_ramp.py).  Different here: the matrix is real but for a
phase per sample and per target, so it is kept and applied as a real one.  That
product is compiled, with the phases in it (LowerMatrix.cpp), and is half the work where
the readouts are symmetric.  On a card small matrices are a library's product.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from . import _runtime
from ._autograd import no_gradient
from ._linop import _DERIVED, Diagonal, LinearOperator, Mix

__all__ = ["RampResampling", "ramp_matrix"]

#: Readouts taken at a time on the host, which bounds the working memory.
#: 7776 readouts of 992 samples onto 496, 4 cores: 36 ms from 256 on, 56 ms for
#: 128, and 59 ms with the complex matrix.
LINES_AT_ONCE = 512

#: And where the acquired ones have to be gathered first, which is a copy: as fast,
#: with 2 MiB less at 12 coils of 240 lines of 480 samples.
GATHERED = 128

#: Entries of the matrix from which a card runs the compiled product, by tiles in shared
#: memory (`tiles` in LowerMatrix.cpp), and the readouts that fill its blocks.
TILES_FROM, TILES_LINES = 40000, 32

#: Without that kernel, entries from which the real one is the faster, although parts
#: have to be taken apart and put together.  4 cores, 4000 readouts, real against
#: complex: 272 x 136 3.2 and 2.2 ms, 992 x 496 21 and 30 ms.  A40, twelve coils
#: at EPI sizes: 272 x 136 0.23 and 0.09 ms (13 and 9 MiB added), 620 x 310 2.1 and
#: 1.7 ms (85 and 65), 992 x 496 3.4 and 3.9 ms (96 and 124).
REAL_FROM = {"cpu": 1 << 17, "cuda": 1 << 18}


def _delayed(k: torch.Tensor, samples: float) -> torch.Tensor:
    """The trajectory at ``i - samples``, linear between its points."""
    if samples == 0.0:
        return k
    index = torch.arange(k.shape[0], dtype=k.dtype, device=k.device) - samples
    below = torch.clamp(torch.floor(index), 0, k.shape[0] - 2).to(torch.long)
    return k[below] + (k[below + 1] - k[below]) * (index - below)


def _tensor(positions) -> torch.Tensor:
    """As it is; ``as_tensor`` would take it to PyTorch's default device."""
    if isinstance(positions, torch.Tensor):
        return positions
    return torch.as_tensor(positions, device="cpu")


def ramp_matrix(
    sample_positions: torch.Tensor,
    target_positions: torch.Tensor,
    support: int,
    *,
    delay: float = 0.0,
    regularization: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(W, left, right)`` for the matrix ``left[:, None] * W * right.conj()``
    of :class:`RampResampling`: ``W`` real, ``(targets, samples)``, and a phase
    per target and per sample, all in double precision on the host.

    For an even ``support`` the pixels ``-S/2 .. S/2 - 1`` lie half a pixel off
    a symmetric set; that is a phase of ``pi k`` at the position ``k``.  On a
    symmetric set the matrix equals its conjugate, wherever the samples are.
    """
    taken, wanted = (
        _tensor(p).detach().cpu().reshape(-1).to(torch.float64)
        for p in (sample_positions, target_positions)
    )
    support = int(support)
    if taken.shape[0] < 2 or wanted.shape[0] < 2:
        raise ValueError("both position sets must describe a readout")
    if support < 1:
        raise ValueError(f"support must be positive, got {support}")
    taken = _delayed(taken, float(delay))
    grid = torch.arange(support, dtype=torch.float64, device="cpu") - (support - 1) / 2

    def seen(k):
        angle = -2 * math.pi * torch.outer(k, grid)
        return torch.polar(torch.ones_like(angle), angle)

    E = seen(taken)
    ridge = regularization * taken.shape[0]
    normal = E.mH @ E + ridge * torch.eye(support, dtype=E.dtype, device=E.device)
    W = (seen(wanted) @ torch.linalg.solve(normal, E.mH)).real
    offset = 0.5 * (1 - support % 2)
    left, right = (
        torch.polar(torch.ones_like(k), 2 * math.pi * offset * k)
        for k in (wanted, taken)
    )
    return W, left, right


def mirrored(W: torch.Tensor) -> int:
    """How the real matrix ``W`` is its own mirror image, as ``Mix`` takes it, or 0.
    Readouts sampled symmetrically about the middle of k-space make it one,
    whatever the gradient's shape: ``W(-k, -s) = W(k, s)`` for positions ``k`` and
    ``s``.  An even grid reaches -1/2 and not 1/2, so its first place is alone."""
    near = 1e-7 * float(W.abs().max())  # no more than float32 keeps
    turned = W.flip(0, 1)
    for rows, columns in ((0, 0), (1, 0), (0, 1), (1, 1)):
        if min(W.shape[0] - rows, W.shape[1] - columns) < 1:
            continue
        image = turned[: len(W) - rows, : W.shape[1] - columns]
        if float((W[rows:, columns:] - image).abs().max()) <= near:
            return 1 + 2 * rows + 4 * columns
    return 0


class RampResampling(LinearOperator):
    """Resample readouts from where they were taken to other positions.

    An echo-planar readout is sampled while its gradient ramps up and down, so
    its samples are not evenly spaced.  This maps them, along the last axis, to
    ``target_positions``: ``E_t (E_s^H E_s + r n)^-1 E_s^H`` for the Fourier
    transform ``E`` of an object ``support`` pixels wide, ``n`` samples and the
    ``regularization`` ``r``.

    Parameters
    ----------
    sample_positions : tensor ``(samples,)``
        Where each sample was taken, in cycles per pixel of the image, within
        -1/2 and 1/2.
    target_positions : tensor ``(targets,)``
        Where they are wanted: ``(torch.arange(n) - n // 2) / n`` is the grid of
        a centred ``FFT`` of ``n`` points.
    support : int
        Pixels the object spans along the readout: the image's size.
    shape : tuple, optional
        The data's shape, ``(.., samples)``; one readout by default.
    delay : float
        Delay of the gradient in samples: sample ``i`` was taken where the
        trajectory is at ``i - delay``.
    regularization : float
        Relative to the number of samples.

    It prepares data for a Cartesian encoding.  With the two sets of positions
    exchanged it is the other way round, the samples a Cartesian k-space ``(..,
    n)`` has on the ramps, and so the last step of an encoding of the samples as
    they were measured::

        grid = (torch.arange(n) - n // 2) / n
        R = mr.RampResampling(taken, grid, n, y.shape)
        x = mr.cg(A.N, A.H(R(y)))                 # resampled first

        S = mr.RampResampling(grid, taken, n, A.oshape, regularization=0)
        E = S @ A
        x = mr.cg(E.N, E.H(y))                    # least squares on the samples

    It is a step of its own beside the compiled kernels, a product with one
    matrix, and splits along the coils with them.
    """

    _native = True
    _into = True

    @property
    def toeplitz(self) -> bool:
        """Whether ``A^H A`` in a product is one matrix: where that costs no more
        than the two."""
        targets, samples = self._matrix.shape
        return not self.adjoint and samples <= 2 * targets

    def __init__(
        self,
        sample_positions: torch.Tensor,
        target_positions: torch.Tensor,
        support: int,
        shape: Sequence[int] | None = None,
        *,
        delay: float = 0.0,
        regularization: float = 1e-6,
    ) -> None:
        no_gradient(
            "Ramp resampling",
            sample_positions=sample_positions,
            target_positions=target_positions,
        )
        W, left, right = ramp_matrix(
            sample_positions,
            target_positions,
            support,
            delay=delay,
            regularization=regularization,
        )
        shape = (W.shape[1],) if shape is None else tuple(int(n) for n in shape)
        if not shape or shape[-1] != W.shape[1]:
            raise ValueError(
                f"{W.shape[1]} sample positions do not go with data of shape {shape}"
            )
        device = _tensor(sample_positions).device
        phases = [left, right] if int(support) % 2 == 0 else []
        phases = [p.to(device, torch.complex64) for p in phases] or [None, None]
        self._set(shape, W.to(device, torch.float32), *phases)

    def _set(self, shape, W, left, right) -> None:
        self._matrix, self._left, self._right = W, left, right
        self._mirrored = mirrored(W)
        self.ishape, self.oshape = shape, (*shape[:-1], W.shape[0])
        self.adjoint = False
        self._complex = None
        self._compiled = {}
        self._lines = None

    @property
    def matrix(self) -> torch.Tensor:
        """The matrix as it is applied, ``(outputs, inputs)``, complex."""
        W = self._matrix.to(torch.complex64)
        if self._left is not None:
            W = self._left[:, None] * W * self._right.conj()
        return W.mH.resolve_conj() if self.adjoint else W

    def _reversed(self) -> LinearOperator:
        new = self._turned()
        new._complex = None  # transposed, for this direction
        new._compiled = {}
        return new

    def _split(self, present: bool):
        if not present or len(self.ishape) < 2:
            return None

        def build(n, take):
            other = object.__new__(RampResampling)
            other.__dict__.update(
                {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
            )
            other.ishape = (n, *self.ishape[1:])
            other.oshape = (n, *self.oshape[1:])
            return other

        return True, build

    def _normal(self) -> LinearOperator:
        if not self.toeplitz:
            return self._squared()
        new = object.__new__(RampResampling)
        W = self._matrix.to(torch.float64)
        new._set(self.ishape, (W.mT @ W).float(), self._right, self._right)
        return new

    def _on_lines(self, used: torch.Tensor) -> RampResampling:
        """The same step where only the lines ``used`` are read behind it, or
        hold samples in front: the others are left at zero.  ``used`` has the
        axes between the first, which slabs cut, and the readout."""
        new = object.__new__(RampResampling)
        new.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        new._lines = used.flatten().nonzero().flatten()
        return new

    def _on_shape(self, shape: tuple[int, ...]) -> RampResampling:
        """The same step on data of another shape, which ends in as many samples."""
        new = object.__new__(RampResampling)
        new.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        new.ishape = shape
        new.oshape = (*shape[:-1], self.oshape[-1])
        return new

    def _at_once(self, device: torch.device) -> int:
        """Readouts taken at a time: on a card 64 MiB of them."""
        if device.type == "cpu":
            return LINES_AT_ONCE
        return max(1, (64 << 20) // (8 * max(self._matrix.shape)))

    def _parts(self, device: torch.device):
        """The real matrix, transposed as ``x @ M`` takes it, and the phases of
        the inputs and of the outputs.  They stay on the device of the data."""
        if self._matrix.device != device:
            on = (self._matrix, self._left, self._right)
            on = (None if t is None else t.to(device) for t in on)
            self._matrix, self._left, self._right = on
        W, left, right = self._matrix, self._left, self._right
        return (W, left, right) if self.adjoint else (W.T, right, left)

    def _apply_native(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self._lines is not None:
            return self._some_lines(x, out)
        if out is None:
            out = torch.empty(self.oshape, dtype=x.dtype, device=x.device)
        self._resample(x.reshape(-1, self.ishape[-1]), out.view(-1, self.oshape[-1]))
        return out

    def _some_lines(self, x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
        """The lines that count, gathered a few at a time."""
        if out is None:  # on the host, zeros nobody wrote take no memory
            out = torch.zeros(self.oshape, dtype=x.dtype, device=x.device)
        else:
            out.zero_()
        every = math.prod(self.ishape[1:-1])
        first = torch.arange(self.ishape[0], device=self._lines.device)
        first = first[:, None] * every
        at = (first + self._lines).flatten().to(x.device)
        lines = x.reshape(-1, self.ishape[-1])
        into = out.view(-1, self.oshape[-1])
        some = GATHERED if x.device.type == "cpu" else self._at_once(x.device)
        room = into.new_empty(min(some, len(at)), into.shape[1])
        for rows in at.split(some):
            y = room[: len(rows)]
            self._resample(lines[rows], y)
            into[rows] = y
        return out

    def _kernel(self, lines: torch.Tensor) -> LinearOperator | None:
        """The phases and the matrix as one compiled product for so many
        readouts, where it is installed."""
        if lines.dtype != torch.complex64:
            return None
        n, how = lines.shape[0], self._mirrored
        if lines.device.type != "cpu" and (
            self._matrix.numel() < TILES_FROM or n < TILES_LINES
        ):
            return None
        if self.adjoint:  # rows and columns change places
            how = how & 1 | (how & 2) << 1 | (how & 4) >> 1
        if n not in self._compiled:
            M, before, after = self._parts(lines.device)
            W = M.T.contiguous()
            for some in dict.fromkeys((how, 0)):  # else as any other matrix
                made = Mix(W, tuple(lines.shape), axis=1, mirrored=some)
                if before is not None:
                    made = Diagonal(after, made.oshape) @ made
                    made = made @ Diagonal(before.conj().resolve_conj(), made.ishape)
                there = _runtime.jit_enabled()
                there = there or _runtime.has_kernel(made, lines.device)[0]
                if there:
                    break
            if len(self._compiled) > 2:  # a block, its rest and the whole
                self._compiled.clear()
            self._compiled[n] = made if there else None
        return self._compiled[n]

    def _resample(self, lines: torch.Tensor, into: torch.Tensor) -> None:
        made = self._kernel(lines)
        if made is not None:
            from ._apply import _run

            y = _run(made, lines, into)
            if y is not into:
                into.copy_(y)
            return
        if self._matrix.numel() < REAL_FROM.get(lines.device.type, 1 << 18):
            if self._complex is None or self._complex.device != lines.device:
                self._complex = self.matrix.to(lines.device).T.contiguous()
            torch.matmul(lines, self._complex, out=into)
            return
        M, before, after = self._parts(lines.device)
        some = self._at_once(lines.device)
        for y, v in zip(into.split(some), lines.split(some), strict=True):
            if before is not None:
                v = v * before.conj()
            # Real and imaginary parts are readouts of their own.
            v = torch.view_as_real(v).transpose(1, 2).reshape(-1, M.shape[0]) @ M
            torch.view_as_real(y).copy_(v.view(len(y), 2, -1).transpose(1, 2))
            if after is not None:
                y.mul_(after)

    @property
    def _label(self) -> str:
        some = "" if self._lines is None else ", on the lines that were acquired"
        return "one matrix along the readout" + some

    def _name(self) -> str:
        return f"RampResampling{'.H' if self.adjoint else ''}"
