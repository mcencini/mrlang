"""An image, or the coefficients of a subspace, as a small neural network of the place:
an implicit neural representation.

The network is Mueller et al.'s, "Instant neural graphics primitives with a
multiresolution hash encoding" (ACM TOG 2022): features on grids from coarse to fine,
the fine ones hashed into tables, interpolated at a voxel, and a few dense layers.  Its
image and its gradient are one kernel each (runtime/inr.h), which makes the network's
activations again for the gradient and keeps none, so a reconstruction holds the
unknowns and images, whatever the width.
"""

from __future__ import annotations

import ctypes
import itertools
import math
from collections.abc import Sequence

import torch

from ._linop import LinearOperator
from ._nlop import NonlinearOperator

LEVELS, TOGETHER, WIDEST = 16, 8, 128  # runtime/inr.h, runtime/cpu/inr.cpp


class _Problem(ctypes.Structure):
    """See ``Problem`` in runtime/inr.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("theta", "grad", "x")],
        ("shape", ctypes.c_int64 * 3),
        *[(n, ctypes.c_int64) for n in ("channels", "levels", "features")],
        *[(n, ctypes.c_int64) for n in ("width", "layers", "slots")],
        ("grid", ctypes.c_int64 * 3 * LEVELS),
    ]


class INR(NonlinearOperator):
    """An image made by a small network from features interpolated at each voxel::

        G = mr.INR((192, 192, 192))
        theta = mr.adam(mr.Misfit(A @ G, y), G.start(), step=1e-2, iters=500)
        x = G(theta)

    The unknowns ``theta`` are one real vector: the features of all levels, then of
    each layer the weights and biases.

    Parameters
    ----------
    shape : of the image, two or three axes
    channels : int
        Complex images it makes, on an axis in front: the coefficients of a subspace.
        One has no axis.
    levels, features : int
        Grids, and numbers at each of their nodes.
    coarsest, finest : int
        Cells of the first and the last grid along the longest axis, the others in
        geometric steps between.  ``finest`` is one cell for a voxel if not given.
    table : int
        Nodes of a level at most, a power of two.  A level that has more is hashed.
    width, layers : int
        Units of a hidden layer, and how many there are.  They end in ``max(., 0)``.
    scale : float
        What the network's values are multiplied by, about the size of the image: the
        unknowns are then of the size that a step of 1e-2 suits.
    """

    def __init__(
        self,
        shape: Sequence[int],
        channels: int = 1,
        *,
        levels: int = 8,
        features: int = 2,
        coarsest: int = 4,
        finest: int | None = None,
        table: int = 2**17,
        width: int = 32,
        layers: int = 2,
        scale: float = 1.0,
    ) -> None:
        shape = tuple(map(int, shape))
        finest = max(shape) if finest is None else int(finest)
        if len(shape) not in (2, 3) or min(shape) < 1:
            raise ValueError(f"an image of two or three axes, not {shape}")
        if not 1 <= levels <= LEVELS or not 1 <= features <= TOGETHER:
            raise ValueError(f"up to {LEVELS} levels of up to {TOGETHER} features")
        if table < TOGETHER or table & (table - 1):
            raise ValueError(f"the table has a power of two of nodes, not {table}")
        if max(width, levels * features, 2 * channels) > WIDEST:
            raise ValueError(f"no layer may have more than {WIDEST} units")
        if min(width, channels, coarsest) < 1 or layers < 0 or finest < coarsest:
            raise ValueError("sizes must be positive, and the finest grid the last")
        if finest > max(shape):
            raise ValueError("no grid may be finer than the voxels")
        self.shape, self.channels, self.scale = shape, int(channels), float(scale)
        spatial = (1,) * (3 - len(shape)) + shape
        ratio = (finest / coarsest) ** (1 / max(levels - 1, 1))
        #: Cells of each level along each axis.
        self.grids = [
            tuple(max(1, round(coarsest * ratio**k * n / max(shape))) for n in spatial)
            for k in range(levels)
        ]
        self._sizes = {
            "shape": (ctypes.c_int64 * 3)(*spatial),
            "channels": self.channels,
            "levels": levels,
            "features": features,
            "width": width,
            "layers": layers,
            "slots": table // TOGETHER,
            "grid": (ctypes.c_int64 * 3 * LEVELS)(*self.grids),
        }
        given = ctypes.byref(_Problem(**self._sizes))
        self.ishape = (_library("cpu").mrlang_cpu_inr_size(given),)
        self.oshape = shape if channels == 1 else (self.channels, *shape)

    def layers(self) -> list[tuple[int, int, int]]:
        """Of each layer where its weights begin in ``theta``, and their shape, inputs
        first; its biases follow."""
        s = self._sizes
        sizes = [s["levels"] * s["features"], *[s["width"]] * s["layers"]]
        sizes.append(2 * self.channels)
        many = [(a + 1) * b for a, b in itertools.pairwise(sizes)]
        at = self.ishape[0] - sum(many)
        out = []
        for n, (a, b) in zip(many, itertools.pairwise(sizes), strict=True):
            out.append((at, a, b))
            at += n
        return out

    def start(self, seed: int = 0, device="cpu") -> torch.Tensor:
        """Unknowns to begin with: features close to zero, as in the paper, and
        PyTorch's way with a ``Linear``: weights uniform within 1 / sqrt(inputs)."""
        g = torch.Generator().manual_seed(seed)
        theta = torch.empty(self.ishape).uniform_(-1e-4, 1e-4, generator=g)
        for at, a, b in self.layers():
            within = 1 / math.sqrt(a)
            theta[at : at + (a + 1) * b].uniform_(-within, within, generator=g)
        return theta.to(device)

    def _run(self, theta: torch.Tensor, x: torch.Tensor, grad=None) -> None:
        kind = theta.device.type
        lib = _library(kind)
        problem = _Problem(
            theta.data_ptr(), None if grad is None else grad.data_ptr(), x.data_ptr(),
            **self._sizes,
        )  # fmt: skip
        given = [ctypes.byref(problem)]
        if kind == "cuda":
            given.append(torch.cuda.current_stream(theta.device).cuda_stream)
        failed = getattr(lib, f"mrlang_{kind}_inr")(*given)
        if failed == 2:
            raise ValueError(
                "on a card a network has one or two hidden layers of 32 units, up to "
                "32 inputs (levels x features) and up to 4 channels"
            )
        if failed:
            raise MemoryError(f"no memory for the network's nodes on {theta.device}")

    def _evaluate(self, theta: torch.Tensor) -> torch.Tensor:
        theta = _real(theta)
        x = torch.empty(self.oshape, dtype=torch.complex64, device=theta.device)
        self._run(theta, x)
        return x if self.scale == 1 else x.mul_(self.scale)

    def linearize(self, theta: torch.Tensor) -> LinearOperator:
        return _Slope(self, _real(theta).clone())

    def _relinearize(self, theta: torch.Tensor, _):
        # A step takes the derivative before it moves the unknowns.
        theta = _real(theta)
        return self._evaluate(theta), _Slope(self, theta)

    def _describe(self, device: str) -> list[str]:
        s = self._sizes
        nodes = self.layers()[0][0] // s["features"]
        dense = " x ".join(str(b) for _, _, b in self.layers())
        return [
            f"network of the place: {s['levels']} grids of {self.grids[0]} to "
            f"{self.grids[-1]} cells, {nodes} nodes x {s['features']}, layers {dense}, "
            "nothing kept for the gradient"
        ]


class _Slope(LinearOperator):
    """The derivative of an ``INR`` at ``theta``.  Only its adjoint exists: it is what
    gradient descent takes."""

    _native = True
    _label = "network of the place, gradient"

    def __init__(self, inr: INR, theta: torch.Tensor, adjoint: bool = False) -> None:
        self.inr, self.theta, self.adjoint = inr, theta, adjoint
        shapes = inr.ishape, inr.oshape
        self.ishape, self.oshape = shapes[::-1] if adjoint else shapes

    def _reversed(self) -> LinearOperator:
        return _Slope(self.inr, self.theta, not self.adjoint)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        if not self.adjoint:
            raise NotImplementedError(
                "the derivative of an INR along its unknowns: use mr.adam or mr.lbfgs, "
                "which need J.H only"
            )
        grad = torch.zeros_like(self.theta)
        x = x.resolve_conj().to(torch.complex64).contiguous()
        self.inr._run(self.theta, x, grad)
        return grad if self.inr.scale == 1 else grad.mul_(self.inr.scale)


def _real(theta: torch.Tensor) -> torch.Tensor:
    if theta.dtype != torch.float32:
        raise TypeError(f"the unknowns of an INR are float32, not {theta.dtype}")
    return theta.detach().contiguous()


def _library(kind: str):
    from ._runtime import card_hint, inr_library

    lib = inr_library(kind)
    if lib is None:
        raise RuntimeError(
            f"mrlang's INR library for {kind} is missing{card_hint(kind)} "
            "(in a source checkout, run tools/build_modules.py)"
        )
    return lib
