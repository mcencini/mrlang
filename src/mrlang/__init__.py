"""mrlang: MR operators described in Python, run by precompiled fused kernels.

    import mrlang as mr

    C = mr.Multiply(maps, ishape=maps.shape[1:])      # image -> coil images
    F = mr.FFT(maps.shape, axes=(-2, -1), centered=True)
    M = mr.Multiply(mask, ishape=maps.shape)
    A = M @ F @ C

    y = A(x)          # one fused kernel, called on the tensors' memory
    g = A.H(y)        # the adjoint is derived, not written
    z = A.N(x)        # A^H A: three passes over the data and two FFTs
    print(A.N.plan()) # what will run, and whether it is fused

Operators are descriptions; nothing is computed until one is applied.
Kernels are compiled ahead of time, per operator *form* (which operators, of
which ranks, composed how) and for any sizes; the installed package contains
no compiler.  A composition whose form is not in the shipped catalog runs as
a sequence of the kernels of its factors, and its plan says so.
"""

from ._apply import MissingKernel
from ._compile import CompileError
from ._linop import FFT, Dwt, Grad, Linop, Mix, Multiply, Pad
from ._model import SignalModel, gauss_newton, varpro
from ._nufft import NUFFT
from ._priors import Wavelet, low_rank_threshold
from ._runtime import counters, cpu_level, jit_compile_count, threads_attached
from ._solvers import admm, cg, fista, max_eig, soft_threshold
from ._stream import memory, pin
from ._torchop import TorchOp

__all__ = [
    "Linop",
    "Multiply",
    "FFT",
    "Pad",
    "Grad",
    "Dwt",
    "Mix",
    "NUFFT",
    "cpu_level",
    "MissingKernel",
    "CompileError",
    "counters",
    "jit_compile_count",
    "threads_attached",
    "cg",
    "admm",
    "fista",
    "max_eig",
    "soft_threshold",
    "TorchOp",
    "Wavelet",
    "low_rank_threshold",
    "SignalModel",
    "gauss_newton",
    "varpro",
    "memory",
    "pin",
]
