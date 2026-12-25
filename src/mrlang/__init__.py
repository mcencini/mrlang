"""mrlang: MR operators described in Python, run by precompiled fused kernels.

    import mrlang as mr

    C = mr.Coils(maps, maps.shape[1:])      # image -> coil images
    F = mr.FFT(maps.shape, axes=(-2, -1), centred=True)
    M = mr.Sampling(mask, maps.shape)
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

from . import _wisdom as wisdom
from . import design, nets, priors, trains
from ._across import joint_series
from ._adam import adam
from ._algebra import (
    Identity,
    Zero,
    block,
    block_diag,
    concatenate,
    hstack,
    stack,
)
from ._apply import MissingKernel
from ._batch import Batch
from ._blocks import ADMMBlock, FISTABlock, ISTBlock, LinearSolve, ProximalBlock
from ._coils import CoilKernels, coil_kernels, kernels_to_maps
from ._compass import compass
from ._compile import CompileError
from ._denoiser import Denoiser
from ._distributed import distribute
from ._echoes import InversionMultiEcho, MultiEcho, fat_signal
from ._encodings import DynamicNUFFT, FieldCorrected, Segmented, Sense
from ._epg import Train
from ._files import series
from ._fixed_point import FixedPoint
from ._grappa import Grappa, SliceGrappa
from ._joint import JointCoils, LookLocker, LookLockerT1, SmoothMaps, SmoothUnknown
from ._lbfgs import lbfgs
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    Dwt,
    Gradient,
    Joint,
    LinearOperator,
    Mix,
    Multiply,
    RealPart,
    Resize,
    Sampling,
)
from ._misfit import Misfit
from ._model import IRGNMBlock, SignalModel, gauss_newton, irgnm
from ._nlop import NonlinearOperator, TorchFunction
from ._nufft import NUFFT
from ._partial_fourier import RealImage
from ._pocs import POCSBlock, pocs
from ._precond import Circulant, Voxelwise
from ._pridu import PRIDUBlock, pridu
from ._priors import Wavelet, low_rank_threshold
from ._pulse import play_pulse, spinors
from ._ramp import RampResampling
from ._rigid import JointPoses, RigidTransform, ShotSense
from ._runtime import (
    counters,
    cpu_level,
    fft_library,
    jit_compile_count,
    threads_attached,
)
from ._sampled import Sampled
from ._sequences import FSE, MRF, EPGSequence, SequenceModel
from ._shape import Convolve, Extract, Permute, Reshape, Roll
from ._smooth import nmapg
from ._solvers import admm, cg, fista, max_eig, soft_threshold, solver_plan
from ._stream import memory, pin, release, reserve
from ._torchop import TorchOp
from ._transition import PulseShape
from ._unfold import SenseUnfolding
from ._unrolled import Unrolled
from ._varpro import varpro
from ._wave import Wave, wave_psf

__all__ = [
    "LinearOperator",
    "Batch",
    "series",
    "joint_series",
    "Sampled",
    "DynamicNUFFT",
    "Segmented",
    "ShotSense",
    "JointPoses",
    "RigidTransform",
    "Voxelwise",
    "Wave",
    "wave_psf",
    "wisdom",
    "Sense",
    "Grappa",
    "SenseUnfolding",
    "SliceGrappa",
    "FieldCorrected",
    "Circulant",
    "distribute",
    "priors",
    "nets",
    "Denoiser",
    "Unrolled",
    "design",
    "trains",
    "concatenate",
    "stack",
    "hstack",
    "block_diag",
    "block",
    "Identity",
    "Zero",
    "Diagonal",
    "Sampling",
    "CoilKernels",
    "Coils",
    "coil_kernels",
    "kernels_to_maps",
    "Multiply",
    "FFT",
    "Resize",
    "Gradient",
    "Convolve",
    "Permute",
    "Reshape",
    "Roll",
    "Extract",
    "Dwt",
    "Mix",
    "Joint",
    "NUFFT",
    "cpu_level",
    "fft_library",
    "Misfit",
    "MissingKernel",
    "CompileError",
    "counters",
    "jit_compile_count",
    "threads_attached",
    "cg",
    "admm",
    "adam",
    "compass",
    "fista",
    "nmapg",
    "ProximalBlock",
    "LinearSolve",
    "ISTBlock",
    "FISTABlock",
    "ADMMBlock",
    "PRIDUBlock",
    "pridu",
    "FixedPoint",
    "max_eig",
    "solver_plan",
    "soft_threshold",
    "TorchOp",
    "Wavelet",
    "low_rank_threshold",
    "RealPart",
    "RealImage",
    "RampResampling",
    "POCSBlock",
    "pocs",
    "NonlinearOperator",
    "TorchFunction",
    "Train",
    "EPGSequence",
    "PulseShape",
    "spinors",
    "play_pulse",
    "SequenceModel",
    "FSE",
    "MRF",
    "SignalModel",
    "LookLocker",
    "LookLockerT1",
    "MultiEcho",
    "InversionMultiEcho",
    "fat_signal",
    "JointCoils",
    "SmoothMaps",
    "SmoothUnknown",
    "gauss_newton",
    "irgnm",
    "lbfgs",
    "IRGNMBlock",
    "varpro",
    "memory",
    "pin",
    "release",
    "reserve",
]

# Names from before the operators took bartorch's; remove once no branch uses them.
_RENAMED = {"Linop": "LinearOperator", "Grad": "Gradient"}


def __getattr__(name: str):
    if name in _RENAMED or name == "Pad":
        import warnings

        from ._linop import Pad

        new = _RENAMED.get(name, "Resize")
        warnings.warn(
            f"mrlang.{name} is now mrlang.{new}"
            + (" (output shape first)" if name == "Pad" else ""),
            DeprecationWarning,
            stacklevel=2,
        )
        return Pad if name == "Pad" else globals()[new]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
