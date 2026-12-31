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
from . import design, nets, priors, trains, uncertainty
from ._across import joint_series
from ._adam import adam
from ._adaptive_cg import adaptive_cg
from ._adaptive_stages import adaptive_echo_fit, adaptive_proximal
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
from ._cg_steps import cg_steps
from ._coils import CoilKernels, coil_kernels, kernels_to_maps
from ._compact_dictionary import CompactDictionary
from ._compass import compass
from ._compile import CompileError
from ._denoiser import Denoiser
from ._dictionary import Dictionary
from ._distributed import distribute
from ._echoes import InversionMultiEcho, MultiEcho, fat_signal
from ._encodings import DynamicNUFFT, FieldCorrected, Segmented, Sense
from ._epg import Train
from ._field_split import field_split
from ._files import series
from ._fixed_point import FixedPoint
from ._gauss_newton_steps import gauss_newton_steps
from ._gmres import gmres
from ._grappa import Grappa, SliceGrappa
from ._implicit_echo import implicit_echo_fit
from ._inr import INR
from ._jacobian_precision import jacobian_step, plan_jacobian
from ._joint import JointCoils, LookLocker, LookLockerT1, SmoothMaps, SmoothUnknown
from ._lbfgs import lbfgs
from ._least_squares import least_squares, lsmr, lsqr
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
from ._many_solve import solve_many
from ._mechanics import elastic_equilibrium
from ._misfit import Misfit
from ._model import IRGNMBlock, SignalModel, gauss_newton, irgnm
from ._nlop import NonlinearOperator, TorchFunction
from ._nufft import NUFFT
from ._operator_precision import plan_precision
from ._partial_fourier import RealImage
from ._pocs import POCSBlock, pocs
from ._poisson import PeriodicPoisson
from ._precision_policy import PrecisionPolicy
from ._precision_program import tune_precision
from ._precision_solve import LeastSquares, solve
from ._precond import Circulant, Voxelwise, cg_plan
from ._pridu import PRIDUBlock, pridu
from ._priors import Wavelet, low_rank_threshold
from ._pulse import play_pulse, spinors
from ._ramp import RampResampling
from ._refined_dictionary import RefinedDictionary
from ._rigid import JointPoses, RigidTransform, ShotSense
from ._root_response import calibration_response, fixed_point_response, ist_response
from ._runtime import (
    counters,
    cpu_level,
    fft_library,
    jit_compile_count,
    threads_attached,
)
from ._sampled import Sampled
from ._screened import ScreenedPoisson
from ._sense_storage import tune_sense_storage
from ._sequences import FSE, MRF, EPGSequence, SequenceModel
from ._shape import Convolve, Extract, Permute, Reshape, Roll
from ._signal_products import signal_derivatives
from ._smooth import nmapg
from ._solve_cost import SolveCosts
from ._solve_plan import plan_solve
from ._solvers import admm, cg, fista, max_eig, soft_threshold, solver_plan
from ._stencil import build_stencils, use_stencils
from ._stencil_operators import as_stencil
from ._stencil_plan import plan_stencil_steps
from ._stencil_stages import StencilStage, plan_stencil_stages
from ._stencil_steps import stencil_steps
from ._stream import memory, pin, release, reserve
from ._subspace_precision import tune_subspace
from ._tiled_mix import plan_tiled_mix
from ._torchop import TorchOp
from ._transition import PulseShape
from ._tune_adaptive import tune_adaptive_cg
from ._tune_dictionary import tune_dictionary
from ._tune_least_squares import load_least_squares_plan, tune_least_squares
from ._tune_solve import load_solve_plan, tune_solve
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
    "Dictionary",
    "CompactDictionary",
    "RefinedDictionary",
    "tune_dictionary",
    "Unrolled",
    "design",
    "trains",
    "uncertainty",
    "concatenate",
    "stack",
    "hstack",
    "block_diag",
    "block",
    "INR",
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
    "gmres",
    "adaptive_cg",
    "adaptive_echo_fit",
    "adaptive_proximal",
    "cg_plan",
    "field_split",
    "cg_steps",
    "elastic_equilibrium",
    "build_stencils",
    "use_stencils",
    "stencil_steps",
    "as_stencil",
    "plan_stencil_steps",
    "StencilStage",
    "plan_stencil_stages",
    "LeastSquares",
    "PeriodicPoisson",
    "ScreenedPoisson",
    "fixed_point_response",
    "calibration_response",
    "ist_response",
    "solve",
    "SolveCosts",
    "plan_solve",
    "solve_many",
    "least_squares",
    "tune_adaptive_cg",
    "tune_least_squares",
    "tune_solve",
    "tune_sense_storage",
    "plan_precision",
    "tune_precision",
    "PrecisionPolicy",
    "plan_tiled_mix",
    "tune_subspace",
    "plan_jacobian",
    "jacobian_step",
    "load_least_squares_plan",
    "load_solve_plan",
    "lsmr",
    "lsqr",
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
    "signal_derivatives",
    "LookLocker",
    "LookLockerT1",
    "MultiEcho",
    "InversionMultiEcho",
    "fat_signal",
    "JointCoils",
    "SmoothMaps",
    "SmoothUnknown",
    "gauss_newton",
    "gauss_newton_steps",
    "implicit_echo_fit",
    "irgnm",
    "lbfgs",
    "IRGNMBlock",
    "varpro",
    "memory",
    "pin",
    "release",
    "reserve",
]
