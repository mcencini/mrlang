# mrlang Python frontend (work in progress)

```python
import mrlang as mr

A = mr.Sense(maps, mask=mask)       # Sampling @ FFT @ Coils

y = A(x); g = A.H(y); z = A.N(x)    # differentiable PyTorch calls
x = mr.fista(A.N, A.H(y), mr.priors.Wavelet((-2, -1), 2e-3))
print(A.N.plan("cuda"))             # what runs, fused or not
```

`mr.Sense` returns the product of elementary operators, which can also be
written out:

```python
C = mr.Coils(maps, maps.shape[1:])       # image -> coil images
F = mr.FFT(maps.shape, axes=(-2, -1))    # centred by default
P = mr.Sampling(mask, maps.shape)
A = P @ F @ C
```

Operators have bartorch's names and argument order.  `mr.Sense` also takes a
trajectory (`traj=`, `weights=`) and a temporal basis (`basis=`, laid out
`(coefficients, frames)`), Cartesian or not. With a basis the unknowns are
coefficient images and `A.N` is one fused kernel that never forms a frame.

## Updating maps between reconstructions

Create mutable weights outside `torch.inference_mode()`. This applies to
coil maps, masks and bases. You can still build and run operators inside
inference mode. A tensor created there has no version counter, so a change
can leave a cached normal using old weights even if you ask for `A.N` again.
If you changed such a tensor, rebuild the operator and its normals.

When the data source already produces inference tensors, make one ordinary
copy before constructing the operator. Update that copy between runs.

```python
with torch.inference_mode():
    with torch.inference_mode(False):
        maps = initial_maps.clone()
    A = mr.Sense(maps)
    normal = A.N
    first = normal(x)
    maps.copy_(next_maps)
    second = normal(x)
```

A nested `torch.no_grad()` alone leaves inference mode enabled. Keep the
original inputs available for rebuilding derived weights after a write.

## Priors

A prior carries its weight and, if it has one, its transform. `mr.fista`
takes one that acts on the image; `mr.admm` takes one or several of any kind.

| prior | `g` |
| --- | --- |
| `L1(weight, joint_axes)` | `weight * sum abs(x)` |
| `L2(weight)` | `weight / 2 * norm(x)^2` |
| `Wavelet(axes, weight, ...)` | L1 of the wavelet coefficients |
| `TotalVariation(axes, weight, ...)` | L1 of the gradient magnitude |
| `LocallyLowRank(axes, weight, ...)` | singular values of image blocks, weight scaled by block size as in BART; shifted, overlapping, or with a window as in riesling |
| `LocallySparse(axes, weight, joint_axes, ...)` | cosine transform of image blocks, coefficients shrunk together along coils or echoes: CLEAR's second penalty |
| `SimilarPatches(axes, weight, joint_axes, ...)` | singular values of groups of similar patches, over the patches and over the contrasts or shots: PROST and HD-PROST (docs/design/similar-patches.md) |
| `Average(prior, prior, ...)` | several priors as one, for solvers that take one: the mean of their proximal steps, as in CLEAR; close to their sum, which `mr.admm` takes as a list |
| `NonNegative()` | real and imaginary parts at least zero |
| `InDictionary(dictionary, axis)` | every voxel an atom of a dictionary times a number, as in CoverBLIP; not convex |
| `ImplicitPrior(denoiser, sigma)` | a denoiser as the proximal step |

`L1` and `TotalVariation` take `where=`, factors of the weight from 0 to 1 for each
voxel, so that known edges stay: `mr.tools.smooth_where(anatomy, axes)` finds
them. `mr.tools.reweighted(solve, A, y)` runs any solve again with less weight
for samples that did not fit, or for whole shots.

Anything with `prox(v, step)` and `transform(shape)` is a prior, and `fista`
still takes a plain function `prox(v, step)`.

## Real images

`mr.RealImage(phase, shape)` in front of an encoding makes its unknown a real image, `phase`
None for one that is real as it stands. Where the encoding is made of filters in k-space and
real weights, `cg` and `admm` then keep half of each spectrum and no complex image:

    F = mr.FFT(shape, (0, 1, 2))
    A = mr.Diagonal(mask) @ F.H @ mr.Diagonal(dipole) @ F @ mr.RealImage(None, shape)
    chi = mr.admm(A.N, A.H(field), mr.priors.TotalVariation((0, 1, 2), 1e-3))

([docs/design/real-filters.md](../docs/design/real-filters.md)).

## Kernels

Kernels are compiled **ahead of time**, by `tools/build_kernels.py`, per
operator *form* (which operators, of which ranks, composed how) and for any
sizes. The package loads `mrlang/_kernels/{runtime,kernels}_{cpu,cuda}.so`
and contains no compiler.

- A composition in the catalog runs as one fused kernel.
- Any other composition runs as a sequence of the kernels of its factors;
  `plan()` says so. Nothing is compiled on the user's machine.
- `MRLANG_JIT=1` is the explicit opt-in to compile a missing form locally
  (needs LLVM 18), into a cache bounded by `MRLANG_CACHE_KERNELS` files.
- Centered FFTs have centering and scaling folded into the neighbouring passes:
  a sign pattern for even sizes, phase weights for odd ones. Both run on CPU
  and CUDA.

Run the tests with `PYTHONPATH=src python -m pytest src/tests`.
The repository holds no compiled library. In a checkout,
`python tools/fetch_libraries.py` puts those of main's newest build for Linux
x86-64 into `mrlang/_kernels` (it needs `gh`), and the scripts `tools/build_*.py`
build what you change. Wheels: `docs/design/packaging.md`.

## Non-uniform FFT

`mr.NUFFT(traj, image_shape)` is FINUFFT's code on the CPU and cuFINUFFT's on
NVIDIA cards (the operator lives where `traj` does), at the commit
bartorch ships and with bartorch's defaults (tolerance `1e-3`, oversampled
grid `1.25`; both are parameters). `tools/build_nufft.py` builds it, with
its FFTs handed to the runtime (below), into one module per instruction level. It is linked without
an OpenMP runtime and binds to PyTorch's, so its threads are PyTorch's pool.

`A.N`, and `A.H @ A` anywhere inside a product, do not grid: they become the
Toeplitz form (pad, FFT, multiply, inverse FFT, crop on a grid of twice the
size), which is one fused compiled kernel together with coil maps around it
and runs on CUDA too. The transfer function is computed once per trajectory,
at tolerance `1e-6`.

## Instruction levels

CPU code (generated kernels, the FFT runtime, FINUFFT) is built for x86-64
baseline, AVX2 with FMA (`x86-64-v3`) and AVX-512 (`x86-64-v4`), and the
newest level the processor runs is chosen when the libraries load.
`mr.cpu_level()` and every plan report it; `MRLANG_CPU_LEVEL` forces one.
The FFT runtime of the AVX-512 level is the AVX2 build: DUCC0 gains nothing
from AVX-512, and oneMKL picks its own instructions.

## Nonlinear CPU mechanics

[`mr.elastic_equilibrium`](../docs/design/grid-finite-strain.md#public-cpu-equilibrium)
solves shifted St Venant–Kirchhoff and compressible neo-Hookean problems.
It differentiates displacement and support reactions at a stable local
equilibrium. This source-build path needs the CPU stencil compiler and
`MRLANG_JIT=1`.

## The CPU FFT library

CPU FFTs, in compiled operators and inside FINUFFT, run on the fastest library
that pip has already brought. On Intel processors that is oneMKL: the copy
inside PyTorch on Linux, or an installed `mkl` package. Everywhere else it is
DUCC0, compiled into the runtime. Nothing is linked and no system package is
needed. `A.plan()` names the library, `mr.fft_library()` returns it, and
`mr.fft_library("built-in")` or `MRLANG_FFT_LIBRARY` choose another
(`src/mrlang/_fft.py` lists them; Accelerate is one). Work is split over
PyTorch's threads; the library itself runs on one. `tests/bench_fft.py`
compares what a machine has.

## Storage narrower than the arithmetic

A weight's element type is how it is stored; the operator type is what is
computed. `mr.Coils(maps, ..., storage=torch.bfloat16)` keeps coil
maps as bfloat16 pairs (and real weights as bfloat16) in half the memory, and
the fused kernel widens them as it reads them; FFTs and sums stay single
precision. Measured on Cartesian SENSE: 0.1 to 0.25 % image difference, no
loss of speed (`tests/bench_storage.py`). A NUFFT's Toeplitz transfer function
is real and stored as such.

For fixed CPU products, [plan storage across the whole
product](../docs/design/operator-precision.md) before generating passes.
The default permits only exact conversions. A positive `max_error`
allows coefficient rounding up to the specified absolute operator error
per unit input norm. Use the existing [SENSE solver
policy](../docs/design/sense-storage.md) for a reconstruction error target.

```python
plan = mr.plan_precision(A.N, max_error=0.01)
print(plan.weights, plan.error_bound, plan.retained_bytes, plan.workspace_bytes)
y = plan.operator(x)
```

## Precision

mrlang computes in single precision by default, and the shipped kernels are
single. Double is an opt-in built from the same source: apply an operator to
`complex128` data and it asks for the double form of its kernel, which
`tools/build_kernels.py --double` builds into a separate `kernels64` catalog
(or `MRLANG_JIT=1` compiles on the spot). Weights stay as stored and are
widened in the kernel. The NUFFT is single precision only so far.

## Solvers and user operators

For fixed, damped 2D Cartesian SENSE on CPU, [adaptive CG](../docs/design/adaptive-cg.md)
can use BF16 map storage and FP32 inner solves while accumulating
corrections and checking the original residual in FP64. Ask separately
for a bound on image error relative to the damped solution.

```python
fit = mr.adaptive_cg(mr.LeastSquares(A, y, damp=0.5),
                     accuracy=1e-8, image_accuracy=1e-4)
print(fit.relative_residual, fit.image_bound, fit.corrections)
```

`mr.cg`, `mr.fista`, `mr.admm` and `mr.max_eig` run on compiled operators with
in-place vector updates; the loops themselves are C++, on the CPU and on CUDA, in
single and in double precision. They follow BART's algorithms and defaults, and are differentiable
by implicit rules. `mr.ISTBlock`, `mr.FISTABlock`, `mr.ADMMBlock` and
`mr.PRIDUBlock` are single steps as torch modules, in C++ with their gradients: for
unrolled networks (`mr.Unrolled`), or run to their fixed point (`mr.FixedPoint`, deep
equilibrium). A solver of one's own is a `mr.ProximalBlock`. See `docs/design/solvers.md`; the
differences from BART are listed in `docs/design/memory-and-streams.md`.

To keep CG and delegate only its preconditioner on a fixed CPU system,
use [`mr.cg_plan(A, b, lam=lam, iters=iters, precond="auto")`](../docs/design/auto-cg-probe.md#planning-a-single-cpu-cg-solve).
Inspect `plan.reason` and pass `plan.normal` and `plan.precond` to
`mr.cg` with the same right side, shift and iteration cap. The planner
can choose Cartesian Jacobi, a direct NUFFT circulant with an existing
scale estimate, or no preconditioner.

For a fixed complex64 CPU encoding with positive damping, you can delegate
the numerical method and its working memory together. The objective stays
`||A(x) - y||² + damp² ||x||²`.

```python
problem = mr.LeastSquares(A, y, damp=0.1)
fit = mr.solve(problem, memory="8GiB", accuracy=1e-4, optimize="latency")
image = fit.x
print(fit.result.method, fit.precision, fit.tile, fit.peak_planned_bytes)
```

[The planner](../docs/design/least-squares.md#one-budget-for-the-solve)
uses a solver memory estimate. Process memory can be higher. Accuracy
bounds the relative normal residual. The call raises if that test fails.
Regular Cartesian SENSE can use tiled direct solves with single or double
precision factors. When the normal is diagonal in image or Fourier
coordinates, the planner can divide pointwise, including for fully
sampled SENSE. Fixed [dense Mix](../docs/design/mix-budget.md) blocks
also support direct solves. Other supported encodings use CG, LSQR or
LSMR. Set `precond="auto"` to consider [Jacobi](../docs/design/jacobi-budget.md)
for eligible fixed Cartesian CG solves without gradients.
Use `optimize="memory"` to favor fewer solver vectors.

For [derivatives in the acquisition data](../docs/design/least-squares.md#planning-the-gradient),
set `implicit=True`. The planner checks that both the reconstruction and
its gradient fit the solver budget. Keep input tensors unchanged until
backward finishes.

```python
data = y.detach().requires_grad_()
fit = mr.solve(mr.LeastSquares(A, data, damp=0.1), memory="8GiB", implicit=True)
gradient, = torch.autograd.grad(fit.x.abs().square().sum(), data)
print(fit.peak_planned_bytes, fit.tile, fit.adjoint_tile)
```

For [trainable Cartesian coil maps](../docs/design/least-squares.md#trainable-encoding-weights),
build the encoding with gradient recording enabled. For example,

```python
m = maps.detach().requires_grad_()
problem = mr.LeastSquares(mr.Sense(m, mask=mask), y, damp=1)
fit = mr.solve(problem, implicit=True)
gradient, = torch.autograd.grad(fit.x.abs().square().sum(), m, create_graph=True)
curvature, = torch.autograd.grad(gradient, m, maps.detach())
```

The same API supports [trainable non-Cartesian sample locations and
weights](../docs/design/least-squares.md#trainable-non-cartesian-samples)
and [temporal bases](../docs/design/least-squares.md#trainable-temporal-basis)
on CPU with a fixed sample count. Use `toeplitz=False` for direct sampling
or explicitly request [Toeplitz CG](../docs/design/least-squares.md#toeplitz-acceleration-for-trainable-non-cartesian-encodings)
with `toeplitz=True` for trainable encodings.

For repeated solves with **fixed** maps, opt in to
[automatic map storage](../docs/design/sense-storage.md). This chooses
between INT8, FP16 and FP32 for centered 2D Cartesian SENSE with a shared
binary mask. The storage limit covers the retained payload. The plan
checks a residual estimate on each new acquisition.

```python
problem = mr.LeastSquares(mr.Sense(maps, mask=mask), y, damp=1)
plan = mr.tune_sense_storage(problem, accuracy=1e-3)
print(plan.storage, plan.retained_bytes)
image = plan.solve(next_data).x
```

For fixed complex64 CPU acquisition data, pass the samples directly to
[least squares](../docs/design/least-squares.md). For example,

```python
fit = mr.least_squares(A, y, method="auto", damp=0.1, allow_normal=True)
if not fit.converged:
    raise RuntimeError(f"normal residual {fit.normal_residual:g}")
x = fit.x
```

The penalty coefficient is `damp**2`. Auto chooses between LSQR and LSMR.
With positive damping, `allow_normal=True` also admits direct reductions
and CG for fixed problems without implicit differentiation. Inspect
`fit.method` and `fit.reason` or pin a method by name.

For repeated acquisitions with fixed A, time complete CPU solves once
with `plan = mr.tune_least_squares(A, y, damp=0.1, allow_normal=True)`.
Pass a list of representative data tensors instead of `y` to cycle through
acquisitions. Each candidate must converge on every example.
Add `check="auto"` to time alternative residual check intervals too.
Inspect `plan.check` for the interval pinned alongside the method.
For implicit data gradients, supply `cotangent=g` with an example output
gradient and omit `allow_normal=True`. This times both solver directions.
The call `plan.solve(next_y)` reuses the selected method and checks
convergence. Inspect `plan.trials` and `plan.tuning_ns` to decide whether
the upfront measurements pay off for your workload.
Use `plan.break_even()` for an estimated replay count and
`plan.break_even(conservative=True)` for the lower-quartile savings case.

For gradients of a finite iterate, use
`mr.cg_steps(A.N, b, iters=3, lam=lam, x0=start)`. This records exactly
three steps, including the dependence on `start`. An optional
`precond=mr.Diagonal(scale)` with positive real `scale` applies a learned
inverse approximation to each residual. Its gradients follow the finite
iteration too. This interface accepts complex64 CPU images and requires a Hermitian positive definite
shifted system. Each batch entry has its own recurrence. Recording uses
memory proportional to the step count by default. For reverse-mode
gradients, set `checkpoint_every=4` to save the recurrence state every
four steps and rerun each segment during backward. Keep the operator
deterministic and unchanged until then. A zero residual before the last
requested step causes an error. For derivatives of a converged solution
use `mr.cg`, whose gradient ignores the starting guess.

```python
x = mr.fista(A.N, b, W, tol=1e-3, continuation=0.1)      # stops early; a falling weight
x = mr.admm(A.N, b, [TV, W], reltol=1e-2, abstol=1e-4,   # stops on its residuals
            dynamic_rho=True, relative_norm=True)        # and adapts its penalty

M = mr.Circulant(A)                                      # non-Cartesian data:
x = mr.cg(A.N, b, lam=lam, precond=M)                    # half the steps or fewer
x = mr.admm(A.N, b, [TV, W], precond=M)                  # 2 inner steps, not 10
x = mr.gauss_newton(E @ F, y, x0, precond=mr.Circulant(E))

b1 = mr.adam(loss, b1, step=1e-7,                        # any objective in PyTorch
             prior=mr.priors.Ball(max_b1))               # with a peak limit

found = mr.compass(cost, [3], [1], [40])                 # whole numbers: every one
found.point, found.cost                                  # if few, else compass search
```

`mr.TorchOp(forward, ishape, oshape, adjoint=None)` wraps a PyTorch function
as an operator for prototyping. It composes with compiled operators; the
compiled factors around it are still fused among themselves, and the plan
marks it as not fused. Without `adjoint`, the adjoint is derived by automatic
differentiation.

## Operators that rearrange, and convolution

```python
A[0], A[:, 4:12], A[..., 1:3]              # the operator whose output is A(x)[key]
mr.Permute(shape, (2, 0, 1))               # as torch.permute
mr.Reshape(oshape, ishape)
mr.Roll(shape, 3, axis=-1, mode="wrap")    # or "constant", "symmetric", "reflect"
mr.Extract(start, oshape, ishape)          # a block; its adjoint fills with zeros
mr.Convolve(kernel, shape, axes, "same")   # or "wrap", "valid", "full"
```

Arguments, checks and boundary rules are bartorch's. All but the last run as
PyTorch copies between compiled kernels. A convolution is a product of FFTs
and a diagonal, planned as in BART's `conv.c`, so it uses compiled kernels.

## Nonlinear operators

`mr.NonlinearOperator` is a function with a derivative. `F(x)` evaluates it
(and supports `backward`), `F.linearize(x)` returns the Jacobian at `x` as an
ordinary linear operator with `.H`, `.N` and `.plan()`. Nonlinear operators
compose with linear ones on either side (`E @ M`, `M @ L`) and with each
other, and support `+`, `-` and scaling. The adjoint is the one of the real
inner product `Re <a, b>`, which is what `backward` needs too.

`mr.TorchFunction(f, ishape, oshape)` makes one from any PyTorch function; its
Jacobian products come from automatic differentiation unless `jvp` and `vjp`
are given. `mr.SignalModel(model)` does the same for a voxelwise model with
the channels last, given as a PyTorch function or an external BlochSim
`ModelOperator`.

A PyTorch function that is a formula of a voxel's unknowns is read once and
runs in the runtime, with its derivative worked out in every product and never
stored:

    b = torch.tensor([0, 20, 80, 300, 1000.0]) * 1e-3

    def ivim(x):                               # (..., 4) -> (..., b-values)
        s, f, d, fast = (x[..., i:i + 1] for i in range(4))
        return s * (f * torch.exp(-b * fast) + (1 - f) * torch.exp(-b * d))

    x = mr.gauss_newton(E @ mr.SignalModel(ivim), y, x0)

It may use known maps, complex numbers, `torch.where`, products of matrices and
the usual functions. What looks at the values, mixes voxels or is a network runs
in PyTorch as it is written.

## Compiled signal models

    seq = mr.MRF(flip, TR=12.0, TI=20.0)          # or mr.FSE(flip, ESP=8.0)
    M = seq.operator((ny, nx), "T1", "T2", known={"B1": b1}, basis=basis,
                     bounds={"T1": (100, 4000), "T2": (5, 500)})
    F = E @ M                                     # E: compiled encoding
    x0 = M.initial(1.0, T1=1000.0, T2=80.0)
    x = mr.gauss_newton(F, y, x0, iters=10)
    maps = M.split(x)                             # T1, T2 and amplitude

The simulation is an extended phase graph compiled by mrlang itself
(`mri.epg`). The sequence is data and the simulation is code, so changing
flip angles or timings compiles nothing. Other sequences are written pulse by
pulse with `mr.Train` and wrapped by `mr.EPGSequence`. Derivatives with
respect to the tissue are computed next to the signal: T1, T2, B1, B0,
`inv_efficiency`, `T2prime`, the diffusion coefficient `D` and the `velocity`
along the gradient in m/s. Terms that are not named are not computed.
Diffusion and flow need the sequence's `crusher_dephasing_rad` and
`voxel_size_m`. Flow sees how a gradient is played:
`train.dephase(1, (first_moment, seconds))`, with the moment in rad s/m about
the gradient's start, and the signal is differentiable by both numbers.
What flows out of a voxel is replaced by magnetization at rest, as in
BlochSim; `inflow=False` follows the same spins all the way.

More pools of a voxel take part when they are named: `poolB_fraction`,
`poolB_exchange`, `poolB_T1`, `poolB_T2` and `poolB_shift` for one that is
recorded with the free water, and `bound_fraction`, `bound_exchange` and
`bound_T1` for a semisolid one that pulses saturate, also off resonance
(`shape.off_resonance(1500.0)` in `Train.pulse`). With `bound_T1D` that pool
holds dipolar order as well, for inhomogeneous magnetization transfer:
`shape.off_resonance((-7e3, 7e3), 0.5)` saturates on both sides at once
(docs/design/dipolar-order.md). Further exchanging pools are
`poolC`, `poolD` and `poolE`. All of them diffuse and flow with the water. Names
and units are BlochSim's.

A transmit array is given by the complex field of each channel and by the
weights a pulse is played with. Both, and what they multiply, can be
differentiated by PyTorch:

    train = mr.Train()
    for flip, shim in zip(flips, [circular, other] * 20):
        train.pulse(flip, 0.0, shim=shim).sample().wait(10e-3).dephase()
    y = mr.EPGSequence(train)(T1, T2, transmit=fields)    # (channels, *voxels)

One shim for the whole train is a B1 and a phase of the voxel, and costs
nothing. Pulses that differ in their shims have kernels of their own.

A pulse whose channels play a waveform each (kT points, spokes, `mr.design`'s
array pulses) is `array_pulse`. The Bloch equation is solved once per voxel for
each distinct pulse, with its B1+ maps, B0 and gradient, and the train takes the
rotation; waveforms, gradients and maps are inputs that PyTorch differentiates by:

    train.array_pulse(b1, dt, phase, gradient=g)    # b1 (channels, samples), tesla
    y = mr.EPGSequence(train)(T1, T2, B0=b0, transmit=fields, positions=r)

A pulse with an envelope is simulated as what that envelope does across the
slice, at the voxel's own B1, and the signal is the mean over the slice:

    seq = mr.MRF(flip, TR=12.0, TI=20.0, shape=mr.PulseShape.sinc(2.0),
                 slice_samples=21)

A pulse acts at one moment. Where it is long against T2 or TR, as in balanced
trains, `train.pulse(flip, phase, shape, parts=6)` plays it in pieces that the
tissue relaxes and precesses between; the train then needs no waits for it.

Where the pulses of a train with one order repeat (balanced, or spoiled in every
TR), a whole period acts through one matrix (`runtime/repeats.h`, as BART's
`--sim STM`), found by itself: for T1, T2, B1, B0 and the inversion's efficiency,
known or fitted. The signal and its derivatives for a thousand pulses of six
parts at 21 slice positions take about a thirtieth of the time on a CPU.

The operator of a sampled pulse is also there on its own, for pulse design:

```python
a, b = mr.spinors(b1, dt, gradient=g, positions=r, off_resonance=f)  # rotations
M = mr.play_pulse(b1, dt, gradient=g, positions=r, T1=t1, T2=t2)     # (points, 3)
```

`b1` (T, one waveform or one per channel with `maps=`), the gradient (T/m),
positions, frequencies and relaxation times all get gradients.

`repetitions="auto"` gives the steady state of a train that is played over and
over, with its derivatives, from 5 or 13 recorded playings, spread far enough
apart for the longest T1; without gradients (balanced or spoiled trains) it is
solved for exactly. `states="auto"` keeps every order
the train reaches, from 8 to 64.

Angles and times of a sequence can be optimized. Given as tensors that require
a gradient, they get one from the signal or from its derivatives by the tissue,
in one sweep back through the train whatever its length:

    flips.requires_grad_()
    s = mr.MRF(flips, TR=12.0, TI=20.0).derivatives("T1", "T2", T1=t1, T2=t2)
    loss(s).backward()                            # s: signal, d/dT1, d/dT2

With `repetitions="auto"` these are gradients of the steady state, so a block
can be tuned inside a TR that repeats forever:

    x = torch.tensor([20.0, 5.0], requires_grad=True)       # flip, wait in ms
    tr = mr.Train().pulse(torch.deg2rad(x[0])).wait(2e-3).sample()
    tr.wait(1e-3 * x[1]).dephase()
    mr.EPGSequence(tr, states=20, repetitions="auto")(T1, T2).abs().mean().backward()

The Jacobian of a compiled model is one small matrix per voxel, so
`J.H @ E.N @ J` is a single kernel. When those matrices do not fit in half of
the free memory (less the headroom), the products are simulated in chunks of
voxels instead.

`mr.gauss_newton` damps each step and rejects those that make the misfit
grow. It needs a reasonable start; `mr.varpro(M, images, x0)` fits
reconstructed images voxel by voxel with the amplitude in closed form and is
a good way to get one.

`mr.irgnm(F, y, x0, xref, alpha=1.0, redu=2.0)` is BART's and bartorch's
iteratively regularized form: full steps under a weight that falls from step to
step. Priors enter through the solver of the linearized problem, and one step
is a PyTorch module, `mr.IRGNMBlock`, for unrolled networks:

    x = mr.irgnm(F, y, x0, inner=lambda N, b: mr.fista(N, b, prior))

    block = mr.IRGNMBlock(alpha=0.1)
    state = block.start(F, y, x0)
    for denoise in networks:
        state = block(dataclasses.replace(state, xref=denoise(state.x)))

Sparse maps are BART's `moba`: `prior=` runs FISTA inside each step, from the
maps of the step before, with the prior weighted by the falling `alpha`, and
`ridge=` says which unknowns the squared norm holds. `mr.LookLocker(times,
spatial)` is the inversion recovery seen under small flips (R1*, Mss, M0; its
`T1` method gives the map), and `mr.JointCoils(M, coils)` estimates smooth coil
maps with any model's parameters. Together, single-shot T1 mapping as BART's
`moba -L` does it, every image with an encoding of its own:

    G = mr.JointCoils(mr.LookLocker(TI, (n, n)), coils)
    F = mr.DynamicNUFFT(traj, G.oshape) @ G        # traj: (times, spokes, samples, 2)
    x = mr.irgnm(F, y, G.initial(1.0), prior=prior, ridge=ridge, iters=8)
    maps, coil_maps = G.split(x)

The steps then take one image at a time (all coils of it), so the images of
every coil are never held together. Where an image has few samples, such as one
spoke, they are encoded without any grid of two dimensions: a gridded transform
along each row, and a plain sum over the samples from row to row
(`runtime/series.h`, chosen by itself).

The unknown coils are a small block of k-space each, packed into the
last `G.pages` images of `x` (so a `prior` and a `ridge` name `G.maps +
G.pages` of them); `G.kernels(x)` gives the blocks and `G.split(x)` the maps.

Slices excited together are one more axis of the maps, `(slices, ny, nx)`, and every
slice has coils of its own; `slice_phase`, `(slices, spokes)`, is the phase each has
in a spoke (BART's `moba -M`):

    G = mr.JointCoils(mr.LookLocker(TI, (slices, n, n)), coils, slices=True)
    F = mr.DynamicNUFFT(traj, G.oshape, slice_phase=phase) @ G

Where the spokes have no more kinds of phases than there are slices, the normal
operator keeps one real function a kind and not one for each pair of slices.

Coil maps from the data alone are `nlinv`, made of these same parts. It is a
tool, not a part of the core: nothing in `mrlang` imports `mrlang.tools`.

    from mrlang import tools
    fit = tools.nlinv(y, (n, n, n), traj)      # the k-space centre, in seconds
    A = mr.Sense(fit.coils(), traj=traj)       # keeps the blocks, not maps

With `slice_phase` it finds the coils of slices excited together, for
`mr.Sense(fit.maps(), traj=traj, slice_phase=phase)`.

`fit.coils()` is a `CoilKernels`: 32 coils are 3 MB in place of 540 MB of
maps at 128^3, and each map is made where it is used, divided by the coils' root sum of squares.

`tools.igrog` moves non-Cartesian samples to the nearest grid points with
GRAPPA kernels, after which the scan is solved as a Cartesian one:

    calib = tools.calibration(y, traj, density=density)    # from the scan's own centre
    g = tools.igrog(y, traj, (n, n, n), calib)
    w = g.weights()
    A = mr.Sense(fit.coils(), (rank, n, n, n), places=g.places, weights=w, basis=B)
    x = mr.cg(A.N, A.H(g.samples * w))

It is an approximation that you choose, never the compiler. On real data with
signal from outside the field of view it left artifacts unless the coils had
been compressed with ROVir first; `mr.Sense(..., traj=traj)` needs no such
preparation and stays the default.

`mr.Dictionary` matches every voxel with the atoms of a dictionary, after a
reconstruction or, as a prior, inside one:

    d = mr.Dictionary(atoms, values)             # (n_atoms, K) and (n_atoms, 2): T1, T2
    index, scale, (T1, T2) = d.match(x)          # x: the K coefficient images
    x = mr.fista(A.N, A.H(y), mr.priors.InDictionary(d), x0=x)

The match is that of a search through all atoms, most of which a bound leaves out
([docs/design/dictionary-matching.md](../docs/design/dictionary-matching.md)).

For repeated CPU fits, `mr.tune_dictionary` compares construction and
warm call times on a representative image. It keeps ordinary precision
unless you explicitly allow FP16 row storage with a sample error limit.
For example, to permit at most 1% changed labels on `x` during calibration:

    plan = mr.tune_dictionary(atoms, x, values, matches=2, projections=41,
                              max_label_change=0.01)
    print(plan.chosen, plan.rejected, plan.tuning_ns)
    d = plan.dictionary

Keep `d` for repeated use. The optional `budget` covers the chosen
dictionary's retained tensors. Calibration uses additional time and
memory. A sample limit gives no guarantee for later iterations.
See [CPU dictionary selection](../docs/design/dictionary-cpu-select.md)
for limits on parameter maps and the costs of tuning.

Where maps are wanted after a reconstruction and not inside one, `mrlang.tools.PERK`
learns them from simulated signals, for any number of parameters:

    train = tools.PERK(signals, torch.stack([T1, T2], 1), noise=0.01)  # (n, K), (n, 2)
    (T1, T2), density = train(x)

Density and phase need no training. It has gradients for the images
([docs/design/perk.md](../docs/design/perk.md)).

A temporal subspace is another problem, and only ever yours to choose: no
model, solver or compiled kernel adds one or lowers its rank. To solve in one,
give the same `basis=B` to the model and to the encoding:

    G = mr.JointCoils(mr.LookLocker(TI, (n, n), basis=B), coils)
    F = mr.NUFFT(traj, G.oshape, basis=B) @ G

`tests/bench_bart_t1.py` has the prior and the settings, and reconstructs the
data of BART's workshop with both programs. The same with a simulated train is
`moba --bloch`: `seq.operator(..., rates=("T1", "T2"), scale={"T2": 30.0})`
solves for R1 and R2 as BART does, `mr.priors.Normalized` makes one threshold
fit maps of any unit, and `relax=(4, 0.5)` goes half way in the first four
steps. `tests/bench_bart_bloch.py` maps T1 and T2 from 1000 pulses of
inversion-recovery bSSFP, one spoke each, with 21 slice positions.

Fits with the flip angle as a smooth map, as `moba --bloch` does for FLASH, put
the map's few frequencies in front of the model. Images whose spokes come from
several pulses are the means of theirs (`av-spokes`), which costs nothing more
than the train:

    M = seq.operator((n, n), "B1", "T1", known={"T2": 1000.0}, rates=("T1",),
                     scale={"B1": 0.1}, around={"B1": 1.0}, basis=means)
    G = mr.JointCoils(M @ mr.SmoothUnknown(M.ishape, 0, 44.0, 22.0), coils)

`mr.LookLockerT1(times, (n, n), tr=TR, flip=flip)` has a formula in the place of
the train (`moba -P`): T1 itself, and in front of it the relaxation that the
readout adds, smooth as the flip angle it stands for. `tests/bench_bart_flash.py`
has both whole, on the data of BART's example with both programs.

Echoes that decay and turn are `mr.MultiEcho`, BART's `moba -G` and `moba -T`:
water, or water and fat, R2* (one, or one of fat's own) and the field in Hz, or
spin echoes without a field. `smooth=(222.0, 32.0)` keeps the field map smooth as
BART does, and `split` gives the maps by name:

    M = mr.MultiEcho(TE, (n, n), fat=mr.fat_signal(TE, 3.0),
                     scale={"R2": 1000.0, "field": 1000.0}, smooth=(222.0, 32.0))
    G = mr.JointCoils(M, coils)
    x = mr.irgnm(mr.DynamicNUFFT(traj, G.oshape) @ G, y, x0, alpha=1.0, redu=3.0)
    maps = M.split(G.split(x)[0])                  # water, fat, R2, field

`tests/bench_bart_echoes.py` runs both programs on the same simulated data.

Behind an inversion that is `mr.InversionMultiEcho(TI, TE, (n, n), fat=...)`,
`moba -D`: T1 of water and of fat, R2* and the field from all the echoes after
all the inversion times. With coils unknown the fit holds neither those images
nor their derivative, only the decays that both are products of: for 54
inversion times and 7 echoes about 0.5 kB a voxel, not 27.
`tests/bench_bart_inversion_echoes.py` compares it with BART.

Between steps `gauss_newton` and `irgnm` keep the derivative as real numbers
in half precision times the complex amplitude, where the signal has that form:
32 bytes a voxel instead of 96 for T1, T2 and an amplitude on four
coefficients. The misfit is always computed in full, so this rounds the path
and not where the data are met. `M.linearize(x)` stays exact, and
`M.storage = None` keeps the exact one in the solvers too.

A model is differentiable also by what it was given: known maps, transmit
fields, the basis and the numbers of the sequence, as `M(x)` with any of them
requiring a gradient.

Solutions of `gauss_newton`, `irgnm` and `varpro` are differentiable by the data and
the starting point, in PyTorch's backward and forward modes; those of `irgnm`
with a `prior` also by the prior's weight, or by the network it is. The iterations are not recorded: the
equation that the solution satisfies is differentiated, which takes one more
linear solve. This assumes a converged fit with a small remaining misfit.

Limits: at most 64 orders on a CUDA card (no limit on the CPU).

`python tests/bench_models.py [cpu|cuda]` times the models, against BlochSim
where it is installed.

### Refocusing trains with prescribed echoes: `mr.trains`

BlochSim's `blochsim.trains`, copied whole (kernels in `runtime/trains.h`,
from its `_trains_cpu.cpp`): an ideal CPMG train of instantaneous pulses,
forward and inverted, with derivatives, in double precision on the host.
Angles are in degrees and times in ms, as for `mr.FSE`.

    flip, achieved = mr.trains.prescribed_flips(target, ESP=4.0, T1=900.0, T2=70.0)
    flip = mr.trains.variable_refocusing_flips(106)       # Busse: 25, 70, 120 degrees
    flip, slopes = mr.trains.variable_refocusing_flips(106, jacobian=True)
    te = mr.trains.effective_te(flip, 4.0, T1=1000.0, T2=100.0)
    centre, te = mr.trains.centre_echo_for_te(60.0, 66, 3.672, max_flip=100.0)

`prescribed_flips` inverts the echo recurrence pulse by pulse: the smallest
angle that gives each echo asked for, or the nearest one when none does, and
the echoes it does give. `signal_tangents=` returns exact derivatives along
directions. `variable_refocusing_flips` solves Busse's prescription (a
transient, a rise to the centre echo, a linear rise after it) for the lowest,
centre and last angle asked for; a batch of trains is solved together.
`effective_te` is the echo time whose T2 decay a train's contrast equals.

Against BlochSim 0.0.37: the kernels give the same numbers bit for bit at
every instruction level (they are built without fused multiply-adds for
that), Busse trains agree to 2e-12 degrees. `mr.FSE` with all states plays a
66-pulse Busse train to the same echoes within 1.4e-7 (it is in single
precision). Where damped Newton steps stall, BlochSim falls back on SciPy's
hybrid root finder; here that is MINPACK's `hybrj` written out
(`mrlang/_hybrid.py`), so SciPy is not needed.

The three functions give a gradient to tensors that require one (echoes
asked for, first angle, flip angles, the three Busse angles), formed from the
kernels' own derivatives. Designs on top of the trains, in radians and
seconds, are in `mr.design`: `busse_train`, `pd_train`, and `fit_busse`,
which fits the Busse angles with the train simulated in its sequence
(`docs/design/gradient-design.md`).

## Priors

`mr.Wavelet(shape, axes, levels, wavelet)` is a compiled orthogonal periodic wavelet
transform (Haar, db2, db4) and `mr.low_rank_threshold` the proximal operator
of the locally-low-rank prior for an image series; `mr.Gradient` (total
variation) is compiled too.

`tools/build_modules.py` builds the modules behind `LocallyLowRank`, `LocallySparse`, `SimilarPatches` and
`low_rank_threshold` (same toolchain as the NUFFT). It shrinks every block in
the image's own storage, so the prior needs no extra memory: matrices with a
shorter side up to 48 on CUDA and up to 8 on the CPU. Larger ones, gradients
and double precision go through `torch.linalg.eigh`, 256 blocks at a time.

## Temporal basis

`mr.Mix(basis, shape, axis)` applies a matrix along one axis (coefficients to
frames). For `E = mask @ basis @ F @ C`, `E.N` never forms the frames: mask
and basis collapse once into a matrix per k-space sample and the normal
operator is one fused kernel on coefficient images (`tests/bench_subspace.py`).

A field over the echo times, or known courses of every voxel, may stand beside the basis:

    E = mr.Sense(maps, traj=traj, basis=basis)          # (coefficients, echoes)
    A = mr.FieldCorrected(E, field, TE[:, None, None])  # Hz, seconds

`A` is then the encoding with a slightly larger basis behind a small matrix a voxel,
which is made from the field as it is applied
([docs/design/voxel-basis.md](../docs/design/voxel-basis.md)).

Where the coil maps are unknown too, `mr.Joint(jac, images, maps)` is the
derivative by both, `maps * (jac dx) + images * dmaps`. `mr.irgnm` uses it for
`mr.DynamicNUFFT(k, ...) @ mr.JointCoils(model, coils)` on the CPU, where the
derivative, the encoding of every image and their adjoints are one kernel.

`mr.varpro(M, images, x0)` fits an image series with the complex amplitude
solved in closed form per voxel (variable projection), so proton density and
receive phase never enter the iteration.

## Memory, slabs and streams

Operators are planned for the memory that is free when they are applied, with
20% of it always left as headroom. An operator that does not fit, or whose
coil maps are kept in host memory, runs a slab of coils at a time with the
same fused kernel; host arrays cross to the card on a second stream while the
previous slab is computed. The solvers take their own vectors out of the same
budget, and plan each operator once per solve.

```python
C = mr.Coils(mr.pin(maps_on_host), (n, n))   # the bank stays on the host
A = P @ F @ C
x = mr.cg(A.N, b, iters=30)                             # x and b on the card
print(A.N.plan("cuda"))                                 # slabs, streams, memory, headroom

with mr.memory(budget="512MiB", slab=4, streams=2, device="cuda"):   # manual control
    y = A(x_on_host)
```

See `docs/design/memory-and-streams.md`.

## Gradient design

`mr.design` finds the fastest gradient waveform along a k-space path, under
limits on the gradient, its slew, a nerve model and forbidden bands, and gives
the measures a scanner limits as functions PyTorch can differentiate:

```python
g = mr.design.traj_to_grad(k, max_grad=40e-3, max_slew=150.0, dt=10e-6,
                           pns_model=model, forbidden_bands=bands)
peak = mr.design.pns(g, model, 10e-6).norm(dim=-1).max()   # 1 is the limit
g = mr.design.refine(k, g, max_grad=40e-3, max_slew=150.0, dt=10e-6,
                     pns_model=model, forbidden_bands=bands)  # shorter
readout = mr.design.align_adc(k, g, bandwidth=250e3,    # .gradient .start .dwell .samples .k
                              fov=0.22)                # warns if samples lie over 1/fov apart
flow = mr.design.lobe((1e-5, 0.0), max_grad=40e-3, max_slew=150.0)   # area, M1 = 0
block = mr.design.lobes([(1e-5, 0.0), (4e-6,), (-2e-5,)],            # (samples, 3): three
                        max_grad=40e-3, max_slew=150.0)              # axes ending together
weighting = mr.design.diffusion_encoding(1000e6, max_grad=74e-3, max_slew=50.0,
    start=5.8e-3, refocus_duration=4.3e-3, time_to_echo=27.1e-3, nulled=1)
weighting.echo_time    # 0.0867 s: the shortest found for b = 1000 s/mm^2, velocity nulled
```

The sweep, the nerve models and the band reading are copied from pypulseqpp
and MRArbGrad and return the same waveform.  `refine` then shortens that
waveform by gradient descent on its timing, after OPTIKS: 2 to 8 % under a
nerve model, 9 to 56 % where forbidden bands apply, in seconds.
`align_adc` plays a readout's waveform slower by the little that makes its
ADC (samples times dwell, on the ADC raster) cover the wanted section of the
path exactly, and returns where each sample is taken.  `lobe` is the shortest
lobe of free shape with given moments (area, first, second) under the same
limits: the problem GrOpt solves, written from its paper.
`diffusion_encoding` is the diffusion weighting of the shortest echo time for
a b-value (in s/m^2), silent during the refocusing pulse and with moments
nulled, on the same solver (CODE's problem, from its paper); `b_value` reads
any waveform.  `lobes` designs three axes that end together, and both `lobe`
and `diffusion_encoding` can null the eddy currents they leave
(`eddy_nulled=`, read by `eddy_residual`).  Under a nerve model
(`pns_model=`) all three hold the model itself as a constraint: checked
against an exact linear program, a lobe is the shortest there is or one
raster step longer.  `pns_hold="slew"` is the quicker rule of the sweep,
with lobes 10 to 70 % longer.  In `lobes` the constraint is the response of
the three axes together.  `lobe(..., parts=[mr.design.Part(start, end,
moments)])` asks for moments over parts of a lobe as well, for a lobe that
does two things in turn; `lobes` takes one list of parts per axis.

For pulses, in tesla:

```python
b1 = mr.design.slr(math.pi, duration=4e-3, dt=4e-6, time_bandwidth=8.0,
                   kind="se", root_flip=True)        # 19 uT at its peak, 47 without
cost = mr.design.rf_power(b1, 4e-6, duration=tr)     # .energy .peak_power .rms
local = mr.design.sar(b1, vops, 4e-6, drive_per_tesla=k, shim=w).local
```

```python
pair = mr.design.min_time_verse(b1, 9.39e-3, dt=2e-6, max_b1=15e-6,
                                max_grad=40e-3, max_slew=150.0)
pair.b1, pair.gradient, pair.mean_shift     # shorter, lower, and what it costs off resonance
```

`slr` is pypulseqpp's Shinnar-Le Roux design (after SigPy): small-tip,
excitation, spin-echo, inversion and saturation pulses with a least-squares,
equiripple (linear, minimum or maximum phase) or windowed-sinc profile, and
root flipping for a lower peak.  `rf_power` and
`sar` (virtual observation points) are pypulseqpp's checks as PyTorch
functions, differentiable by the pulse and the shim.  `min_time_verse`
reshapes a pulse and its gradient together (VERSE) into the shortest pair
within a peak B1, a gradient and a slew limit, with the path sweep above;
`verse` plays a pulse under a gradient you give.
`gslider`, `hadamard` and `recursive_slr` are pypulseqpp's slab pulses with
phased or signed sub-slices and its trains of pulses with one profile, and
`multiband` modulates a pulse into several slices with peak-lowering phases.
`adiabatic` gives hyperbolic-secant, WURST, BIR-4 and GOIA-WURST pulses and
`half_passages` a pair of adiabatic half passages; `b1_selective` excites a
band of B1 without a gradient (`b1_gslider` and `b1_hadamard` sign its
sub-bands) and `bloch_siegert` encodes B1 in the phase.
`spectral_spatial` excites a slice only within a band of frequencies (water
and not fat), on an alternating gradient.  `selective_2d` excites a 2-D
pattern under a gradient you give, such as a spiral from `traj_to_grad`.
The flip a pulse is asked for is the one at the centre of what it selects
(the slice, each band, the 2-D target), not a mean over it.
`small_tip` designs a pulse for any pattern at any positions against maps,
one waveform per transmit channel, and `rf_shim` a static shim:

```python
b1 = mr.design.small_tip(             # (channels, samples), tesla
    flip * patch,                     # the flip wanted at each position, rad
    gradient, dt, positions,          # (samples, 3) T/m, s, (points, 3) m
    maps=maps,                        # (channels, points): what each channel reaches
    off_resonance=f0,                 # Hz per position
    regularization=30.0,              # the pulse's power against the error
)
weights = mr.design.rf_shim(maps, mask, target=1.0)   # (channels,)
pulse = mr.design.spokes(             # slice-selective, flip evened over the channels
    flip, maps, fov, thickness, max_grad=40e-3, max_slew=150.0, count=3)
pulse.b1, pulse.gradient              # (channels, samples) T, (samples, 3) T/m
```

`small_tip` is `mr.cg` on the small-tip response of `mr.spinors`: the
simulator is the model, so the design follows what the simulator plays.
`large_tip` continues from there for large flips: `mr.adam` on the simulated
magnetization, with a peak limit and a power weight.

`tune` raises a score by the numbers of a block (angles, times, a whole train
of angles) within bounds and limits, against a simulation of the sequence,
usually the steady state of a TR that repeats forever:

```python
def score(p):
    tr = mr.Train().pulse(p["flip"]).wait(2e-3).sample().wait(8e-3).spoil()
    return mr.EPGSequence(tr, repetitions="auto")(T1, T2).abs().sum()

best = mr.design.tune(score, {"flip": 0.5}, {"flip": (0.0, 1.5)})   # the Ernst angle
```

The common scores are ready made, from a function that only makes the
sequence (a `mr.Train`, played forever, or a `mr.EPGSequence`, simulated as it
is); tissue is in ms:

```python
def gre(p):
    return mr.Train().pulse(p["flip"]).wait(2e-3).sample().wait(p["tr"] - 2e-3).spoil()

signal = mr.design.signal_score(gre, T1=1000.0, T2=80.0)             # mean |signal|
contrast = mr.design.contrast_score(gre, T1=(800.0, 1300.0), T2=(70.0, 100.0),
                                    per_time=True)                   # per sqrt(TR)
best = mr.design.tune(contrast, {"flip": 0.14, "tr": 20e-3},
                      {"flip": (0.02, 1.57), "tr": (5e-3, 50e-3)})
```

`per_time=True` divides by the square root of the train's duration,
`combine=` says how several echoes count ("mean", "rss", "min"), and
`magnitude=True` compares magnitudes instead of complex signals.  They are
plain functions of the tuned numbers, as a score written by hand is.

The descent is `mr.adam`; `limits=` holds what must stay at or under 1 (a
pulse's power over its limit), and the result is the best that holds them.
`starts=8` runs the descent from eight points spread over the bounds and keeps
the best, for scores with several optima (the phase increment of RF spoiling).
Numbers that are whole (how many echoes) are named in `whole=`: the score
gets them as integers, and they are searched by `mr.compass`, with a descent
over the other numbers at every setting tried:

```python
best = mr.design.tune(score, {"flip": 0.3, "echoes": 3},
                      {"flip": (0.0, 1.5), "echoes": (1, 40)}, whole=["echoes"])
```

The models predict; the scanner's own checks decide.  See
`docs/design/gradient-design.md`.
