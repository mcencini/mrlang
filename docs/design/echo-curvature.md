# Mixed acquisition and tissue derivatives through R₂* estimation (#294)

`src/tests/bench_echo_curvature.py` combines existing MRLang operations.
It adds no derivative rule for the pipeline. The inputs are an R₂* image
in s⁻¹, three echo times in milliseconds, complex water amplitude, field
in Hz, four complex sensitivity maps and one real positive shift. The
times are 5, 12 and 22 ms. The synthetic acquisition uses every other
Cartesian line plus a central band and one fixed noise realization.
The maps are shared across acquisition and reconstruction and across
echoes. All six inputs participate in each gradient and joint
Hessian-vector product. Noise and the mask stay fixed.

`mr.MultiEcho` with trainable echo times records the water signal and
off-resonance evolution. `mr.Sense` encodes it. For each echo the
reconstruction estimates x from (Aᴴ A + s I)x = Aᴴ y using the same
encoding, including its dependence on the maps. The final estimator
fits the negative slope of log magnitude against time with an intercept.
The loss is mean squared error in R₂* divided by 25². The target R₂*
itself participates in differentiation. The fit refuses coincident
times and zero or nonfinite magnitudes. This smooth synthetic
example leaves log-fit noise bias unexamined.

## Contracts and independent checks

* `two` differentiates exactly two zero-start `mr.cg_steps` iterations.
  `checkpoint` uses that same recurrence, saving state every iteration.
  `ten` explicitly requests ten steps.
* `implicit` requests the derivative of the positive-shift solution with
  `mr.cg`, checking every iteration, cap 80 and requested tolerance 1e−7.
  The solver floors this tolerance at float32 epsilon. The positive shift
  makes the system definite. The solution derivative assumes convergence.
  The benchmark recomputes the original primal residual per echo. It
  does not certify every internal sensitivity solve.
* Each evaluation computes one estimate, one reverse gradient and one
  reverse-over-reverse product in real coordinates for complex tensors.
  The estimator uses recorded tensor arithmetic and the existing CPU
  operator and solver paths. It forms no dense encoding, normal matrix
  or Hessian. This does not claim whole-program lowering of the derivative.

`src/tests/test_echo_curvature.py` independently builds the centered
complex128 Fourier matrix on a 6 × 6 grid, retains sampled rows and
constructs each echo from a complex exponential. It uses a direct solve
or projects onto the two-dimensional span of the right side and its
normal image. The reference fits a two-column regression. The finite
reference retains relative residuals of 0.0248–0.0258. On this run
the largest relative error across input blocks was 1.8e−5 or less
for gradients and 4.6e−5 or less for Hessian-vector products. Both
checkpoint settings and the implicit contract passed. At ten steps the
finite and implicit primal residuals were below 5e−6 and all derivative
blocks agreed to 1% in norm. Close results here do not identify the
two derivative targets.

A second check contracts the mixed tissue/time derivative in both
orders and differences the time gradient along a fixed tissue direction.
Relative errors for decreasing central difference steps were

| Target | 1/4 | 1/8 | 1/16 | 1/32 |
|---|---:|---:|---:|---:|
| Two steps | 0.03466 | 0.00897 | 0.00238 | 0.00115 |
| Implicit | 0.01387 | 0.00344 | 0.00109 | 0.00115 |

## CPU replay

Run from the repository root with CPU libraries installed. Each command
below starts a fresh process. The benchmark sets one PyTorch worker.
The recorded run pinned that process to one logical CPU.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MRLANG_WISDOM=0
python -m pytest -q src/tests/test_echo_curvature.py
for size in 32 64; do
  for mode in two checkpoint ten implicit; do
    python src/tests/bench_echo_curvature.py --size "$size" --mode "$mode" --repeats 5
  done
done
```

Intel Xeon Platinum 8573C, Linux, PyTorch 2.16.0+cpu, Python sources
at 4337afcc. The existing compatible x86-64-v4 CPU build
predates that source revision. SHA-256 prefixes of the loaded library
set were `ab2da12d80d9` (lines), `22f313b2d7bf` (solvers),
`c50ba73e47fe` (kernels), `a202f45b6362` (call) and `1e1ff70657df`
(runtime). Results are development observations on a shared host.

| Grid | Target | First ms | Median ms | Peak RSS KiB | Max relative residual | R₂* RMSE s⁻¹ |
|---|---|---:|---:|---:|---:|---:|
| 32² | two | 594.3 | 43.8 | 293276 | 0.00897 | 1.921 |
| 32² | checkpoint | 1822.9 | 51.3 | 337004 | 0.00897 | 1.921 |
| 32² | ten | 621.4 | 141.1 | 298468 | 2.45e-07 | 1.039 |
| 32² | implicit | 515.6 | 49.4 | 293248 | 2.27e-07 | 1.039 |
| 64² | two | 604.8 | 72.0 | 301608 | 0.00499 | 1.081 |
| 64² | checkpoint | 1978.7 | 120.2 | 346076 | 0.00499 | 1.081 |
| 64² | ten | 630.5 | 207.2 | 320340 | 2.09e-07 | 0.647 |
| 64² | implicit | 744.2 | 98.3 | 300480 | 1.49e-07 | 0.647 |

First-call time includes lazy setup. Median time is over the next five
full evaluations with operators constructed each time. Linux peak RSS
includes the interpreter, PyTorch and native libraries. Before the
first evaluation it was already 242632–243980 KiB. Checkpointing two
steps raised the process peak here. These figures cannot isolate saved
tensor storage. Ten steps cost more than the implicit product in both
runs. Two steps cost less and yielded a different estimate.

This example addresses the composed CPU case. Broader coverage of
nonlinear and proximal solvers, generic higher-order compiler transforms,
proof correspondence, integration with training and uncertainty, and
matched accelerator measurements remain separate work.

## Fixed acquisition and direct CPU echo derivatives

With `smooth=None`, direct calls of `MultiEcho` and
`InversionMultiEcho` on differentiable CPU maps now record the signal
expression even when no acquisition parameter requires a gradient.
Previously, a fixed acquisition selected a first-order-only autograd
node. Recording keeps intermediate tensor operations live, which can
change memory use for first derivatives. Explicit `linearize(x)` still
builds the reusable first derivative, and solver linearization and
approximate Jacobian policies are unchanged.

`test_echo_higher.py` compares gradients and Hessian-vector products
against independent complex128 signals. The cases include water and
fat with separate decay rates, a complex projection basis, field
evolution and inversion recovery. The tests use double reverse mode
and forward-over-reverse, and compare the ordinary tangent with the
explicit linearization. A direct forward-mode test checks that an
echo-time tangent survives `no_grad`. The two-step and implicit R₂*
reconstruction tests also cover the tissue Hessian with fixed times.

This scope is direct CPU signal evaluation without field smoothing.
It establishes no new derivative rules for a smoothed field, a general
nonlinear operator chain or a nonlinear solver.
