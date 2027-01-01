# CPU phase and relaxation sensitivity (#254, #294)

## Question and acceptance criteria

How much does compact coil storage perturb the inferred relaxation and
field maps, their sensitivities and the residual of the original
system? Does differentiating the finite solver give the same answer as
differentiating its solution? The [experiment](../../bench/phase_response.py)
compares explicitly requested BF16 storage to complex64 storage on equal
data. It uses the same SENSE, normal, CG and derivative paths for both.

The driver enforces these limits on **additional drift** relative to the
wide solve. These are development criteria for the specified positive
water amplitudes, small fields, known sampling weights and positive
shift. They are independent of the noise and regularization errors
against ground truth.

| Metric | Limit |
|---|---:|
| Relative complex image error | 0.005 |
| RMS wrapped phase difference over all echoes | 0.005 rad |
| RMS relaxation rate difference | 0.08 s⁻¹ |
| RMS field difference | 0.05 Hz |
| Relative gradient and Hessian differences separately | 0.02 |

The same thresholds gate comparisons of 14 prescribed steps with the
implicit target and a separate instrumented replay with the timed solve.
Require a relative residual below 3 × 10⁻⁶ in the actual shifted system
and relative Hessian asymmetry below 10⁻⁴. Record the residual of the
**original** wide system separately. Its tolerance cannot be inferred
from the compact residual. The early two-step product is a separate
algorithmic target with its own reference.

## Data and estimator

All observations are synthetic CPU development data. No raw patient data
or scanner measurements enter the experiment. Two grids, 17 × 17 and
48 × 48, use four smooth, normalized coils, positive water amplitude,
a smooth initial phase, spatially varying relaxation with a circular
inclusion, and a field gradient. Three echo times are 5, 14 and 25 ms.
Two real scalar controls are shared across every voxel and echo. They
change the relaxation map by 4 s⁻¹ and the field by 1 Hz per unit.

For each encoding use the full-precision signal and coils to acquire
the data once per differentiated call. Add one fixed realization of
complex Gaussian noise, normalized to the noiseless k-space norm at the
nominal controls divided by 20 or 80. The noise draws are paired across
the storage choices and budgets. Different signal-to-noise ratios use
the same random direction. They measure sensitivity to scale, without
providing a population estimate of bias.

* **Cartesian** uses a unitary centered Fourier transform.
* **Non-Cartesian** jitters each frequency coordinate by up to 0.15 grid
  units. Direct NUFFT uses tolerance 10⁻⁶ and oversampling two.
* **Subspace** mixes the three echo coefficients into five Cartesian
  frames with three orthonormal rows of a complex DFT.
* **Off-resonance** composes that subspace with non-Cartesian sampling
  and a known echo-dependent spatial phase ramp before encoding.
  The ramp uses 18(x − y) Hz for coordinates in [−1, 1]. It models
  phase at the echo, without intrareadout field evolution.

Weights vary from 0.65 to 1. Sampling is dense to isolate small precision
changes from ill-conditioning. BF16 rounds each real and imaginary map
component independently. The simulation always retains the original
maps. Only the reconstruction may use the rounded copy. This isolates a
storage choice, and does not imply halving the memory of the full
program. No kernel specialization was added.

For fixed reconstruction operator B and data y, solve
(BᴴB + 0.06 I)x = Bᴴy with a zero start. Implicit CG allows 80 steps,
checks each step and requests relative tolerance 10⁻⁷. The library floors
this at single-precision epsilon. For each voxel estimate R₂* by the
negative slope of log magnitude against time with an intercept. Estimate
the field by the principal phase of the last echo times the conjugate of
the first, divided by 2π times their 20 ms separation. Refuse nonfinite
values, magnitudes below 0.05, or phase within 0.1 rad of the branch cut.
This is a fixed local branch. Wrapped fields outside the unambiguous
range require another model.

The downstream scalar is the spatial mean of (R₂*/25)² + (field/8)².
Each call computes one fit, one real reverse gradient and both columns
of the 2 × 2 Hessian by reverse over reverse. The controls affect the
simulation, while reconstruction maps, weights and regularization stay
fixed. Changes in a precision selector are outside the derivative.

## Independent checks

The [small reference](../../bench/test_phase_response.py) uses a separate
5 × 5 grid, a different seed and SNR 30. It builds all eight explicit
complex128 encoding matrices, with the original or explicitly rounded
coil values. Direct Fourier sums, complex exponentials, a pseudoinverse
of the log-fit design and the ratio of terminal echoes give independent
signal, acquisition and readout calculations. Compare the actual
forward and adjoint actions to the matrix and its conjugate transpose.
For two steps, project onto span(b, Kb) where K is the shifted normal
and b the right side. For the stationary solution use a dense solve.
Check image, gradient and Hessian relative errors below 2 × 10⁻⁵,
2 × 10⁻⁴ and 3 × 10⁻⁴ respectively. Test the reference Hessian action
by centered gradient differences along (1, −0.7), halving the step from
0.2 through 0.025. Each error must drop by a factor below 0.31 and the
last must lie below 2 × 10⁻⁵. Check symmetry and a converged unroll
separately. The branch and zero-magnitude tests must refuse evaluation.

The implementation check in `certify_solution` applies the hypotheses of
[Sensitivities.lean](../../verification/MriVerification/Sensitivities.lean)
on this fixed finite-dimensional system. For K = BᴴB + sI, s > 0
proves a lower bound s on the realified quadratic form. Check Hermitian
eigenvalues and the `residual_bound` consequence s‖x − x*‖ ≤ ‖Kx − b‖
on the actual computed x against the independently formed matrix.
With the acquisition at full precision, analytically differentiate the
complex exponential for both controls to form D = ∂b. Compare the real
pairing of K⁻¹D with an arbitrary cotangent w against Re(DᴴK⁻ᴴw) and
the actual CPU pullback. This exercises the tangent and adjoint solve
identities with the sign convention of Kx − b = 0. The independent
second-order check only covers the specified smooth compositions. It
does not extend the Lean proof to floating-point differentiation.

The [separate response checks](solver-responses.md) cover trainable
calibration, rank loss, weak conditioning, nonunique roots, changing
active sets and nonconvergence. [Non-Cartesian fitting](gauss-newton-steps.md#cpu-comparison-on-a-common-objective)
covers trainable maps, weights, basis and trajectory with residual
curvature. These use different mathematical assumptions.

## Stable finite products

On a 7 × 7 development problem at SNR 30, the 14-step unroll could return
finite primal and gradient outputs but NaN Hessian entries under
Cartesian, subspace and off-resonance encoding in **both** storage modes.
The normal residual had already fallen below 2 × 10⁻⁷. Differentiating
a ratio of tiny residual products twice can overflow in intermediate
float32 arithmetic. [The finite CG path](../../src/mrlang/_cg_steps.py)
now widens the two scalar divisions and casts the quotients back to the
working type. Images, vectors and inner products retain their dtypes.
All eight cases then gave finite Hessians. This preserves rejection of
zero or nonfinite residual products and nonpositive curvature. It cannot
recover information lost to underflow in the inner products.
[Regression tests](../../src/tests/test_cg_steps.py) use the homogeneity
of the squared output norm, checkpointed and direct reverse mode,
two steps with a 10⁻¹⁰ right-side scale and 14 steps on an ordinary
diagonal system.

## Reproduction

Use the CPU x86-64-v4 libraries with the native runtime, lines, solver
and NUFFT modules. The recorded run used Linux, Xeon Platinum 8573C,
Python 3.12.14 and PyTorch 2.16.0+cpu. The source derives from
a6f62428 with the scalar fix in #980. The development libraries use
[unoptimized solver wrappers](solver-delivery.md#installed-execution).
Set MRLANG_KERNELS to the directory of the built modules.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_HALVES=0 MRLANG_WISDOM=0 MRLANG_JIT=0
taskset -c 2 python -m bench.phase_sweep > /tmp/phase-response.jsonl
python -m pytest -q bench/test_phase_response.py src/tests/test_root_response.py src/tests/test_echo_curvature.py
```

The [sweep](../../bench/phase_sweep.py) shuffles all combinations with
a fixed seed. Each runs in a separate child forked after imports and
before device library calls. Setup includes phantom creation, construction
of both operators and noise calibration. First use and five warm calls
time the complete synchronous CPU pipeline including both Hessian
columns. The Linux process peak through those calls includes imported
libraries, source and packed data, autograd intermediates and allocator
retention. Report the pre-run high water separately. A second run after
the measured interval uses a counting callback for every normal operator.
These are replay counts. Different rounding in fused native kernels may
alter the exact stopping iteration. A second memory setting supplies
8 MiB to `mr.memory`, an operator workspace allowance, with no restriction
on process RSS. All data stay on one host. No transfer or distributed
steps are required. Other builds and measurements ran concurrently, so
timings describe these trials and do not establish a speed advantage.

## Measurements

The [64 raw records](data/phase-response.jsonl) cover both SNRs, both
grids, all four encodings, two budgets and two storage modes. Each row
reports the maximum drift for that encoding across the eight paired
comparisons. Phase, field and relaxation differences use RMS. Image,
gradient and Hessian differences use relative norms.

| Encoding | Image | Phase rad | R₂* s⁻¹ | Field Hz | Gradient | Hessian |
|---|---:|---:|---:|---:|---:|---:|
| Cartesian | 0.0008468 | 0.000505 | 0.007077 | 0.001102 | 8.129e-06 | 1.533e-05 |
| Noncartesian | 0.0008652 | 0.00053 | 0.01197 | 0.002046 | 8.646e-06 | 1.061e-05 |
| Subspace | 0.0008441 | 0.000504 | 0.005279 | 0.0008853 | 9.059e-06 | 9.595e-06 |
| Off resonance | 0.0008536 | 0.0005144 | 0.01027 | 0.001715 | 1.197e-05 | 2.091e-05 |

The following are ranges against known truth across both grids, all
encodings and both budgets. Bias is the signed spatial mean on one
scan. RMSE is over the same grid.

| SNR | Storage | Image relative | Phase RMS rad | Rate bias s⁻¹ | Rate RMSE s⁻¹ | Field bias Hz | Field RMSE Hz |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | FP32 | 0.0827 to 0.1101 | 0.0147 to 0.0236 | -1.4410 to 1.0999 | 1.1386 to 2.1209 | -0.0410 to 0.0584 | 0.1673 to 0.2912 |
| 20 | BF16 | 0.0828 to 0.1101 | 0.0148 to 0.0236 | -1.4410 to 1.0998 | 1.1389 to 2.1209 | -0.0409 to 0.0583 | 0.1673 to 0.2912 |
| 80 | FP32 | 0.0803 to 0.1083 | 0.0054 to 0.0161 | -1.4163 to 1.1414 | 0.3727 to 1.6472 | -0.0462 to 0.0569 | 0.0675 to 0.2177 |
| 80 | BF16 | 0.0803 to 0.1084 | 0.0055 to 0.0161 | -1.4164 to 1.1414 | 0.3727 to 1.6473 | -0.0462 to 0.0570 | 0.0675 to 0.2178 |

For each row below, take medians of setup, first use and the per-process
warm median across the two SNRs and two budgets. Report the largest
peak. The count is the sum of normal applications across six solves
during replay of one gradient and Hessian evaluation.

| Grid side | Encoding | Storage | Setup ms | First ms | Warm ms | Peak MiB | Replay count |
|---:|---|---|---:|---:|---:|---:|---:|
| 17 | Cartesian | FP32 | 862.5 | 160.3 | 34.8 | 238.3 | 54 |
| 17 | Cartesian | BF16 | 1653.8 | 203.0 | 82.3 | 238.3 | 54 |
| 17 | Noncartesian | FP32 | 1207.6 | 544.4 | 468.0 | 239.1 | 71 |
| 17 | Noncartesian | BF16 | 744.2 | 246.5 | 242.0 | 239.1 | 71 |
| 17 | Subspace | FP32 | 1181.6 | 215.4 | 40.0 | 240.2 | 48 |
| 17 | Subspace | BF16 | 1486.5 | 112.6 | 34.9 | 240.2 | 48 |
| 17 | Off resonance | FP32 | 706.9 | 364.6 | 254.3 | 241.7 | 60 |
| 17 | Off resonance | BF16 | 609.8 | 216.2 | 225.7 | 241.8 | 60 |
| 48 | Cartesian | FP32 | 635.2 | 116.8 | 69.2 | 241.3 | 54 |
| 48 | Cartesian | BF16 | 847.5 | 124.9 | 78.8 | 241.4 | 54 |
| 48 | Noncartesian | FP32 | 1341.9 | 1795.1 | 1422.4 | 241.9 | 72 |
| 48 | Noncartesian | BF16 | 687.4 | 1180.2 | 893.3 | 241.9 | 72 |
| 48 | Subspace | FP32 | 653.7 | 112.7 | 65.5 | 243.0 | 48 |
| 48 | Subspace | BF16 | 1537.0 | 142.8 | 82.0 | 243.2 | 48 |
| 48 | Off resonance | FP32 | 754.4 | 1103.0 | 1464.0 | 245.2 | 60 |
| 48 | Off resonance | BF16 | 639.1 | 1252.4 | 1040.2 | 245.4 | 60 |

## Decisions

* **Retain the distinction between an accurate output and an accurate
  equation solve.** All 32 compact results passed the paired output and
  sensitivity gates. Their maximum additional rate error was 0.012 s⁻¹
  and maximum phase error 0.000531 rad. Across all 64 calls the largest
  relative residual in the actual equation was 2.02 × 10⁻⁷. Evaluating
  compact results against the original equation gives residuals from
  7.46 × 10⁻⁴ to 1.09 × 10⁻³. **None** qualifies for the original
  equation at the same 3 × 10⁻⁶ limit. Preserve the wide operator or
  correct and verify against it when the residual is contractual.
* **Check convergence of the derivative itself.** Against the implicit
  product, the two-step gradient differed by up to 11.93% and the
  Hessian by up to 2.24%. After 14 steps the largest differences were
  below 3 × 10⁻⁷ and 4 × 10⁻⁷ respectively. Each of the 64 runs used
  zero JIT compilations.
* **No consistent speed or peak-memory win.** BF16 was faster in 18 of
  32 pairs with a median warm time ratio of 0.908. Setup and contention
  varied substantially. Before setup the child peak was about 164 MiB.
  With the default allowance the maximum peaks were 245.2 and 245.3 MiB
  for FP32 and BF16 respectively. Under 8 MiB they were 245.1 and
  245.4 MiB. The smaller operator allowance need not bind every grid.
  No device conclusions follow from these CPU trials.

## CUDA handoff for #294 M2 and M4

Use the installed wheel and a matching CUDA PyTorch build. Run from the
checkout for the bench module. Verify that CUDA and the matching solver
and formula libraries load first. Missing CUDA or skipped CUDA tests are
an incomplete run.

```sh
export MRLANG_JIT=0 MRLANG_WISDOM=0
python -c 'import torch; from mrlang import _runtime, _formula; assert torch.cuda.is_available() and _runtime.solver_library("cuda") and _formula.formula_library("cuda")'
python -m pytest -q -rs src/tests/test_{cg_steps,func_cg,gauss_newton_steps,encoded_echo_steps,implicit_echo,root_response,proximal_curvature,signal_curvature,stationary_signal}.py bench/test_phase_response.py
python -m bench.phase_sweep --device cuda > phase-device.jsonl
```

The test oracles run dense double calculations on the host. Require
relative errors below 6e-6 for forward and adjoint actions, 2e-5 for
images, 2e-4 for gradients, 3e-4 for Hessians and 3e-5 for symmetry in
the small pipeline. Check the derivative pairing and independent
step-size sweep. A non-default stream exercises finite CG replay.
Finite and stationary responses are separate targets. Checkpointing
recomputes prescribed inner steps under ordinary reverse autograd.
Mutation checks cover versioned inputs and tracked operator weights.
Custom callback state and captured tensors must stay fixed. Stationary
signal products require supported smooth equations, matching devices,
enough formula registers and successful curvature and residual checks.
A rejected branch does not establish a derivative.

Require 64 distinct size, encoding, SNR, storage and budget combinations
and no compilation (`total_jit == 0`). Each fresh process checks relative
residual below 3e-6 and Hessian asymmetry below 1e-4. Apply the existing
`LIMITS` to storage drift and the 14-step comparison. Report the two-step
difference independently. For 14 steps and checkpoint interval four,
compare every output to ordinary finite execution at atol 3e-5 and
rtol 3e-4. Record original-system residuals, bias, RMSE and derivative
errors as well as setup, cold and five synchronized warm timings. Compare
median time and incremental peak allocation for each finite policy.
`steps` counts normal requests in a separate implicit callback replay.
`normal_calls` counts finite normal evaluations including recomputation.
Neither counts physical kernel launches. Report allocated and reserved
CUDA memory and host RSS separately. The 8 MiB limit is the MRLang
working budget, excluding framework allocations and retained autograd
state. No throughput win is assumed. The performance and allocator
measurements need a physical card.
