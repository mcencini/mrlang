# Matrix-free MRI least squares (#290, #259)

Use the acquisition data directly. For example, with a square-root sample
weight W, encoding E and data y, solve ||W(E x − y)||² + λ ||x||².

```python
import mrlang as mr

fit = mr.least_squares(W @ E, W(y), method="auto", damp=lam**0.5)
if not fit.converged:
    raise RuntimeError(f"normal residual {fit.normal_residual:g}")
image = fit.x
```

The two explicit calls are `mr.lsqr(A, b, damp=d)` and
`mr.lsmr(A, b, damp=d)`. They pin the method. Here A = W E, b = W y
and d is the nonnegative damping coefficient. No weight, constraint,
damping or preconditioner is inferred. A shifted normal right side by
itself does not specify these data. The existing shifted solver and CG
retain their original interfaces and never switch to a least-squares method.

The scope is one fixed complex64 acquisition with the exact output shape,
in host memory or on an NVIDIA card together with the encoding. Examples
include dense Mix, coil sensitivities, diagonal
sampling, FFT and direct NUFFT without a Toeplitz approximation.
Use a rebuilt solvers library. There is no warm start,
general constraint handling or batching over extra dimensions.
See [On a card](#on-a-card) for what differs there.

## Selection and stopping

The native loop binds the forward and adjoint programs once. Each step
extends a Golub–Kahan bidiagonalization. The rotations follow Paige and
Saunders (LSQR, 1982) or Fong and Saunders (LSMR, 2011). Three vector
passes a step update a bounded set of buffers. They keep βu and αv as the
recurrence leaves them, so that no pass only divides by a norm. No normal
matrix is assembled.
The zero start gives the minimum-norm convention in exact arithmetic
for undamped singular problems. Finite precision may lose orthogonality.

Every `check` steps look at the normal residual that the recurrence carries:
|ζ̄| for LSMR, φ̄ α |c| for LSQR. Once it is at most twice the tolerance, at
breakdown and at the iteration cap, recompute
r = A x − b and g = Aᴴ r + d² x from the original programs. Only these
decide. The result
reports both norms and requires ||g|| ≤ tol ||Aᴴ b|| for convergence.
CG and direct solves are measured by the same code around them (`measure` in
`runtime/least_squares.h`), with one array of samples beside the data.
A stationary zero start returns immediately. Each check costs another
forward and adjoint pair. Nonconverged results remain explicit.

Auto prefers LSMR because it minimizes the normal residual over the
current Krylov subspace in exact arithmetic. LSQR minimizes the augmented
residual and saves one image. For n image and m data entries, LSQR holds
8(4n + 2m) bytes and LSMR holds 8(5n + 2m). Auto selects LSQR if only
it fits `max_state_bytes`. An infeasible request raises before allocating
the vectors. The budget includes x and excludes the input, any input
layout copy, operator scratch, weights and metadata. This is a state
budget, with no prediction of wall time or total peak memory.

## Controlled CPU comparison

Run `PYTHONPATH=src python src/tests/bench_least_squares.py` with the
rebuilt module. On a seeded 48 × 24 complex Mix with tolerance 1e-5,
check interval 5 and 100 steps maximum, these are total forward and
adjoint products including right-side preparation and internal checks.
CG uses a counted callback for Aᴴ(A x), so timings would be misleading.

| Nominal condition | d | CG | LSQR | LSMR |
| --- | --- | --- | --- | --- |
| 10 | 0 | 71 | 85 | 73 |
| 10 | .01 | 71 | 85 | 73 |
| 1,000 | 0 | 191 | 205 | 145 |
| 1,000 | .01 | 101 | 121 | 109 |
| 100,000 | 0 | 71 | 85 | 85 |
| 100,000 | .01 | 51 | 61 | 61 |

CG held 960 bytes including its right side, LSQR 1,536 and LSMR 1,728.
All 18 passed an independent complex128 normal-residual check. At 100,000
without damping, all three differed by about 97% from the complex128 SVD
solution. At d = .01 the errors against the corresponding damped solution
were 0.33–0.36%. A small normal residual alone gives little protection
against ill-conditioning. Changing d changes the reconstruction objective
and always requires an explicit request.

## Implicit derivatives in the acquisition data (#290, #294)

For a fixed Cartesian, local or direct NUFFT encoding and positive damping, pass
`implicit=True` to differentiate the converged solution. For example,

```python
y = y.detach().requires_grad_()
fit = mr.lsmr(E, y, damp=0.1, implicit=True)
gradient, = torch.autograd.grad(fit.x.abs().square().sum(), y)
```

With J = (Aᴴ A + d² I)⁻¹ Aᴴ the forward tangent is J δb. The adjoint
Jᴴ = (A Aᴴ + d² I)⁻¹ A follows by multiplying both sides by the two
shifted matrices. Both are invertible because d > 0. The reverse pass
therefore solves the same least-squares problem with Aᴴ as its encoding.
This also gives repeated reverse derivatives through nonlinear losses.
No iteration history is retained. The derivative describes the unique
minimizer, independently of the precise iteration where the solve stops.

Each call reuses the selected method and enforces the same tolerances,
iteration limit and state cap. The reverse solve swaps image and data
sizes. In implicit mode both structural auto and tuning select a method
that fits the larger of the two state requirements. Explicit LSQR and
LSMR check the cap when each solve starts, so a backward call can still
fail after a successful primal. Nonconvergence
raises even for the primal in implicit mode. Statistics describe only
the original solve. Keep the encoding fixed through all derivatives.

For radial data use an unbatched direct NUFFT or a direct SENSE
encoding with a shared trajectory and fixed full-precision coil maps.

```python
# maps has shape (coils, height, width), traj has shape (spokes, samples, 2)
A = mr.NUFFT(traj, maps.shape, toeplitz=False) @ mr.Coils(maps, maps.shape[1:])
plan = mr.tune_least_squares(A, data.detach(), damp=0.8, cotangent=image_grad.detach())
image = plan.solve(data).x
```

Fixed sample weights are supported. The backward solve uses the paired
adjoint and the same damping. Replacing or writing the trajectory, coil
maps or internal sample weights invalidates a tuned plan and any
outstanding backward pass. Arbitrary transform batches are excluded.

Supported interfaces are PyTorch autograd and forward AD. Trainable
weights, trajectory derivatives, torch.func transforms and derivatives of
truncated LSQR or LSMR iterations remain outside this contract.

## On a card

Data and encoding on a CUDA device are solved there by the same loop. The
rotations run on the card too, as one short launch a step, and the host
waits only every `check` steps. A breakdown between two looks changes
nothing more in x, so the count of steps can be up to `check` − 1 higher.

- **CG** is `mr.cg` on the operator's own normal product `A.N`. Its kernels
  go from image to image and hold no array of all coils' samples, which LSQR
  and LSMR need twice. Structural auto with `allow_normal=True` and positive
  damping therefore takes CG where no direct reduction applies.
- **Direct** solves one small system in each thread of the card, all in one
  launch, from the Gram matrix to the check of the rounded answer. It is the
  processor's code (`runtime/small.h`) in the same complex128. A system of
  at most eight unknowns that shares its matrix with no other needs no memory
  beside the thread's own. Others work in batches, in as much memory as the
  data take, or 16 MiB, and at most half of what is free.
- **Tuning** is the processor's too (`runtime/common/choice.h`). It times whole
  solves, which end when the host has read their residuals. `trial.peak_bytes` is the most memory a timed solve took beside
  the encoding and the data, from PyTorch's counter. An exported policy
  names the card and is refused on another.

The card's code is tested on a processor (`test_solver_kernels_on_host.py`).
No time on a card is given here yet.

## Opting into direct reductions and CG (#259)

For a fixed, positively damped CPU problem, authorize normal equations
when choosing a solver with

```python
fit = mr.least_squares(A, b, method="auto", damp=0.5, allow_normal=True)
print(fit.method, fit.reason, fit.converged, fit.state_bytes)
```

The existing default keeps selection between LSQR and LSMR. A request
for any of `"direct"`, `"cg"`, `"lsqr"` or `"lsmr"` pins that algorithm.
The first two require positive damping. Undamped auto keeps the original
pair. No shift is added to obtain eligibility.

The selector uses structure and vector storage. It makes no wall-time
prediction. With n image entries and m acquisition entries it applies
these rules in order.

1. With no state cap, prefer a verified direct reduction from the
   [shifted solver](shifted-choice.md). These include pointwise coil
   power, unitary Fourier coordinate changes, regular SENSE alias groups
   and independent dense Mix blocks. For a bare dense Mix and its adjoint, form the smaller Gram
   matrix on either side of the encoding. A wide M uses Mᴴ(MMᴴ + d²I)⁻¹b.
   The adjoint solve uses the same small dimension, transposing only
   individual tiles. Automatic Cholesky requires the factor dimension
   to fit the iteration limit. Mix with an FFT still requires at most
   as many columns as rows. A state cap continues to exclude direct.
2. For primal-only solves consider CG for m ≥ 2n, where keeping one fewer acquisition vector
   saves at least a quarter of LSQR state. Also use CG if LSQR exceeds
   the cap and CG fits, including in implicit mode. Bind A and Aᴴ once as successive programs. The
   original right side Aᴴb becomes the initial residual, giving 8(4n+m)
   bytes of vector state including the intermediate data vector.
3. Otherwise prefer LSMR and then LSQR as described above. If no eligible
   solver fits, raise before allocating the solver vectors.

Direct reports the solution, image residual and data residual sizes
together. Local factors, coordinate changes and operator workspace are
extra. With a state cap, auto excludes direct and a pinned direct request
raises. A solver-state cap does not bound process peak memory.

Direct and CG solve (AᴴA + d²I)x = Aᴴb. Both count right-side formation
and a final forward and adjoint check of the original residual. Direct
reports zero iterations. CG tests its recursive residual periodically,
targeting half the requested tolerance with a single-precision epsilon
floor to allow for rounding drift. Only the recomputed
normal residual at the user's tolerance determines `converged`. No
algorithm is substituted after a failed solve.

The test `test_budget_boundaries_and_pins` uses the same complex 5 × 4
Mix and data at d = 0.5. Uncapped auto selected direct. Caps of 240,
208 and 168 bytes selected LSMR, LSQR and CG respectively. All four
agreed within the tested tolerance. A cap of 167 bytes was rejected.

### Direct Cartesian SENSE on a regular product grid

For fixed CPU `Sampling @ FFT @ Coils` or the same product with a
fixed `Diagonal`, use `method="direct"` or let `allow_normal=True`
include this candidate. The sampling mask must be a Cartesian product
of complete regularly spaced lines. On each transformed image axis i,
of length rᵢ mᵢ, keep one residue class modulo rᵢ. A stride of one
keeps the entire axis. Require identical sampling support for every
coil and batch entry, full sampling on untransformed axes and no coil
FFT. Real signs and complex phases may vary at each acquired sample.
The acquired magnitude must be finite, positive and constant per coil
across the whole grid, including batch entries. Supply the actual
weighted data as usual.
Either FFT direction and both centering conventions work.

The alias group size R is the product of the strides, so 2 × 3
sampling requires six columns. Require 2 ≤ R ≤ 8, at least R coils,
positive damping and no state cap. Automatic selection and tuning
also require R ≤ `iters`. A simpler diagonal reduction takes precedence
where eligible. Spatially coupled regularization falls outside this
objective.

The solver infers candidate strides and starting positions from the
projection of the support onto each transformed axis. It then verifies
that each acquired entry has the required magnitude and that the
number of nonzeros equals the size of the grid. Broadcast axes count
once. For complex64 weights it compares squared magnitudes as sums
of two doubles in blocks of at most 65,536 entries, as in the
[shifted solver](shifted-choice.md). This accepts 3+4i and 5i, yet
distinguishes 1 from 1+2⁻⁴⁰i even though both magnitudes round to
one in double precision. This is an exact eligibility test. Phase
factors generated in finite precision can have unequal magnitudes.
Missing samples, extra calibration lines, mixed coil offsets and
shears also fail this test.

Write P for the binary mask and F for the unitary transform. Let sᵢ be
the retained frequency modulo rᵢ relative to zero, negated for an
inverse FFT. At sampled frequencies the copy displaced by jᵢ mᵢ
samples along each axis has relative phase

    q(j) = exp(−2πi Σᵢ sᵢ jᵢ / rᵢ).

As in [regular undersampling](regular-undersampling.md), the Fourier
sum factors across axes and vanishes if two sites differ modulo mᵢ
on any axis. Within each group, FᴴPF averages the R phase-adjusted
entries and multiplies copy j by the conjugate of q(j). Packing the
copy indices in row-major order gives one column per copy, using the
same order for the coil maps, phases and image cotangent.

Let D denote the actual sample weights, G the positive diagonal of
per-coil magnitudes and Q the diagonal with entries qⱼ. Then DᴴD = G²P
and G commutes with the spatial transform. With coil maps as columns
of M, let v be copy zero of FᴴDᴴb and K = (GM)ᴴ(GM)/R + d²I. Solve
for Qx and return x = QᴴK⁻¹Mᴴv. For a cotangent g the reverse solve
computes MK⁻¹Qg, distributes 1/R of it to each copy with its conjugate
phase, and applies DF. Sample phases therefore matter to both
directions even though they cancel from K.

The solver scales the coil rows as it reads them, avoiding a
second array of rounded weighted maps. In the forward projection it
uses (GM)ᴴG⁻¹v = Mᴴv. In reverse it divides out G before rounding
the projected solution and checks the rounded result in the weighted
coordinates. Binary masks skip these scaling steps. A nonzero
offset uses R phase values. The result reason reports phase correction.
With all offsets zero the phase operations are skipped.

The right side of the whole problem, Aᴴb, already holds QᴴMᴴv, a copy per entry.
The solve starts from it, without a second FFT of the samples or an array of coil
images. It is in single precision, whose rounding K⁻¹ amplifies by up to 1/d² instead
of 1/d. Where d² is at most 2⁻¹¹·⁵ of the largest diagonal entry of a site's Gram, all
sites start from the coil images v instead.

Positive damping makes K invertible even with repeated columns.
The solver of the small systems (`runtime/small.h`) uses complex128 Cholesky
or, for a weak shift, singular values, including the divisor R in both paths.
It finds the maps, data and image of a group by their addresses, copying none. Both directions check the
original equation after rounding. Besides the usual residual checks,
the forward reduction with a weak shift applies FᴴDᴴ to the data and the reverse applies
DF to a full coil buffer. Solver vector counts exclude these temporaries. Any state cap excludes direct.

`test_least_squares_aliases.py` compares solutions, gradients and
Hessian products with independent complex128 matrices, checks a weak
shift with duplicate columns and rejects unsupported variants.
The dense checks cover both FFT directions, both centering conventions
and offsets at strides 2, 3, 4, 5 and 8. Product tests include
2 × 3 sampling, two separated axes of a volume, 2 × 2 × 2 sampling and
a batch of images sharing maps. Loading a policy against a
different sample offset fails the encoding check.
The tuner allows a compact mask to acquire an unmodified expanded copy
on first use and rejects writes to either representation on replay.

One Linux CPU run used eight smooth coils, damping 0.1 and tolerance
1e-5. Columns report median complete solve time in ms / process peak
RSS in KiB. Each fresh process warmed up once then solved seven noisy
acquisitions, rebuilding the factors in each direct call. Peak RSS
includes initialization and residual checks. The host was shared, with
one pinned thread per run on Xeon Platinum 8573C, PyTorch 2.16.0+cpu,
a focused CPU build and JIT enabled. Small RSS differences are
inconclusive. Times apply only to this setup.

| Shape and R | Direct | CG | LSQR | LSMR |
|---|---:|---:|---:|---:|
| 64², 2 | 15.43 / 299792 | 22.26 / 297368 | 24.14 / 297040 | 25.59 / 296768 |
| 128², 4 | 45.96 / 306480 | 75.95 / 305244 | 114.65 / 302020 | 81.87 / 302356 |

Median iterative counts were 15 and 25 respectively. Recomputed relative
normal residuals stayed below 3.07e-6 for all methods and 1.41e-7 for
direct. To reproduce from the repository root on Linux, run

```sh
for size_stride in '64 2' '128 4'; do
  for method in direct cg lsqr lsmr; do
    PYTHONPATH=src taskset -c 2 python src/tests/bench_least_squares_aliases.py "$method" $size_stride
  done
done
```

For a separate offset run, append `--offset 1` to the 128² R = 4
command for each method. With the same CPU setup, the following
measurements include rebuilding the factors. Direct used zero
iterations. Compare within this run since shared-host load can vary.

| Method | Median ms | Median iterations | Worst relative normal residual | Peak RSS KiB |
|---|---:|---:|---:|---:|
| Direct | 41.96 | 0 | 1.67e-7 | 306508 |
| CG | 48.18 | 30 | 8.09e-7 | 303936 |
| LSQR | 59.49 | 25 | 9.26e-6 | 301628 |
| LSMR | 90.48 | 25 | 6.61e-6 | 301272 |

#### Multi-axis measurements

For two-axis masks with offset one on both axes, the paired benchmark
rotates all four solvers on the same eight noisy acquisitions after a
warmup. Each method occupies every position twice. Each timing includes
setup and the solver's residual check. An additional check using the
original A and Aᴴ runs outside the timer. These observations are from
the same development environment as above, pinned to one CPU on a
shared host with concurrent jobs and CPU quota throttling. They do
not establish a representative speedup. Isolated runs for RSS showed
large wall-time variation, so only the paired times are reported.

| Grid, strides | Method | Median elapsed / CPU ms | Median steps | Peak RSS KiB |
|---|---|---:|---:|---:|
| 64², 2 × 2 | Direct | 21.15 / 21.16 | 0 | 301528 |
| | CG | 121.86 / 121.87 | 25 | 297548 |
| | LSQR | 134.44 / 134.44 | 25 | 297468 |
| | LSMR | 118.37 / 118.38 | 20 | 297472 |
| 96², 2 × 3 | Direct | 26.13 / 26.14 | 0 | 305792 |
| | CG | 146.79 / 146.80 | 30 | 300932 |
| | LSQR | 180.44 / 180.33 | 30 | 300348 |
| | LSMR | 173.98 / 172.61 | 30 | 300248 |

All recomputed relative normal residuals were below 9.64e-6 and
direct stayed below 1.97e-7. Process peak RSS includes initialization,
operator work and measurement buffers. Reproduce the two paired runs
as follows. Replace `paired` with each method name in its own process
for RSS.

```sh
PYTHONPATH=src taskset -c 3 python src/tests/bench_least_squares_aliases.py paired 64 2 \
  --offset 1 --second-stride 2 --second-offset 1
PYTHONPATH=src taskset -c 3 python src/tests/bench_least_squares_aliases.py paired 96 2 \
  --offset 1 --second-stride 3 --second-offset 1
```

#### Weighted product grids and calibration

Append `--weighted` to each paired command above for coil gains
9/16 through 16/16 and a four-phase cycle along the second axis.
Replacing `paired` with `tuned` then compares the structural
choice with a policy calibrated in eight rounds on clean data.
Both policies see eight matched noisy acquisitions in alternating
order after a warmup. The benchmark checks the original shifted
equation outside each timed solve.

| Grid, strides | Direct ms | CG ms | LSQR ms | LSMR ms | Selected | Calibration ms | Auto / replay ms |
|---|---:|---:|---:|---:|---|---:|---:|
| 64², 2 × 2 | 18.68 | 13.63 | 17.02 | 15.98 | CG | 574 | 16.94 / 12.97 |
| 96², 2 × 3 | 32.22 | 35.94 | 36.71 | 38.12 | Direct | 1237 | 22.22 / 20.87 |

These are separate paired and replay measurements on the same shared
CPU host as above. Times are medians except for total calibration.
All recomputed relative normal residuals were below 5.48e-6.
At 64² the difference in replay medians suggests roughly 145 solves
to recover calibration. At 96² both policies chose direct, so there
is no evidence of a benefit from tuning there. Timing variation across
runs limits extrapolation.

## Timing repeated CPU solves

When the same fixed encoding will serve many similar acquisitions, measure
the eligible methods on representative data once. Tuning is explicit.

```python
plan = mr.tune_least_squares(A, representative, damp=0.5, allow_normal=True)
print(plan.method, plan.reason, plan.tuning_ns)
for trial in plan.trials:
    print(trial.method, trial.median_ns, trial.iterations, trial.rejection)
fit = plan.solve(next_acquisition)
```

The structural policy above supplies the baseline. Its eligibility rules
also govern timing, including the opt-in for normal equations, positive
damping for CG and direct, and the solver-state cap. Tuning is restricted
to fixed, untracked complex64 data. A stationary zero start has no
representative iteration cost and is rejected.

The candidates, their order, the clock, the check intervals, rejections and
the decision are C++ (`runtime/common/choice.h`), which calls back for each
whole solve. Each method gets a warmup and then five rounds by default (3 to 31
configurable). A private seeded shuffle changes order each round. Each
sample includes a complete call, with setup, any local factorization,
iterations and the original residual check. Every warmup and timed
solution must converge to qualify. A numerical failure removes that
method. The plan retains timings, iteration counts and relative normal
residuals for successful timing samples. A rejection takes precedence
over any earlier samples. Unexpected implementation errors propagate.

To displace a converged baseline, a candidate needs a lower median, wins
in at least three quarters of paired rounds and a strictly lower total
time over those rounds. These guards offer no statistical guarantee.
A rare slow call can veto a change. The lowest median among qualifying
challengers wins. If the baseline failed, use the lowest converged median.
If none converge, raise. Calibration cost includes rejected trials and
warmups. A saving per acquisition must cover this cost over future uses.

The plan pins the method and numerical settings. It retains the operator,
with no cached images or factorization. It checks CPU thread count,
explicit memory budget and PyTorch weight versions before each solve.
Replay and implicit backward also check source tensor identity. A new
weight can have the same version counter as the original. Construct a
fresh operator when replacing weights or a trajectory and retune any
plan. Keep the operator fixed. Modifying storage outside
PyTorch or changing system load can invalidate timings. Retune when the
acquisition distribution changes. A replay that misses the target raises
and never silently changes methods. Existing auto and pinned calls have
no tuning overhead.

### Saving a choice across processes

Save the numerical settings as JSON, then reconstruct the same fixed
CPU encoding in the receiving process. Loading does no timing.

```python
import json

plan = mr.tune_least_squares(A, data, damp=0.5, rounds=5)
saved = json.dumps(plan.export(), allow_nan=False)
restored = mr.load_least_squares_plan(A, json.loads(saved))
result = restored.solve(next_data)
```

Use trusted, unmodified settings. Version 1 records the method, damping,
tolerance, iteration limit, check interval, state cap, derivative mode,
CPU thread count and explicit memory budget. The encoding signature
includes factor order, shapes, adjoint directions, transform settings
and content digests of the source tensors. Export and load read the
weights once and may copy noncontiguous sources. Subsequent solves use
the usual tensor identity and version checks.

The caller supplies the operator and data. The file contains neither
their values nor calibration timings. Keep the same implementation and
CPU settings. A different machine may run the pinned algorithm at a
different speed or round differently. The policy pins solver choices,
without pinning low-level kernels or promising bitwise agreement.

### CPU timing check

Run `PYTHONPATH=src python src/tests/bench_least_squares_tune.py` with
optimized native kernels. Two fresh processes pinned to one CPU used
seven calibration rounds and 15 paired noisy acquisitions per problem.
The table reports each run in order. Positive median savings mean the
plan was faster than structural auto, before paying for calibration.

| Problem | Auto | Tuned | Calibration (ms) | Median paired savings (µs) |
| --- | --- | --- | --- | --- |
| 12 × 6 Mix | direct | LSQR / LSMR | 30 / 44 | 569 / 630 |
| 32² Cartesian | direct | LSQR / direct | 41 / 31 | 151 / −324 |
| 32² weighted | CG | CG / LSMR | 42 / 34 | 429 / 441 |
| 32² radial | CG | CG / CG | 262 / 340 | −174 / 1009 |

Mix would repay calibration after roughly 53 and 71 similar solves at
these medians. On every imaging problem the middle half of paired
differences spanned zero in both runs, even when comparing the same
method. These measurements do not establish an imaging speedup.
All 240 solves passed an independent normal residual check at 1e-5,
with a maximum relative residual below 5.12e-6.

### Choosing when to check convergence

Pass `check="auto"` to `mr.tune_least_squares` to time residual check
intervals alongside methods. Integer intervals stay fixed, including
the default of five. Each interval has its own warmup, paired samples
and rejection status in `plan.trials`. Replay uses `plan.check` with
the same tolerance and iteration limit.

The five-step warmup supplies a rough iteration count. For LSQR and
LSMR, a check costs another forward and adjoint. If the first check
already passes, try checking every step to avoid unnecessary iterations.
If the solve needs over ten iterations, try checking every ten steps
to reduce those extra products. CG can test its recursive estimate
cheaply, so it also tries every step. The final acceptance test still
uses the original equation. Direct solves need no interval search.

For a development comparison, run
`PYTHONPATH=src python src/tests/bench_least_squares_tune.py --size 96 --auto-check`.
Two one-thread processes on the same pinned CPU each used seven rounds
and 15 paired noisy acquisitions per problem. Savings are relative to
structural auto, including the cost of each replay but excluding tuning.

| Imaging problem | Selection (method / interval) by run | Calibration (ms) | Median paired savings (ms) |
| --- | --- | --- | --- |
| Cartesian | LSQR / 1, LSMR / 1 | 161, 192 | 0.98, 1.00 |
| Weighted | LSMR / 5, LSMR / 5 | 190, 180 | 0.65, 0.79 |
| Radial | LSMR / 5, LSMR / 5 | 2844, 2980 | 2.15, 10.28 |

The Cartesian problem reached tolerance after one step. The observed
medians would cover calibration in roughly 165–192 acquisitions.
The first weighted and radial runs had paired interquartile ranges
spanning zero. Both retained interval five, so their results give no
evidence of a benefit from changing the interval. All 180 imaging
solutions passed the independent residual check at 1e-5.

### Selecting for a solve and its data gradient

When each reconstruction feeds a differentiable loss, supply an example
gradient of that loss with respect to the output image. For example,

```python
plan = mr.tune_least_squares(A, y.detach(), damp=0.5,
                             cotangent=g.detach(), check="auto")
x = plan.solve(next_y.requires_grad_()).x
loss(x).backward()
```

This opts into implicit data derivatives on replay. The encoding must be
fixed and local, Cartesian or direct NUFFT. Positive damping is required.
LSQR and LSMR are eligible by default. Set `allow_normal=True` to include
CG and eligible direct reductions in both selection and timing.
For a direct solve, the data gradient for image cotangent g is
A (AᴴA + d²I)⁻¹ g. This reuses the image-side reduction even when the
adjoint encoding has no local reduction of its own. The reversed call
checks the original data-side equation and counts the extra application
of A. Direct still requires uncapped factor storage.

The CG reverse solve applies
A Aᴴ + d²I to data vectors without forming a Gram matrix. The same
convergence requirement applies to the derivative, and an unconverged
adjoint raises. Neither calibration input is retained by the plan.
Each sample times one solve with A and one with A.H on the example
cotangent. This measures the numerical work without building a gradient
graph or timing the loss. Both solves must pass the original residual
check. Inspect `trial.adjoint_iterations` and
`trial.adjoint_relative_residuals` alongside the forward diagnostics.

The solver-state cap applies separately to each direction. For a 9 × 4
complex64 matrix LSQR needs 272 bytes forward and 352 backward, so the
default tuner rejects a 351-byte cap before timing. With CG enabled,
the same pair takes 200 and 320 bytes respectively. A cap of 320 bytes
therefore admits only CG. These sizes exclude operator
work and tensors retained by the calling application.

Run `PYTHONPATH=src python src/tests/bench_least_squares_grad.py` to
compare actual forward and reverse calls on 12 fresh acquisitions per
64² problem. Add `--allow-normal` to include CG in both policies. In one pinned CPU run, Cartesian LSQR checking every step
saved a median 1.46 ms per pair after 68 ms calibration. Weighted LSMR
kept the default interval of five and cost an extra 0.28 ms per pair
after 57 ms calibration. All 96 recomputed relative normal residuals
were below 2.30e-6. Timings depend on load and the chosen cotangent.

### Estimating the number of replays needed

After calibration, `plan.baseline` identifies the structural method
and interval. `plan.paired_savings_ns` subtracts the selected time from
the baseline time within each shuffled round. Both calls pin their
respective methods. An implicit trial counts a solve and its adjoint
together. These timings exclude the external replay wrapper.

`plan.break_even()` divides total calibration time, including warmups
and rejected trials, by the median paired saving and rounds up.
`plan.break_even(conservative=True)` uses the inclusive lower quartile
of the savings instead. Either returns `None` if its saving is nonpositive
or the baseline did not converge. Keeping the baseline gives zero paired
savings. The estimate uses the same samples as selection and can be
optimistic. Measure fresh data before planning a long run.

One development run with `--size 96 --auto-check` illustrates the
uncertainty. The Cartesian estimate was 215 replays at the median or
264 at the lower quartile. Calibration took 188 ms and 15 fresh pairs
saved a median 0.94 ms, suggesting about 200 replays. Radial CG gave
840 versus 9,243 estimated replays. Its fresh median of 1.13 ms against
2.64 s calibration implied about 2,330. Weighted CG retained its original
interval and reported no payback. These diagnostics leave selection and
explicit solver choices unchanged.

### Calibrating across acquisitions

A single right-hand side may exercise only one singular direction. For
example, with diagonal entries 1 and 2 and positive damping, an iterative
method can converge in one step on (1, 0) but fail the same one-step
limit on (1, 1). Give the tuner a list or tuple of representative data
to reject methods that miss the target on any example.

```python
plan = mr.tune_least_squares(A, [quiet, typical, noisy], damp=0.5,
                             rounds=6, check="auto", allow_normal=True)
print(plan.sample_indices)  # (0, 1, 2, 0, 1, 2)
```

The first acquisition supplies the warmup and interval proposals.
Each timed round uses the same acquisition across all remaining methods.
The sequence must be nonempty and no longer than the round count.
Choose a multiple of its length for equal representation. A shared
cotangent or one per example can be supplied in implicit mode with
normal equations disabled. A failed trial identifies the direction
and zero-based sample index. The plan stores indices and diagnostics,
leaving calibration tensors with the caller. Future data still need
the replay convergence check.

Run `PYTHONPATH=src python src/tests/bench_least_squares_tune.py --varied --auto-check --size 64`
to test three noise levels in six rounds. In one pinned CPU run, all
120 new-data solves passed the independent residual check, with worst
relative residual below 6.68e-6. Cartesian LSQR checked every step and
saved a median 442 µs per acquisition against structural auto before
83 ms of calibration. The weighted and radial paired interquartile
ranges both crossed zero. This compares tuned and structural choices,
without isolating the effect of using more calibration examples.

### Payback across a mixed batch

Use `plan.break_even_batches()` to estimate how many whole repetitions
of `plan.sample_indices` would recover the tuning cost. This divides the
cost by the **sum** of all paired savings and rounds up. With six rounds
over three acquisitions, each batch counts six solves, including both
appearances of each acquisition. The estimate includes adjoint timing
when calibrated with cotangents. It returns `None` if the baseline failed
or total savings were nonpositive. This complements the median and
lower-quartile estimates per solve. For example, the 64² Cartesian run
of `--varied --auto-check --size 64` after adding the guard selected LSMR
with checks every step. Saving 6.57 ms per six solves against 123.12 ms
of calibration suggested 19 batches (114 solves), versus 147 solves by
the median. Neither predicts a change in the acquisition mix.

The distinction also matters at selection time. Run
`PYTHONPATH=src taskset -c 3 python src/tests/bench_least_squares_tune.py --mixed-support --size 64`.
The four-coil Cartesian maps have unit power on the left half and varying
power on the right. Three images are supported only on the left, while
the fourth spans both halves. At damping 0.25, checking every iteration,
LSMR took one step on each left image and 19 steps on the full image.
Two passes give eight paired rounds. In three consecutive calibrations
in one process on a shared CPU thread, LSMR won six rounds in each.

| Run | LSMR median ms | Direct median ms | LSMR total ms | Direct total ms | Calibration ms |
|---|---:|---:|---:|---:|---:|
| 1 | 1.72 | 2.33 | 33.92 | 19.36 | 135.99 |
| 2 | 1.73 | 2.67 | 32.19 | 22.62 | 132.07 |
| 3 | 1.22 | 2.09 | 32.96 | 18.28 | 127.55 |

The median and win fraction alone would have selected LSMR each time.
The total-time guard retained direct, so calibration itself had no
payback. Replaying all four methods outside timing and evaluating the
normal with FP64 coil power gave worst relative residual below 8e-6
at tolerance 1e-5. The example illustrates a selection failure on this
mix. Host contention can also affect measured totals.

### Joint factor precision and solver choice for Cartesian aliases

The private CPU entry point below accepts fixed, untracked data for
the regular product grids described above, including weighted grids.
It requires positive damping. Existing public solves and tuned policies
keep their original precision. This experiment excludes derivatives.

```python
from mrlang._precision_solve import solve_aliases

choice = solve_aliases(A, data, damp=0.5, max_gram_bytes=128 * 1024)
print(choice.result.method, choice.precision, choice.peak_gram_bytes)
print(choice.refusals, choice.result.normal_residual)
```

By default try a single-precision Gram and Cholesky solve, retry in
double precision on a numerical refusal, then use bound complex64 CG
if both direct candidates fail or cannot fit. A group larger than
`iters` also sends an automatic solve to CG. Check the original damped
normal equation after every solve. A failed CG solve raises.
`method="direct"` disables the CG fallback. Setting `precision="single"`
or `"double"` pins both direct and its factor precision, even with
`method="auto"`. Explicit `method="cg"` skips direct trials and rejects
a factor precision lock. The reported factor precision is then `None`.

For R aliases, `max_gram_bytes` bounds one explicit Gram tile at
8 R² or 16 R² bytes per site, up to 1,024 sites. The planner reduces
the tile width before excluding a candidate. `peak_gram_bytes` is the
largest planned tile across attempted candidates, including failed
attempts or a stationary solve that skips allocation. This cap excludes
Cholesky or SVD factors, projections, weights, vectors and library
scratch. It cannot bound process memory. The existing `max_state_bytes`
excludes direct entirely and checks CG's four image vectors plus one
data vector. Setting the Gram cap to zero permits only CG.

In single mode, form the projected right side in complex128 and cast
it for the triangular solve. Refuse nonfinite Grams and shifts
λ = damp² at or below √ε₃₂ times the largest unshifted diagonal on
the tile. This screen alone cannot establish accuracy. Recompute the
local residual r of the rounded solution x with complex128 products
using the original weighted columns. In addition to the usual local
relative residual test, require

    ||r|| ≤ λ ||x|| tol / (1 + tol).

In exact arithmetic the local shifted normal has minimum eigenvalue
at least λ. Hence the error is at most ||r|| / λ and the true solution
norm is at least ||x|| − ||r|| / λ. This gives the relative error test
for nonzero solutions. It covers the local projected system, excluding
FFT, phase and residual evaluation roundoff. Double retries retain the
existing local checks and weak-shift SVD path.

For a CPU example use `PYTHONPATH=src:src/tests` and run

```python
import mrlang as mr
import torch
from mrlang._precision_solve import solve_aliases
from test_precond import disc, smooth_maps

torch.set_num_threads(1)
maps = smooth_maps(8, 64, 64)
line = torch.arange(64) % 2 == 1
mask = mr.Sampling(line[:, None] & line[None, :], maps.shape)
A = mask @ mr.FFT(maps.shape, (1, 2)) @ mr.Coils(maps, (64, 64))
data = A(disc(64))
for damp in (1.0, 0.1, 0.005):
    for options in ({}, {"precision": "double"}, {"max_gram_bytes": 0}):
        decision = solve_aliases(A, data, damp=damp, **options)
        result = decision.result
        print(decision.precision, decision.peak_gram_bytes, decision.refusals,
              result.iterations, result.normal_residual / result.initial_normal_residual)
```

Single passed at damping 1 and 0.1 with a 128 KiB Gram versus 256 KiB
for double. At 0.005 the shift screen selected double on retry.
Zero Gram budget gave CG in 10, 25 and 30 iterations respectively.
All nine relative normal residuals were below 1.15e-6 at tolerance
1e-5. Six warm rotating rounds on a shared CPU gave median complete
times of 10.39, 9.12 and 29.44 ms for automatic, double and CG at
damping 1. At 0.1 these were 9.29, 10.07 and 63.51 ms. The policy
prioritizes smaller Gram storage. The faster factor precision varied.

## One budget for the solve

`mr.LeastSquares(A, b, damp)` describes a fixed complex64 CPU objective.
Positive damping gives a unique minimizer. Each call to `mr.solve` checks
the current inputs, so changing a mask can change the selected method.
Use `implicit=True` to differentiate in the data and supported weights.
Use the existing `least_squares` API for supported undamped objectives.
For singular periodic gradient systems and gradient fitting with an
explicit mean or minimum norm, see [PeriodicPoisson](periodic-poisson.md).

```python
problem = mr.LeastSquares(A, b, damp=0.1)
fit = mr.solve(problem, memory="8GiB", accuracy=1e-4)
print(fit.result.method, fit.result.reason, fit.precision, fit.tile)
print(fit.peak_planned_bytes, fit.refusals)
x = fit.x
```

The latency policy uses structure without timing a solver race. It first
considers independent regular Cartesian SENSE blocks as above. It tries
single precision factors, then double, then CG if needed. One column's
weighted coil power divided by the alias count lower-bounds the largest
Gram diagonal. When that alone fails the single precision shift test the
planner skips the entire first attempt, including its adjoint and FFT.
All executed tiles still perform their own tests. The acquisition data
and maps keep their original representation.

When there are no alias blocks, the planner checks for a pointwise
normal. This covers diagonal weights, coil expansion, fully sampled
Cartesian SENSE and eligible Fourier changes of coordinates. For
example, with A = D F C and |D| constant along each FFT axis, the
unitary F cancels from the normal. Compute Aᴴ b using the original
encoding, then divide by the coil sum of |D C|² plus d² at each pixel.
For a trainable mask the residual derivative still uses the entire A,
even for perturbations that break the constant-magnitude condition.

The [pointwise solve](../../src/tests/test_problem_pointwise.py) reports
`method="direct"`, no factor precision, zero tile sizes and no Gram.
It reserves the CG allowance of four image vectors and one data vector.
For data-only derivatives it also checks the reverse orientation with
those sizes exchanged. A budget or numerical refusal in automatic mode
is recorded in `refusals` and the planner tries CG. A direct pin raises.
Factor precision pins require alias blocks or a supported dense Mix.

The planner can also solve [budgeted dense Mix](mix-budget.md) blocks
with fixed weights and optional unitary FFTs. Wide and paired problems
use double precision. For other supported encodings the iterative policy
above chooses among CG, LSQR and LSMR.
`optimize="memory"` favors CG, or a single block at a time for pinned
direct solves. Set `method` to lock any supported method. A `precision`
of `"single"` or `"double"` requires a direct solve with that factor
precision. Invalid pins raise. So does failure to meet
`||A.H(A(x) - b) + damp² x|| <= accuracy ||A.H b||`.
That test alone gives no relative image error guarantee.

The smaller of the requested budget and an enclosing `mr.memory` budget
applies, subject to available memory and outer solver reservations.
Integer budgets are bytes. Unit strings use the same binary multipliers
as `mr.memory`. Iterative solves count their existing state vectors.
For alias blocks we reserve two images and two coil arrays, allowing
for a grouped copy of the maps. For C coils, R aliases and F bytes per
complex factor entry (8 or 16), the per-block model in bytes is

```text
(16 + F) C R + 2 F R² + 16 (2 C + 6 R)
```

This accounts for map panels, factors and projection/check vectors.
The largest tile fitting the remaining room runs, up to 1024 blocks.
Operator planning sees the remaining budget after solver reservations.
`peak_planned_bytes` covers the largest modeled solver attempt, including
failed attempts. This is a planning target. Caller inputs, inspection,
indexing and expression temporaries, operator storage and scratch inside
FFT or factorization libraries can increase actual peak memory.

### CPU development example

With `torch.manual_seed(259)`, generate maps and data with two calls to
`torch.randn((8, 64, 64), dtype=torch.complex64)`. For `mr.Sense(maps)`,
damp 1 and accuracy 1e-4, the pointwise plan took a median 5.15 ms,
compared with 14.00 ms for pinned CG (15 steps). These are complete
one-thread CPU calls in eight alternating pairs after two warmup pairs.
Both planned 393216 bytes of solver state. Relative normal residuals
were 1.92e-7 and 4.49e-6 and relative image disagreement was 7.43e-6.
This is one fully sampled synthetic case.

With `torch.manual_seed(259)`, draw complex64 standard normal maps and
then data of shape (8, 64, 64). Apply a centred orthonormal 2-D FFT
after coil expansion and keep mask positions `[1::2, ::2]`. At accuracy
1e-4, one CPU thread gave the following median complete times over eight
rotating rounds after warmup. These timings depend on host load.

| damp | budget | method | blocks per tile | planned bytes | relative normal residual | ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | automatic | direct single | 1024 | 2293760 | 2.03e-7 | 18.7 |
| 1 | 1 MiB | direct single | 275 | 1047424 | 2.03e-7 | 24.3 |
| 1 | 400 KiB | CG, 15 steps | — | 393216 | 7.19e-6 | 83.2 |
| 0.005 | automatic | direct double | 1024 | 2818048 | 2.42e-7 | 18.9 |
| 0.005 | 1 MiB | direct double | 210 | 1046784 | 2.42e-7 | 22.1 |
| 0.005 | 400 KiB | CG, 40 steps | — | 393216 | 2.99e-5 | 160.0 |

### Planning the gradient

With `implicit=True`, the derivative with respect to the acquisition data
is the linear map J = (Aᴴ A + d² I)⁻¹ Aᴴ. A tangent requires J db and a
reverse product requires Jᴴ g. This differentiates the unique minimizer
for fixed A and positive d. For learned A see the next section. Damping
and the steps of a truncated solver are outside this derivative contract. Each product must meet the relative normal
residual target for its own right side. The selected method is retained
through higher derivatives. Changed encoding tensors invalidate backward.
Use PyTorch autograd or forward AD. The existing restriction on torch.func
transforms still applies.

The planner compares the larger of the two solver states to the budget
before solving. The two solves run at different times. The estimate
excludes other tensors retained by the surrounding autograd graph.
The original solver limit remains in effect when backward runs outside
the original memory context. A tighter context can reduce tile sizes
or cause a memory error.

For SENSE alias blocks, the forward solve and tangents can use either factor
precision. The adjoint uses double factors to project the solution.
An explicit single precision pin is therefore incompatible with
`implicit=True`. Inspect `tile` for the primal and `adjoint_tile` for
the planned adjoint batch size. A zero primal can still have a nonzero
derivative. The reverse estimate counts four coil arrays and two images,
including grouped inputs and maps and the full grid before the FFT.
The reverse panel uses the double formula above with vector term
16 (2 R + 6 C).

If ordinary CG exceeds the budget or the user requests memory priority,
both CG recurrences can use the smaller grid. For the wide orientation,
compute Aᴴ (A Aᴴ + d² I)⁻¹ b, then check the original normal equation
after projection. For short and long vector sizes S and L, this costs
max(4 S + L, 3 L + S) modeled bytes. The second term accounts for the
output and residual check. An ill-conditioned projection can fail the
check even when the small recurrence appears to converge.

In the 64×64 example above with d = 1, differentiate the squared image
norm with respect to the data. At 2 MiB the direct plan used 905 single
blocks per forward tile and 404 double blocks per reverse tile. At 1 MiB
ordinary paired CG would need 1056 KiB. Smaller-grid CG used 800 KiB in
the model and its gradient differed from the uncapped direct result by
1.52e-5 in relative norm. Independent complex128 tests cover weighted
Cartesian DFTs, rectangular matrices, forward and reverse products, both
mixed orders and Hessian-vector products.

### Trainable encoding weights

Construct the operator with recording enabled. For example, with
complex64 coil maps and data on CPU, a real shared sampling mask and a
map perturbation `direction`,

```python
m = maps.detach().requires_grad_()
A = mr.Sense(m, mask=mask)
fit = mr.solve(mr.LeastSquares(A, data, damp=1), implicit=True, memory="8GiB")
loss = fit.x.abs().square().sum()
gradient, = torch.autograd.grad(loss, m, create_graph=True)
hvp, = torch.autograd.grad(gradient, m, direction)
```

Supported products use full-precision CPU Coils, Sampling, Diagonal,
dense Mix and FFT factors. Direct NUFFT support is described below.
Floating sampling weights are continuous multipliers. Their derivatives
can be nonzero at unacquired positions.
Discrete acquisition choices and damping stay fixed. Preserve the
encoding and its tensors through backward. Rebuild the operator after
changing a parameter, particularly for derived or transformed weights.
Use fixed maps for compact storage plans. Quantization has no implicit
weight derivative here.

Write H = Aᴴ A + d² I. The tangent at the unique damped minimizer satisfies

```text
H dx = Aᴴ (db − dA x) + dAᴴ (b − A x).
```

A derivative can have components outside the range of Aᴴ, even at a
zero solution. Reverse mode solves H w = g and transposes the right
side against w in real coordinates. The residual partial holds x fixed
for that operation. Higher derivatives retain the dependence of both x
and w on the weights. Saved operator occurrences accumulate onto shared
parameters. This also covers a simplified trainable coil normal.

Auto uses eligible SENSE alias blocks or pointwise normals and otherwise
tries CG. The alias sensitivity uses the grouped image right side and
double factors with the same phases and row gains as the primal.
Its tile budget counts four image vectors, a coil array and the double
panel. CG and pointwise sensitivities budget four image vectors and
a coil array in either direction. All paths check the shifted equation before
returning a product. These budgets exclude derivative graph storage, operator work and residual
partial temporaries. LSQR, LSMR and single-only pins are unsupported for
learned encodings. Fixed-encoding calls retain their earlier choices.

The [tests](../../src/tests/test_encoding_solve.py) use independently
constructed complex128 Fourier matrices and damped dense solves.
Centered differences of the dense solutions and gradients check joint
forward products, Hessian-vector products and both mixed orders in the
data, coil maps and real or complex sampling weights. They also cover
matrix adjoints, repeated parameters, null directions and invalidation
after mutation.

### Trainable non-Cartesian samples

For a fixed number of nonuniform samples, the CPU planner also accepts
a direct forward NUFFT alone or after coil expansion. Use
`toeplitz=False` for direct solves with or without a temporal basis. The trajectory is float32 in
grid units with the last image axis first. Real or complex sample
multipliers broadcast over the sample axes and are shared across coils.

```python
k = trajectory.detach().requires_grad_()
A = mr.Sense(maps, traj=k, weights=weights, toeplitz=False,
             tolerance=1e-6, upsampling=2)
fit = mr.solve(mr.LeastSquares(A, data, damp=1), implicit=True, check=1)
gradient, = torch.autograd.grad(fit.x.abs().square().sum(), k, create_graph=True)
curvature, = torch.autograd.grad(gradient, k, direction)
```

Set `requires_grad` on maps, data and sample multipliers as needed.
CG applies the original forward and adjoint and checks the shifted normal
residual in each sensitivity solve. The trajectory partial uses the
derivative of the Fourier exponential, multiplying the image by
`-2πi r_j / N_j` before the transform. This targets the ideal Fourier
sum. FINUFFT approximates those transforms at the requested tolerance.
The solver's stopping accuracy does not control that separate error.
For derivatives of a loss with a trajectory-dependent density correction,
construct the weights with gradient recording enabled as well.

The [tests](../../src/tests/test_trainable_nufft_solve.py) compare small
odd and even image axes against explicit complex128 exponentials, including
joint changes in locations, weights, coil maps and data. The solver state
budget excludes NUFFT plans, scratch and tensors saved by autograd.

### Trainable temporal basis

For a trajectory shaped (frames, samples, dimensions), pass a real or
complex FP32 basis of shape (coefficients, frames) to the direct NUFFT or
SENSE encoding. A third axis can give one weight per sample instead.
The coefficient axis precedes the spatial axes in the unknown image.
For example,

```python
v = basis.detach().requires_grad_()
A = mr.Sense(maps, traj=k, basis=v, weights=w, toeplitz=False,
             tolerance=1e-6, upsampling=2)
fit = mr.solve(mr.LeastSquares(A, data, damp=1), implicit=True, check=1)
g, = torch.autograd.grad(torch.view_as_real(fit.x).square().sum(), v, create_graph=True)
hv, = torch.autograd.grad(g, v, direction)
```

Each coil samples every coefficient image. The forward product sums
those samples with the corresponding basis rows, then applies the shared
sample weights. The adjoint conjugates both sets of weights. The
implicit derivative uses these products for both appearances of A in
the residual. CG budgets four full coefficient arrays and one data
array when differentiating encoding parameters. This excludes the
operator's transform workspace and the autograd graph.

[Independent tests](../../src/tests/test_temporal_solve.py) use explicit
complex128 matrices and finite differences, including simultaneous
changes in the data, maps, points, weights and basis. Keep all tensors
unchanged between forward and backward.

### Toeplitz acceleration for non-Cartesian encodings

On CPU, an explicit `toeplitz=True` requests a convolution for CG on a
fixed or trainable NUFFT or non-Cartesian SENSE problem. The same numerical
normal serves the reconstruction and subsequent sensitivity solves in
that graph. For example, with trainable locations and a temporal basis,

```python
k = trajectory.detach().requires_grad_()
A = mr.Sense(maps, traj=k, basis=basis, toeplitz=True,
             tolerance=1e-6, upsampling=2,
             psf_tolerance=1e-6, psf_upsampling=2)
fit = mr.solve(mr.LeastSquares(A, data, damp=1),
               implicit=True, accuracy=1e-4)
g, = torch.autograd.grad(torch.view_as_real(fit.x).square().sum(), k,
                         create_graph=True)
```

The convolution only replaces products in the CG recurrence. The right
side, residual, derivatives and acceptance checks use the original
sampling model. A failed residual check raises even if CG converged on
its approximate operator. Use `toeplitz=False` for direct products.
Tighter transform tolerances can help when the two normals disagree.
The [tests](../../src/tests/test_encoding_toeplitz.py) deliberately
substitute a wrong normal in the primal and sensitivity solves.

With fixed inputs to the encoding, pass ordinary data for a reconstruction
or use `implicit=True` and differentiate with respect to the data. For
`H = A.H @ A + damp² I`, the tangent is `H⁻¹ A.H db` and the pullback
is `A H⁻¹ g`. Both reuse the same image-space normal. The solve saves
encoding versions for backward without retaining the data or solution.
Writes to source tensors between forward and backward invalidate the solve.
Use `method="auto"` or `"cg"` without preconditioning or factor pins.

The convolution requires full-precision, uncompressed storage.
Memory priority uses the direct pair. As elsewhere the
reported solver budget excludes operator storage, including the Toeplitz
function and FFT workspace. The forward and adjoint counts report direct
calls. The iteration count reports the steps using the convolution.

[The CPU benchmark](../../src/tests/bench_encoding_toeplitz.py) measures
a fresh 48×48 reconstruction and one trajectory gradient, including setup.
It uses four smooth coil maps, 51 spokes, 96 samples per spoke, damping 1
and accuracy 1e-4. Run on one CPU with six alternating pairs after warmup.

| Basis | Direct total ms | Toeplitz total ms | CG steps in both | Relative gradient difference |
|---|---:|---:|---:|---:|
| None | 195.98 | 91.35 | 35 | 8.11e-6 |
| Two coefficients | 450.21 | 190.69 | 40 | 3.04e-6 |

The table shows median times and maximum relative gradient differences.
Both cases won six pairs on this shared host. A separate run gave
176.95 vs 88.56 ms and 374.63 vs 149.17 ms. These timings do not predict
the crossover for other shapes or short solves.

With fixed maps and sampling, the same benchmark times a fresh solve
and one **data** gradient with CG pinned in both paths. Six alternating
pairs again included setup. All twelve pairs favored convolution on this
CPU. The largest relative image difference was 2.22e-6.

| Basis | Direct total ms | Toeplitz total ms | CG steps in both | Relative gradient difference |
|---|---:|---:|---:|---:|
| None | 168.23 | 70.08 | 35 | 3.56e-5 |
| Two coefficients | 343.45 | 89.20 | 40 | 2.53e-5 |
