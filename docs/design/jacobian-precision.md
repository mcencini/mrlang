# Planning a voxelwise Jacobian at a fixed point

Use `mr.plan_jacobian` when a nonlinear fit needs many products at one
fixed iterate. For example, eight echoes at 64 × 64 give a complex matrix
per voxel with columns for R2, field and water amplitude.

```python
import mrlang as mr
import torch

model = mr.MultiEcho(torch.linspace(0.005, 0.04, 8), (64, 64))
x = model.initial(R2=25, field=4, water=1 + 0.3j)
plan = mr.plan_jacobian(model, x, max_error=0.01)
print(plan.matrix.weights, plan.error_bound, plan.normal_error_bound)

g = torch.Generator().manual_seed(840)
dx = torch.randn(x.shape, dtype=x.dtype, generator=g)
dy = torch.randn(model.oshape, dtype=x.dtype, generator=g)
tangent = plan.jvp(dx)
gradient = plan.vjp(dy)
gauss_newton = plan.normal(dx)
```

The plan snapshots the coefficients returned by `model.linearize(x)`.
A new point or changes to the acquisition require a new plan. The
nonlinear signal, objective and existing solver choices stay unchanged.
The products are first derivatives at this point. The normal applies
the planned derivative followed by its real adjoint, without the
residual-dependent curvature term of a nonlinear least-squares Hessian.
There is no differentiation through planning or replay.

## Which derivatives qualify

The derivative must be a direct axis-zero complex64 `Mix` after an
unscaled `RealPart` on leading channels. Examples include `LookLocker`
and `MultiEcho` without field smoothing. Supply an encoding separately.
Extra factors inside the model, trainable models and tracked points or
probes are rejected. Use nonempty complex64
CPU tensors throughout. A model's own approximation in its linearization
is outside the error estimate.

Write the matrix as A + iB, and let P drop the imaginary components
of the real parameters. The [operator precision planner](operator-precision.md)
selects storage for the real matrix formed by stacking A above B. Both
generated CPU matrix passes share this storage. The forward pass applies
the stack to P dx, then combines the two halves as a + ib. The reverse
pass applies its transpose to the stack of dy and −i dy, then projects
with P. This is the adjoint under Re ⟨x, y⟩. Projection and stacking use
PyTorch. `plan.matrix.mlir()` describes the inner matrix product only.

Both `plan_jacobian` and `jacobian_step` check the stacked FP32
coefficients before rounding. When every slice along a leading sample
axis matches bit for bit, the generated `Mix` broadcasts a single slice
across that axis. This repeats until the first differing axis. A uniform
eight-echo water fit stores one 8 × 3 complex matrix. If rows agree but
columns vary, it stores one matrix per column. A difference as small as
the sign of zero prevents sharing. This check uses the derivative itself
because a uniform input can still give a spatially varying derivative.
If the shared layout fails to bind, planning retries the original
layout from the same linearization.

At each voxel, the squared Frobenius norm of the complex matrix equals
the sum of the squared Frobenius norms of its two parts. The same holds
for coefficient differences. Since P is a contraction, the planner's
maximum block perturbation d bounds the absolute induced error of both
products. `max_error` limits d per unit input norm. The default zero
requires exact coefficient conversion. With a the largest original
complex block Frobenius norm, the normal error is bounded separately by
d(2a + d). These numerical bounds exclude execution roundoff.

## Planning several products together

At one fixed point, supply `expected_products=(jvps, vjps, normals)`
to rank candidates by estimated coefficient traffic over the entire
workload. Each count must be a nonnegative integer and at least one must
be positive. For example, a linearized fit could use one tangent, one
pullback and six Gauss–Newton products before updating the parameters.

```python
plan = mr.plan_jacobian(
    model, x, max_error=0.01, max_normal_error=0.01,
    expected_products=(1, 1, 6), max_bytes=2 << 20,
)
print(plan.matrix.expected_uses, plan.matrix.estimated_coefficient_traffic)
print(plan.matrix.weights, plan.matrix.refusals)
```

These calls read the same coefficient allocation 14 times. A normal
traverses the matrix twice. The [traffic model](operator-precision.md#accounting-for-reuse)
charges setup once. Omitting `expected_products` retains the minimum
storage objective. The counts only affect ranking. All three products
remain available and their full workspace requirements still apply.

`max_normal_error` optionally limits d(2a + d) independently of the
first-order limit. Setting only this argument leaves `max_error=0` in
effect. Both bounds concern a single product per unit input norm. They
exclude subsequent solver iterations and parameter updates. The planner
reuses the FP64 Frobenius norm of the stack for a, avoiding a second scan
of the complex matrix. Different summation orders can differ in the last
bits.

The planner resumes the candidate search when the normal bound fails,
a reverse kernel is unavailable or staging buffers exceed the byte cap.
For example, lowering the normal limit to 0.001 in the example above
selects FP32 even at high reuse. Conversely, a cap can require BF16 for
one call if both accuracy checks pass. Inspect `plan.matrix.refusals`
for discarded candidates. A conflicting budget can raise `MemoryError`.
If no qualifying paired kernel can be bound, planning fails.

## Planning the acquisition with the derivative

When the data are measured in k-space, pass a fixed acquisition E with
input shape equal to the model output. For the opening example, one can
share coil maps across all eight echoes.

```python
maps = torch.randn(3, 64, 64, generator=g, dtype=x.dtype)
mask = (torch.rand(model.oshape, generator=g) > 0.3).float()
encoding = mr.Sense(maps, image_shape=model.oshape, mask=mask)
p = mr.plan_jacobian(
    model, x, encoding=encoding, max_error=0.04, max_normal_error=0.8,
    max_bytes=4 << 20, expected_products=(1, 1, 6),
)
data = p.jvp(dx)
gradient = p.vjp(data)
print(p.matrix.weights, p.encoding.weights, p.error_bound, p.normal_error_bound)
```

The products now apply EJ, its real adjoint and J*E*EJ. Both directions
of the encoding must bind generated CPU passes for the fixed factors
supported by `plan_precision`. The two stages share one search over
storage choices. Reuse counts apply to both. For original norm bounds
a and b for J and E, with local errors d and e, the joint error is at
most D = (b + e)d + ea. The normal bound is D(2ab + D). The planner
evaluates the product recurrence over all factors, twice for the
normal. A weak encoding can admit a larger local error. Amplification
can require retaining one stage at full precision even if both would
qualify independently.

Retained bytes include both snapshots and phase tables shared between
directions. The workspace includes the intermediate image, an encoded
result during the normal product and the largest simultaneous scratch.
The normal releases the encoded result immediately after applying E*,
before building the stacked input for J*. If y and z are the signal and
encoded byte counts, either encoding pass needs y + z plus its scratch.
The signal pullback then needs 3y plus its scratch.
The search resumes after a missing adjoint or a failed normal or memory
check. See `p.matrix.refusals` for these rejections. This plans products
at one iterate and gives no bound on a complete iterative solution.

The synthetic masked three-coil, four-echo 3 × 5 test uses independent
complex128 signal differentiation and centered Fourier transforms.
All choices below store the binary mask exactly in BF16 and report
2,040 bytes of workspace. Measured errors are divided by input norm.

| Limit | Derivative / maps | Retained bytes | JVP error | VJP error | Normal error |
|---:|---|---:|---:|---:|---:|
| 0 | FP32 / complex64 | 2,640 | 1.69e-7 | 1.00e-7 | 4.47e-7 |
| 0.02 | BF16 / complex64 | 1,680 | 0.00246 | 0.00115 | 0.00955 |
| 0.04 | BF16 / BF16 pairs | 1,500 | 0.00401 | 0.00185 | 0.01673 |

## Storage and workspace

Without an encoding, `max_bytes` covers the one retained coefficient allocation and the largest
reported workspace across all three products. For x and y bytes in map
and signal space, forward execution uses x + 2y bytes plus generated
scratch. The projected input is released before combining the output.
During a normal product the adjoint keeps the intermediate signal and
its stacked copy, using 3y bytes plus generated scratch. External input
and output, setup including the original linearization, allocator costs
and library overhead are separate.

The opening example stores 192 bytes in FP32 or 96 in BF16. Before
sharing repeated samples, the same choices used 786,432 and 393,216
bytes respectively. The workspace remains 786,432 bytes. In that run,
the first-order bound was 0.002656 rounded up, and the normal bound
was 0.009350 rounded up. Against the zero-budget plan, measured output
differences divided by input norm were 0.001525 for JVP, 0.000929 for
VJP and 0.000551 for the normal. The extra staging can dominate small
problems. This example measures storage and accuracy only.


## CPU setup measurements

Before sharing repeated matrices, a development comparison used the
opening eight-echo model at 128² and one CPU thread. The table gives median milliseconds for setup and for
setup plus the indicated calls. Each row used three warmup rounds and
12 timed rounds with rotating and reversed policy order. The baseline
used the Jacobian planner at 93c51f49. All runs used `max_error=0.01`.
The reuse-aware calls also requested `max_normal_error=0.01` and
`expected_products=(1, 0, 0)` or `(0, 0, 7)`.

| Calls | Previous setup / total | Dense default | Reuse-aware |
|---|---:|---:|---:|
| One JVP | 28.30 / 30.91 | 16.13 / 17.82 | 10.51 / 12.49 |
| Seven normals | 32.80 / 58.33 | 20.01 / 41.20 | 19.90 / 43.43 |

The one-call choice kept 3,145,728 bytes in FP32 and beat the dense
default in 11 pairs. The repeat choice and the dense default both
kept 1,572,864 bytes in BF16. Their timing difference illustrates noise.
Workspace was 3,145,728 bytes in all cases. Independent complex128
matrix products gave errors divided by input norm below 3.71e-8 for
the FP32 tangent and 0.000548 for the BF16 normal. The latter was
below its 0.00935 estimated bound. These times exclude model creation,
input generation and independent checks.

## Checking a complete Gauss–Newton step

On the odd-grid acquisition above, write B for the encoded derivative
and solve (B*B + I)s = B*dy with CG. A small residual using the stored
coefficients establishes convergence only for that equation. Recompute
r = B*dy − B*B s − s using the original coefficients. Solve for a
correction with the compact normal and right side r, add it to s and
recheck the original equation before accepting.

With the 0.04 plan, the relative residual in the compact system was
7.81e-7 but the original residual was about 0.0022. One correction
reduced the latter to 7.36e-6. Relative step error against a dense
double-precision reference fell from about 0.0030 to 6.80e-6.
Run `test_encoded_gauss_newton_correction` in
`src/tests/test_jacobian_precision.py` to check both mixed plans.

The test retains a separate 2,640-byte full plan for checking, in
addition to the compact plan, CG vectors and product workspace.
The dense matrix is for independent validation only. This experiment
measures accuracy for one damped step. It neither reduces total peak
storage relative to a single full plan nor guarantees that one
correction suffices on other problems.

## Automatic correction with a byte limit

Use `mr.jacobian_step` for one damped CPU step at a fixed point. Supply
a residual in measurement space. For example, using the acquisition
above and a synthetic residual in the shape of its output,

```python
dy = torch.randn(data.shape, dtype=data.dtype, generator=g)
out = mr.jacobian_step(
    model, x, dy, encoding=encoding, lam=1.0, max_error=0.04,
    max_bytes=8 << 20, tol=2e-5, iters=80,
)
print(out.relative_residual, out.compact_residuals, out.total_bytes)
updated = x + out.step
```

The solver linearizes once. It forms b = B*dy with the original
coefficients and uses the same reference for each check. Starting
from s = 0 and r = b, each update solves
(C*C + λI)δ = r with CG, adds δ to s, then recomputes
r = b − B*B s − λs. Here C is a smaller snapshot satisfying
`max_error` and the optional `max_normal_error`. Both snapshots use
complex64 products. A zero coefficient budget permits only exact
storage conversions. The reference checks include execution roundoff.

The solver accepts when ‖r‖ / ‖b‖ ≤ `tol`, with a zero step for a zero
right side. `compact_residuals` records this ratio after each compact
update. If progress stalls or two updates miss the target, it retries
from zero with the reference alone. Each CG call has its own `iters`
limit. A failed final check raises `RuntimeError`. A small normal
residual does not guarantee a small solution error for ill-conditioned
equations. The API requires a positive shift λ and fixed inputs. It does
not differentiate the solve or select a nonlinear step length.

`total_bytes` adds `reference_bytes`, `compact_bytes`, the larger product
`workspace_bytes` and `state_bytes`. The two plans run sequentially.
They share identical private coefficient copies and FFT phase tables.
`compact_bytes` counts only additional backing allocations, identifying
views by the base address of their live storage. If a candidate exceeds
the joint budget, the search continues. A larger standalone candidate
can share more storage with the reference.

### Avoiding the intermediate coil stack

The solve needs E* for the supplied data and E*E for normal products.
With contiguous data, both the reference and the compact plan try
generating E*E directly. This can process one coil at a time without
materializing all encoded data. The solver uses this layout only when
the generated passes share existing coefficient storage and lower the
peak workspace. Each plan can independently fall back to separate
passes. The standalone `plan_jacobian` still budgets for all products
and allows arbitrary input strides.

For signal size y and encoded size z in bytes, separate encoding
passes reserve y + z plus the larger scratch requirement. The combined
layout reserves y plus adjoint scratch for the right side, and 2y plus
combined scratch for E*E. The maximum over these and the signal
products determines workspace. A strided data input can require a
contiguous copy of z bytes, so it keeps the separate passes. The
combined product can change floating-point reduction order. The
original-coefficient residual check still applies to every update.

### Reusing the correction residual

The reference solve reserves six parameter vectors for b, the four
CG vectors and a temporary normal result. This includes the returned
step. The first compact solve uses the same layout. Its result becomes
the accumulated step. The second compact solve takes ownership of the
freshly recomputed residual as its CG residual. Both the native CPU
loop and the Python fallback overwrite that private array. Public
`cg` still copies its right side.

Keeping b for the second solve costs seven vectors in total. When
only six fit, the solver releases b before correcting and recomputes
it with one additional reference VJP for the final check and any retry.
The linearization and data must stay fixed throughout. If neither
layout fits, the planner tries another coefficient assignment and
finally the reference alone.

As with `plan_jacobian`, the budget excludes caller inputs, setup
(including linearization and candidate construction), allocator
overhead and library internals. It bounds accounted execution
tensors, with no claim about process RSS.

In the 3 × 5 example with λ = 1, `max_error=0.04` and `tol=2e-5`,
the original residual ratio dropped from 0.00262 to 1.26e-5. The first
update differs from the manual experiment because it uses the original
right side. At revision a9688ff2 the mixed solve used 10,860 bytes.
Releasing the encoded data earlier cut workspace from 2,880 to 2,040
bytes. Generating E*E reduces it further to 1,440 bytes. Sharing the
mask and phase tables saves another 360 bytes. The
reference still uses 2,640 bytes for coefficients. The correction
now reserves 3,360 bytes for vectors with b retained or 2,880 bytes
when recomputing it. At b2e688ec the same mixed solve used 3,840 bytes
for vectors.

| Byte cap | Additional compact coefficients | Total bytes | Relative residual |
|---:|---|---:|---:|
| 8,580 | Matrix and coil maps (1,140 bytes) | 8,580 | 1.26e-5 |
| 8,100 | Matrix and coil maps (1,140 bytes) | 8,100 | 1.26e-5 |
| 7,920 | Matrix (960 bytes) | 7,920 | 4.36e-6 |
| 7,140 | Coil maps (180 bytes) | 7,140 | 7.35e-6 |
| 7,139 | None, reference alone | 6,960 | 1.38e-6 |

A cap below 6,960 bytes raises `MemoryError` on this fixture. The mixed
path still spends more memory than reference execution.

### Regenerating a compact matrix in tiles

When keeping the full rounded matrix would exceed `max_bytes`, a
checked solve can reuse one BF16 tile. This applies to dense spatially
varying Jacobians with a contiguous FP32 reference matrix and a voxel
count divisible by eight. The planner tries eight equal tiles before
moving on to the next storage assignment. Public `plan_jacobian`
snapshots and uncapped solves keep their usual layout.

For eligible capped solves, setup measures BF16 perturbations one
tile at a time. This uses the same FP32 source, BF16 buffer and copy
operation as replay. A voxel matrix stays whole, so taking the largest
FP64 block norm over the tiles gives the same bound. The private FP32
stack also serves as the reference. The original complex derivative
can be released as soon as the stack is complete.

The planner charges the actual union of the two encodings, reference
matrix, solve state and workspace before choosing the rounded layout.
If all rounded coefficients fit, the planner fills a retained matrix
through the same tile. Otherwise it binds the tile alone and regenerates
the coefficients during execution. Unavailable kernels or excessive
workspace cause the search to continue. The forward and adjoint kernels
read one shared private BF16 buffer synchronously. Encoding acts on the
entire signal between the two passes.

If the conversion is exact, BF16 can serve as the reference itself.
The planner releases the measurement tile before allocating that
snapshot. For a stacked FP32 matrix of B bytes, the original stack
and exact snapshot then occupy 1.5B bytes together during setup.
The FP64 scan scratch has already been released. The exact BF16
reference needs B/2 bytes for its matrix during execution.

`compact_bytes` includes the shared BF16 tile. If x and y are the
parameter and signal bytes **per tile**, the forward pass reserves a
full signal plus the larger of x + 2y with kernel scratch and 3y during
assembly. The adjoint needs the full signal and x + 2y plus scratch.
The returned full parameter vector is already in solver state. The
larger workspace of the original and compact products still determines
the charge.

## Four-coil memory check

Run `PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.jacobian_memory`
with the native CPU libraries. The [development check](../../bench/jacobian_memory.py)
uses eight echoes, normalized coil maps and a random binary mask. It
recomputes the original relative residual with analytic water derivatives,
complex128 centered FFTs and real projection for the rate and field.
The independent check runs after the solve and its tensors are excluded
from the execution budget.

The benchmark covers a uniform starting point and a spatially varying
rate from 20 to 30. The matrix and coil maps both use BF16 for the
mixed runs (`max_error=0.04`). The six-vector layout uses a byte cap
one parameter vector below the default budget. For every row, the
two layouts returned bitwise identical steps and passed the original
equation check after two compact updates.

| Grid | Rate | Reference bytes | Mixed bytes | Six-vector mixed bytes | Independent mixed residual |
|---|---|---:|---:|---:|---:|
| 64 × 64 | Uniform | 1,573,056 | 1,736,992 | 1,638,688 | 2.63e-6 |
| 64 × 64 | Varying | 2,359,296 | 2,916,352 | 2,818,048 | 3.56e-6 |
| 128 × 128 | Uniform | 6,291,648 | 6,947,104 | 6,553,888 | 2.60e-6 |
| 128 × 128 | Varying | 9,437,184 | 11,665,408 | 11,272,192 | 3.55e-6 |

At 128 × 128, the combined encoding reduces workspace from 5,373,952
bytes at c3e87ca9 to 3,145,728 bytes for both rates. The three signal
buffers now determine the peak. With varying rates, the six-vector
mixed solve falls from 12.875 to 10.75 MiB. The reference falls from
11.125 to 9 MiB.

A smaller cap can keep the same BF16 coefficients by regenerating
matrix tiles. The steps at both varying grids were bitwise identical
to the corresponding six-vector steps above.

| Grid | Six-vector tiled bytes | Extra matrix bytes | Extra map bytes | Independent residual |
|---|---:|---:|---:|---:|
| 64 × 64 | 2,473,984 | 49,152 | 65,536 | 3.56e-6 |
| 128 × 128 | 9,895,936 | 196,608 | 262,144 | 3.55e-6 |

At 128 × 128, the premium above reference falls from 1.75 MiB to
448 KiB. Reducing the cap to 9,633,792 bytes keeps the tiled matrix
with full coil maps and gives an independent residual of 9.53e-7.
These savings cost time. In ten alternating pairs after three warmup
pairs on one CPU thread, median process time for the 128 × 128 varying
solve with compact maps rose from 153 ms with the full BF16 matrix to
226 ms with the tile. The comparison includes setup and excludes the
independent check. Both runs used six solver vectors.

At the uniform point, sharing eliminates 16,383 duplicate blocks of
192 bytes each for the reference and 96 bytes each for the compact
matrix. The six-vector premium is 262,240 bytes. All but 96 bytes pay
for compact coil maps. At a cap of 6,291,744 bytes, only the matrix
uses lossy storage and the independent residual is 2.08e-7.


### Setup and execution peaks

Run `PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.jacobian_setup`
with a Kineto-enabled PyTorch build. The [CPU probe](../../bench/jacobian_setup.py)
uses the same varying four-coil cases. It sums signed PyTorch allocation
events across setup and execution, carrying live tensors across the
boundary. Peaks exclude caller inputs, native library allocations,
allocator overhead and checks after the solve. They are distinct from
process RSS. The execution cap still excludes setup.

| Grid | Previous setup | Streamed setup | Execution peak, both | Execution cap |
|---|---:|---:|---:|---:|
| 64 × 64 | 5,111,808 | 1,835,008 | 2,277,376 | 2,473,984 |
| 128 × 128 | 20,447,232 | 7,340,032 | 9,109,504 | 9,895,936 |

These are bytes. The baseline uses the same probe with `src` from
`d90f81d8`. Both versions returned independent residuals of 3.56e-6
and 3.55e-6 respectively on the two grids.

On the 128 × 128 case a sweep of eight BF16 tile copies took 0.22 ms
(median of 51 sweeps on one CPU thread). This isolates conversion and
copying. Each normal product makes two sweeps plus the generated calls,
input projections and output assembly. In a separate comparison alternating
the two revisions in one process, median setup time went from 61 to 44 ms
and the solve including setup from 490 to 461 ms. All steps agreed bit for
bit across twelve pairs after three warmup pairs. These process times
varied with host load. Separate runs even reversed the timing order,
so the result supports a memory saving without a reliable speed claim.


### Encoding costs and matrix reuse

Run `PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.jacobian_setup --reuse`.
On the varying 128 × 128 case a 9.75 MiB cap covers six solver vectors,
the FP32 and BF16 matrices and minimum product workspace. It cannot
also cover the encoding. At 10.75 MiB the dense rounded matrix fits.
Both plans used compact maps, returned bitwise identical steps and
had an independent residual of 3.55e-6.

| Matrix | Cap (MiB) | Setup peak (MiB) | Execution peak (MiB) | Setup + 1 normal (ms) | Setup + 8 normals (ms) |
|---|---:|---:|---:|---:|---:|
| Regenerated | 9.75 | 7 | 8.6875 | 55.7 | 156.0 |
| Retained | 10.75 | 7 | 10.75 | 44.2 | 118.1 |

The PyTorch setup peak was 16.5 MiB for both caps with the previous
implementation at `389923ea`. Timings above are median single-thread
process times over nine alternating pairs after two warmup pairs,
including preparation of both plans. Each pair checked identical
normal products. Retaining coefficients when they fit won at both
reuse counts here. Keep this policy for the tested workload. The
absolute costs depend on host load, geometry and the generated passes.

Use `--rss tile` and `--rss retain` in separate fresh Linux processes
to measure cumulative process high-water marks including inputs,
imports, allocator caching and native allocations. The probe records
`ru_maxrss` before planning, at setup return and after the solve, before
the independent check. These measurements include different process
lifetimes and cannot isolate a single tensor allocation.

| Matrix | Before setup (bytes) | Through setup (bytes) | Through solve (bytes) |
|---|---:|---:|---:|
| Regenerated | 288,317,440 | 301,871,104 | 311,459,840 |
| Retained | 288,317,440 | 301,887,488 | 314,200,064 |
