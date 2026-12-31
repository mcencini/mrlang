# Choosing coefficient precision across an operator product

`mr.plan_precision` works on the flat linear product used by both the
MLIR emitter and the generated CPU passes. The caller chooses the product,
including its adjoints, and authorizes one error budget for the entire
product. Ordinary compilation and solver tolerances stay unchanged.

```python
import torch
import mrlang as mr

g = torch.Generator().manual_seed(835)
maps = torch.randn(8, 128, 128, generator=g, dtype=torch.complex64)
maps /= maps.norm(dim=0)
mask = (torch.rand(128, 128, generator=g) > 0.42).float()
A = (mr.Sampling(mask, maps.shape)
     @ mr.FFT(maps.shape, axes=(-2, -1))
     @ mr.Coils(maps, (128, 128)))
normal = mr.plan_precision(A.N, max_error=0.02, max_bytes=688128)
print(normal.weights, normal.refusals)
x = torch.randn(128, 128, generator=g, dtype=torch.complex64)
y = normal.operator(x)
```

The example cap is specific to the measured CPU plan below. Omit it to
inspect a machine's choice. Plan once and reuse the generated operator
with complex64 CPU inputs. Each plan owns a snapshot. Rebuild it after
changing coefficients and release the original inputs separately.
No compiler is needed to run it. For compiler development,
`normal.mlir()` returns the corresponding MLIR form and physical arguments.
Phase tables and broadcast expansions for this export can be lazy.

## Contract

The default `max_error=0` allows only lossless storage conversions. For
example, binary masks can be stored in BF16. A positive value permits
approximate storage of finite FP32 coefficients. Real values are converted
once using PyTorch's BF16 conversion. Complex values use adjacent real and
imaginary BF16 components. There are no scales or saturation. Reject a
conversion on overflow. Widen weights in existing generated passes and keep
FP32 arithmetic and accumulation. An explicit complex64 storage request
stays full precision.

For the original operator A and selected operator Q, the quantity bounded
is the induced 2-norm of Q − A. Thus, for any input x, the coefficient
change contributes at most `plan.error_bound * ||x||₂` to output error.
The estimate is evaluated numerically in double precision without directed
rounding. It excludes execution roundoff and says nothing about relative
error near a null space. A bound for an encoding does not carry over
unchanged to its normal. Plan the normal itself when that is what runs.
For error against a damped reconstructed image use
[the SENSE solver check](sense-storage.md).

For each factor let a bound its original norm and d bound its rounding
perturbation. A broadcast multiply has disjoint columns. Take the largest
column norm, summing squares over the replicated output axes. A dense
matrix along an axis uses the largest Frobenius norm among its sample
blocks. FFT, zero padding and unscaled real projection have norm at most
one. With real projection the induced norm uses the underlying real
vector space. Adjoint factors have the same bounds. Starting at s = 1 and
e = 0, update both together for every occurrence.

    e' = (a + d) e + d s
    s' = a s

This follows by splitting a product difference at the rounded factor
times the original remaining product. Repeated weights cost storage once
but contribute error every time. Only the scalar estimates are grouped.
Execution order is unchanged.

## Search and limits

A best-first search uses lower bounds on cost, storage and error for
partial assignments. It discards over-budget branches before binding
passes and skips unavailable generated forms. By default the first feasible
assignment minimizes coefficient payload with the rounding bound as
tie-breaker. Search can be exponential in distinct
weights. It runs during planning only. The reported factor indices are
zero-based in left-to-right product order. Each decision reports logical
type, storage, pairing, bytes, selected perturbation and reason.

`max_bytes` covers distinct retained tensor allocations including odd
centered FFT phases, plus the generated plan's reported scratch space.
Input, output, setup conversions, exported AOT arguments, allocator and
library overhead are separate. A failed budget raises `MemoryError`.
Unavailable execution raises `RuntimeError` when no candidate fits the
backend. Timing is measured separately.

This path accepts fixed CPU products of multiply, diagonal, sampling,
coil maps, direct matrix mixing, unscaled `RealPart`, FFT and ordinary
padding, including adjoints where generated passes are available. Some
partial real projections cannot be expressed by a generated pass and will
raise `RuntimeError`. Trainable, refilled, already narrow, indirect and
unsupported factors are rejected. The MLIR verifier also
rejects invalid multiply types and malformed static `each` axes before
lowering. Dynamic extents remain a caller obligation.

## Accounting for reuse

Set `expected_uses` to a positive integer when an operator will be applied
a known number of times before its coefficients change. This selects the
lowest estimated coefficient traffic over setup and those applications.
The error limit, memory cap, backend checks and snapshot ownership apply
as before. No trial applications run. Leave the argument out to minimize
storage.

```python
# A weighted normal in a three-coefficient temporal basis.
basis = mr.Mix(torch.full((4, 3), 0.501), (3, 8))
normal = basis.H @ mr.Diagonal(torch.full((4, 8), 0.751)) @ basis
p = mr.plan_precision(normal, max_error=0.01, expected_uses=7)
print(p.estimated_coefficient_traffic, p.weights)
```

This example keeps the diagonal in FP32 and narrows the shared basis.
The basis is stored once and read twice per application. The estimate
is 1,872 bytes for the seven applications including coefficient setup.
With a cap of 112 bytes, the planner instead narrows only the diagonal
to fit. The selected storage and the estimated traffic are different
quantities.

For each group let B be full coefficient bytes and R the number of
occurrences times `expected_uses`. The heuristic counts a copy into owned
storage at full precision. For BF16 it counts conversion, reading the
rounded coefficients and three passes on the FP64 perturbation buffer.
The full score is (2 + R) B and the narrow score is (8 + R/2) B. The
planner defers conversion when the full score is no higher. It can still
consider BF16 if full precision cannot fit or run. Before accepting
a deferred conversion it checks the actual joint error.

`estimated_coefficient_traffic` gives the sum of those scores, or `None`
without a reuse estimate. It excludes common validation, rejected
candidates, I/O, arithmetic, FFT phases and cache effects. It predicts
neither total memory nor elapsed time.

A CPU development check used the real stack of the eight-echo
[MultiEcho Jacobian](jacobian-precision.md) at 128². The generated matrix
had shape (16, 3, 128, 128). With one thread, two warmup pairs and 12
alternating timed pairs, median setup plus one application was 2.49 ms
for `expected_uses=1` (FP32) versus 3.90 ms for minimum storage (BF16).
FP32 won all 12 pairs. Errors against a complex128 matrix product per
unit input norm were 3.16e-8 and 0.001805, respectively, at a coefficient
error limit of 0.01. At 24 applications the estimate favored BF16. It
retained 1,572,864 bytes versus 3,145,728 bytes and won six pairs.
The long-run timing advantage was inconclusive.

## Matrices varying across samples

`Mix` accepts a shared dense matrix or a matrix at each trailing sample.
For example, a real matrix of derivatives can act after a real projection.

```python
jac = torch.randn(4, 3, 7)
projection = mr.RealPart((3, 7), 3)
p = mr.plan_precision(mr.Mix(jac, (3, 7)) @ projection, max_error=0.1)
```

Permuting the input and output groups these operations into independent
blocks. Taking the maximum over blocks bounds the direct sum, including
when the same matrix acts on many batches. Compute this maximum separately
for the original coefficients and the rounding perturbation.

For a Hermitian `Mix(..., packed=True)` the stored upper triangle uses
column order. The squared Frobenius norm counts diagonal entries once and
off-diagonal entries twice. Storage counts every packed coefficient once.
A complex triangle needs a real diagonal. Complex matrices stay complex64
because the matrix reader lacks a paired BF16 format. Real matrices may
use BF16. The planner excludes mirror hints, place tables and runs.
Leading sample axes repeated with stride zero can be dropped because
samples align from the right. Repeats inside the remaining sample axes
are stored densely for MLIR and charged in full.

For a CPU example, `mr.Mix(torch.full((6, 7), 1.001), (3, 7), packed=True).N`
uses each of seven triangles twice. The measured joint bound for BF16
was 0.018028 rounded up. At `max_error=0.02` the normal retained 84 bytes
of coefficients and reported 168 bytes of scratch. At 0.017 the planner
kept 168 bytes of FP32 coefficients with the same scratch requirement.

## Development measurement

For the opening SENSE example with the CPU lines library, the exact policy kept
1,081,344 bytes including an exactly represented BF16 mask. With
`max_error=0.02`, BF16 maps reduced this to 557,056 bytes. Both used
131,072 bytes of reported workspace. The compact plan fit 688,128 bytes
and failed at one byte less. Its bound was 0.005927 rounded up. On a
random input its error against the complex128 original, divided by input
norm, was 0.0008922. With one CPU thread and 20 alternating rounds of ten
applications, median paired time ratios across runs ranged from 0.91 to
1.00. These observations are specific to this fixture and machine.

## One-shot setup

The planner measures each eligible BF16 factor once and binds the same
snapshot if selected. During search the candidates occupy temporary
storage. Only the chosen factors remain in the returned plan. The
original norm checks finiteness and its private FP64 buffer then holds
the coefficient differences. For coil maps, sum squared real and
imaginary components in FP64 over output coils before taking a single
square root of the largest column energy. Count every replicated output
along those leading axes. Identical columns repeated across image axes
need only one evaluation.

A four-coil development check used `bench.cg_refinement.inputs(837, .5, n)`,
one CPU thread and 12 alternating pairs after two warmup pairs. At
`max_error=0.02`, median planning time for the normal fell from 4.26 to
1.76 ms at 64² and from 11.55 to 3.02 ms at 128². At 128² a full
`adaptive_cg` call with damping 0.5 and residual target 0.02 fell from
33.72 to 23.12 ms. The checked residual was 0.00282 rounded up. Both
versions produced identical images and retained the same weight and
workspace bytes. For a strict 1e-10 target the solve used full maps and
two corrections. Its timings were noisy with no consistent improvement.
These are local setup and solve measurements, separate from repeated
kernel throughput.

## Tiled coil setup

For dense contiguous complex maps the planner measures both column
norms a tile at a time. Each tile contains complete coil vectors and
up to 16,384 complex values, or one vector if larger. This limits each
FP64 tile to 256 KiB for typical coil counts. Real and imaginary
components are squared separately in FP64. Taking the maximum over
tiles preserves the column norm, up to floating-point reduction order.
An overflow in the BF16 candidate rules it out. The planner still checks
all remaining original columns for nonfinite values.

On the same four-coil development fixture, a follow-up compared the
previous whole-map implementation with tiled setup on one CPU thread.
The table gives median milliseconds over 12 counterbalanced rounds
following three warmups. The solve includes planning and original
residual checks at accuracy 0.02 and damping 0.5. The last column pins
the maps to complex64 with the same tiled planner.

| Image | Whole-map setup | Tiled setup | Whole-map solve | Tiled solve | Pinned solve |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128² | 3.05 | 1.97 | 20.75 | 20.39 | 20.06 |
| 192² | 5.70 | 2.67 | 43.30 | 41.93 | 43.12 |
| 256² | 9.54 | 4.33 | 76.30 | 72.29 | 71.70 |

Both BF16 versions returned identical images on these inputs. Independent
complex128 normal residuals were below 0.00284. The tiled BF16 solve
beat pinned storage in 8, 6 and 8 of 12 rounds respectively. The noisy
solve timings support a setup improvement only. At 256² the BF16 normal
retained 1,179,648 coefficient bytes versus 2,228,224 with pinned maps.

### Subspace Gram and NUFFT boundaries (#151, #254)

Compute mask energies before forming the Gram in at least FP32, retaining
the wider operand's real precision and the phase of a complex basis.
For a real single weighting, keep the sign. The NUFFT grid and unweighted
Toeplitz inputs to the fixed single-precision ABI use explicit single
precision even when the PyTorch default is double. Exercise both boundaries
with `python -m pytest -q src/tests/test_{gram_precision,nufft_precision_contract}.py`.
