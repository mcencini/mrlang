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
matrix along an axis uses its Frobenius norm. FFT and zero padding have
norm one. Adjoint factors have the same bounds. Starting at s = 1 and
e = 0, update both together for every occurrence.

    e' = (a + d) e + d s
    s' = a s

This follows by splitting a product difference at the rounded factor
times the original remaining product. Repeated weights cost storage once
but contribute error every time. Only the scalar estimates are grouped.
Execution order is unchanged.

## Search and limits

A best-first search considers the smallest remaining storage and zero
remaining error as lower bounds on partial assignments. It discards
over-budget branches before binding passes and skips unavailable generated
forms. The first feasible assignment minimizes coefficient payload with
the rounding bound as tie-breaker. Search can be exponential in distinct
weights. It runs during planning only. The reported factor indices are
zero-based in left-to-right product order. Each decision reports logical
type, storage, pairing, bytes, selected perturbation and reason.

`max_bytes` covers distinct retained tensor allocations including odd
centered FFT phases, plus the generated plan's reported scratch space.
Input, output, setup conversions, exported AOT arguments, allocator and
library overhead are separate. A failed budget raises `MemoryError`.
Unavailable execution raises `RuntimeError` when no candidate fits the
backend. The objective is retained memory. Timing is measured separately.

This path accepts fixed CPU products of multiply, diagonal, sampling,
coil maps, shared dense matrix mixing, FFT and ordinary padding, including
adjoints where generated passes are available. Complex mixing matrices
remain full precision. Trainable, refilled, already narrow, packed,
indirect and unsupported factors are rejected. The MLIR verifier also
rejects invalid multiply types and malformed static `each` axes before
lowering. Dynamic extents remain a caller obligation.

## Development measurement

For the example above with the CPU lines library, the exact policy kept
1,081,344 bytes including an exactly represented BF16 mask. With
`max_error=0.02`, BF16 maps reduced this to 557,056 bytes. Both used
131,072 bytes of reported workspace. The compact plan fit 688,128 bytes
and failed at one byte less. Its bound was 0.005927 rounded up. On a
random input its error against the complex128 original, divided by input
norm, was 0.0008922. With one CPU thread and 20 alternating rounds of ten
applications, median paired time ratios across runs ranged from 0.91 to
1.00. These observations are specific to this fixture and machine.
