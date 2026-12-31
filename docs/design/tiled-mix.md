# Tiled storage for fixed CPU voxelwise matrices

Use `mr.plan_tiled_mix` to trade replay cost for storage. For example,
a real Jacobian with 12 inputs and 15 outputs over 4,757 independent
sites used 965,340 retained bytes with one INT8 scale per output row
and tile, against 3,425,040 bytes for an untiled FP32 normal.
The untiled normal ran faster on all three grids in the recorded run.

```python
import mrlang as mr
import torch

g = torch.Generator().manual_seed(960)
w = torch.randn(6, 3, 67, 71, generator=g) / 4
x = torch.randn(3, 67, 71, dtype=torch.complex64, generator=g)
plan = mr.plan_tiled_mix(
    mr.Mix(w, x.shape), storage="int8", scaling="row_block", tile=257,
    max_error=0.05, max_normal_error=0.2, max_bytes=140000,
)
forward = plan(x)
normal = plan.normal(x)
print(plan.retained_bytes, plan.workspace_bytes, plan.error_bound)
```

## Contract and generated products

Supply a fixed axis-zero `Mix` with a contiguous FP32 matrix at each
of at least two spatial sites. The [planner](../../src/mrlang/_tiled_mix.py)
owns a snapshot. Later changes to the caller's matrix require a new
plan. Packed, mirrored, trainable, broadcast and complex matrices are
outside this path. Use complex64 CPU inputs whose spatial dimensions
can flatten without a copy. The input JVP is the forward product.
The VJP applies the real matrix transpose to both complex components.
PyTorch forward AD and reverse mode use the same fixed map. The tests
include a second reverse product. There is no gradient through coding
or planner decisions and no support for torch.func transforms.

The default FP32 path is exact in storage. FP16 and BF16 use PyTorch
rounding. INT8 groups divide by their maximum absolute value over 127,
round to nearest with even ties and clamp to [−127, 127]. All-zero
groups use scale one. Choose a scale for the whole tensor (`global`),
each output row (`row`), each tile (`block`) or each row within each
tile (`row_block`, the INT8 default). Scaling over a row includes all
input channels. Invalid scales, unrepresentable storage, nonfinite
products or unmet budgets fail explicitly. A pinned choice never
changes precision or the operator's rank.

MRLang binds both directions to the same staging buffers. The width
is the smaller of the requested maximum and half the site count
rounded up. The last tile zeroes its unused inputs. Calls on one plan
serialize refills through both synchronous generated passes.

- FP16 widens to FP32 during tile refill. BF16 widens inside `Mix`.
- INT8 codes copy exactly to a BF16 tile. A generated FP32 diagonal
  scales the output of the forward `Mix` and scales the input to the
  transposed `Mix`. Both ran as one generated CPU pass per direction
  on the measured shapes. No full FP32 coefficient array is rebuilt.
- The normal applies QᴴQ, with one refill per tile. The input and
  output tile buffers exchange roles for the second product. Hence
  the normal of any such Q is Hermitian positive semidefinite in exact
  arithmetic. A standalone quantized square map need not be either.

For each site let a be the original matrix Frobenius norm and d the
Frobenius norm of the change to its represented coefficients. The
largest d bounds induced forward and adjoint errors. The largest
d(2a + d) bounds the normal error. Both are absolute per unit input
norm. They are numerical FP64 estimates excluding execution roundoff.
A zero first-order limit requires exact representation. In particular
the INT8 check uses the product of the integer and its FP32 scale, even
though execution scales an entire dot product.

The byte cap covers the coded snapshot, FP32 scales, matrix and gain
staging, two complex tile buffers and the larger of generated pass work
or the range-check scalars. It excludes inputs, returned outputs, setup,
autograd retention, native allocator and library overhead. A separate
PyTorch CPU allocation replay of each normal found exactly the declared
workspace plus the result for all 21 tiled cases. This is a fixed
storage choice. General cost ranking over setup, workspace and reuse
remains open.

## Heterogeneous development inputs

The [driver](../../bench/tiled_mix.py) multiplies random real matrices
by row gains from 1/16 to 16 and spatial tile gains from 1/4 to 4.
Each of 4,757 sites takes a complex input. Width 257 leaves a final
131 sites. Verify the adjoint inner product, normal energy and explicit
VJP of the forward output. The maximum measured relative inner product
or energy discrepancy was below 4.11e−9. A separate complex128 product
uses the original FP32 values. Across the three grids the worst
relative error in an output row was below 0.000214 for FP16 and 0.00173
for BF16. INT8 reached 1.002 globally, 1.006 by spatial block, 0.0215
by row and 0.00898 by row and block. A global error can obscure near
loss of a small channel.

[Records](data/tiled-mix.jsonl) include setup, first calls, all warm
samples, byte counts and errors. The table gives median milliseconds
over eight warm normals per method, rotating the order. The untiled
baseline uses `mr.plan_precision` on the original normal. The shared
CPU host had variable load. The first global INT8 setup took 556 ms
and the later two took 9.8 and 22 ms. These observations give no
basis for an automatic speed crossover.

| Input → output | Untiled FP32 | Tiled FP32 | FP16 | BF16 | INT8 row and block | INT8 retained / work bytes |
|---|---:|---:|---:|---:|---:|---:|
| 3 → 6 | 0.24 | 0.83 | 0.79 | 0.73 | 0.78 | 101,502 / 18,512 |
| 7 → 10 | 0.63 | 1.54 | 1.13 | 2.24 | 2.93 | 380,010 / 34,960 |
| 12 → 15 | 1.55 | 2.06 | 1.97 | 2.19 | 2.16 | 965,340 / 55,520 |

## Toeplitz safety check

The separate dense audit starts with the actual FP32 transfer from
`mr.NUFFT` on two [rank-four cases](toeplitz-int8.md), 20 and 80
samples per frame, seed 254. Expand the original triangle for this
tiny diagnostic. Use the generated tiled product between padded and
cropped FFTs. Recover the represented transfer from four independent
column probes and assemble its cropped matrix H in complex128.
Forward and reverse derivative errors against H and Hᴴ were below
1.23e−7. Compare H to AᴴA formed from independent direct Fourier waves.

Per-row INT8 scaling destroyed symmetry on both grids. Shared block
scaling preserved symmetry but gave a smallest eigenvalue of −0.00881
at 20 samples. The audit requires symmetric frequency blocks and
‖H − AᴴA‖F smaller than the problem's positive shift. This sufficient
condition gives a positive eigenvalue floor for the shifted system in
exact arithmetic. A failed check solves against the direct Gram at the
same shift. At 0.001 only FP32 passed. At 0.1 both half formats also
passed with relative image differences below 0.0046. Every INT8
transfer fell back. This dense check diagnoses the fixtures. It does
not authorize replacing arbitrary normals in a solver.

## Reproduction

Use the CPU lines and solver libraries with the repository's native
environment and an available CPU core.

```sh
export MRLANG_JIT=0 MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 python -m bench.tiled_mix
taskset -c 4 python -m pytest -q src/tests/test_tiled_mix.py bench/test_tiled_mix_audit.py
```
