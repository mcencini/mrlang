# Choosing stored coil precision for CPU SENSE

`mr.tune_sense_storage` prepares a fixed snapshot for repeated, positively
damped Cartesian SENSE reconstructions. It selects the smallest admitted
payload. Calling this function explicitly authorizes map rounding.
Ordinary `mr.solve`, `mr.Sense` and explicit CG calls are unchanged.

```python
A = mr.Sense(maps, mask=mask)
problem = mr.LeastSquares(A, example_data, damp=0.5)
plan = mr.tune_sense_storage(problem, accuracy=1e-3, max_storage_bytes=600000)
print(plan.storage, plan.retained_bytes, plan.refusals)
print(plan.original_relative_residual, plan.calibration_bound)
out = plan.solve(next_data)
print(out.x.shape, out.relative_bound, out.products)
```

Supply fixed complex64 CPU maps and data of shape (coils, height, width)
with a centered forward FFT on both spatial axes. The optional binary
Sampling mask must be shared across coils. The example needs a nonzero
adjoint image. No gradients, unrolled solves or custom solver choices
are supported here. The plan retains neither example data nor the
source operator. Release those separately. Later source edits leave
the snapshot unchanged. Prepare a new plan for a changed encoding.

## Selection and replay

Following the [storage trials](cg-map-choice.md), try INT8 real and
imaginary components with one FP32 scale per coil (peak component
divided by 127), FP16 pairs and FP32 pairs in increasing payload order.
A zero scale uses one. Use `storage="int8"`, `"fp16"` or `"fp32"` to pin
a single format. A storage cap that excludes every requested format
raises `MemoryError`. A failed numerical trial can only move to another
allowed format during calibration. Failure to qualify raises
`FloatingPointError`. Replay never changes format.

CG uses complex64 products, one decoded coil at a time, with an FP64
adjoint projection rounded to complex64 for its right side. The
default iteration limit is 100. Each candidate solves the example,
checks a perturbation estimate and independently evaluates the original
normal residual using the supplied maps. Both checks use complex128
centered orthonormal FFTs. `accuracy` is a relative normal residual
target. It does not specify relative image or quantitative parameter
error.

Let A and Q be the original and decoded masked operators, y the masked
measurements and λ the squared damping. Store a and δ, the maximum
over pixels of the coil-vector norm of the original maps and of their
difference from the decoded maps, respectively. Since masking is a
contraction and the FFT is unitary, ||A|| ≤ a and ||A − Q|| ≤ δ.
Put r = Qx − y. Splitting the original gradient at Aᴴr gives

    ||Aᴴ(Ax − y) + λx|| ≤ ||Qᴴr + λx|| + δ (||r|| + a ||x||)
    ||Aᴴy|| ≥ ||Qᴴy|| − δ ||y||.

Every replay checks that the lower bound is positive and the ratio
does not exceed the target. These inequalities hold in exact arithmetic.
The implementation evaluates them numerically without directed rounding.
The estimate can reject acceptable solutions, especially for data with
large components outside the encoding range. If replay fails, recalibrate
on representative data or use the original encoding.

## Storage and CPU example

For C coils and N pixels, retained bytes include a shared N-byte mask
and 16 bytes for a and δ. Add 2CN + 4C for INT8, 4CN for FP16 or 8CN
for FP32. The cap excludes Python objects, caller inputs, setup and
verification arrays, CG vectors, coil decode and FFT workspace. It
does not constrain RSS. The original FP32 inputs remain live during
selection. The solver uses the existing CG callback interface and
PyTorch FFTs.

Run the following with `PYTHONPATH=src:src/tests` in a fresh Linux
process per row, pinned to one CPU. Set `accuracy` and `storage` as
shown. The fixture uses eight coils and every other line.

```python
import resource
from statistics import median
from time import perf_counter_ns
import mrlang as mr
import torch
from test_precond import disc, smooth_maps

accuracy, storage = 0.02, "auto"
torch.set_num_threads(1)
maps = smooth_maps(8, 128, 128)
A = mr.Sense(maps, mask=(torch.arange(128) % 2 == 1)[:, None])
data = A(disc(128))
problem = mr.LeastSquares(A, data, 0.5)
start = perf_counter_ns()
plan = mr.tune_sense_storage(problem, accuracy=accuracy, storage=storage)
setup = (perf_counter_ns() - start) / 1e6
times = []
for _ in range(5):
    start = perf_counter_ns()
    result = plan.solve(data)
    times.append((perf_counter_ns() - start) / 1e6)
print(plan, setup, median(times), result.products,
      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
```

| Target | Requested | Selected | Bytes | Original residual | Estimate | Setup ms | Median replay ms | CG products | Peak KiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | auto | INT8 | 278576 | 0.00242 | 0.0163 | 120.5 | 53.5 | 9 | 303240 |
| 0.02 | fp32 | FP32 | 1064976 | 2.57e-6 | 2.57e-6 | 78.3 | 47.8 | 9 | 305256 |
| 0.001 | auto | FP16 | 540688 | 7.53e-5 | 0.000674 | 2783.1 | 399.7 | 9 | 304728 |
| 1e-5 | auto | FP32 | 1064976 | 7.41e-7 | 7.41e-7 | 847.6 | 228.8 | 10 | 304788 |

The shared host experienced large load changes. At equal 0.02 tolerance,
INT8 saved 786,400 retained bytes and had slower replay. Process peaks
include the original data and imports. These measurements establish
the payload tradeoff only. The [tests](../../src/tests/test_sense_storage.py)
also compare fresh data against independent dense complex128 systems,
check release of source storage and exercise inaccurate replay.
