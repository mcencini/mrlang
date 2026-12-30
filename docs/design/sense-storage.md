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

## Reducing the Fourier work during CG

The CG normal now prepares the projection for a binary mask once per
solve. Let F be the ordinary unitary DFT, S the spatial shift and K the
frequency shift, so the centered FFT is K F S⁻¹. Pulling the mask M
through the shifts gives the normal on a coil image

    S Fᴴ (K⁻¹ M K) F S⁻¹ = Fᴴ (K⁻¹ M K) F.

The middle Fourier product is a circular convolution, so it commutes
with S, even for odd grid sizes. Shift the mask to ordinary DFT order
once. A transform along an axis of constant mask values cancels with
its adjoint. For an even length n with exactly the even or odd lines
kept, the mask in ordinary order is (1 ± (−1)ᵏ)/2. The projection
therefore averages samples n/2 apart for even lines. For odd lines it
takes half their difference and negates that result at the second site.
The implementation checks all entries before using either rule.

Each coil still decodes separately. The shifted mask is temporary and
the pair operation uses the private coil image in place. The complex128
data projection and residual checks keep the full centered FFTs. Rounding
differences in the normal can change stopping or admission near a cutoff.

### Matched CPU replays

To compare with the original storage module from a trusted checkout,
run the following from the repository root with CPU modules available.

```sh
dir=$(mktemp -d)
git show 1015ac2c:src/mrlang/_sense_storage.py > "$dir/original.py"
PYTHONPATH=src:src/tests MRLANG_WISDOM=0 taskset -c 4 python src/tests/bench_sense_storage.py "$dir/original.py"
```

One process on CPU 4 ran both versions with one thread, the same
8 × 128 × 128 input and damping 0.5. After one warmup pair, eight
pairs alternated order. Each replay includes projection, decode,
CG and verification. Every other row, random whole rows and a random
2D mask exercise the three projections. Automatic selection at 0.02
chose INT8 and at 0.001 chose FP16. FP32 was pinned at 0.02. Each row
reports old and new milliseconds. Setup ran once in fixed order,
including calibration, and is sensitive to first use.

| Mask | Storage | Setup ms | Median replay ms | Faster pairs / 8 | CG products each |
|---|---|---:|---:|---:|---:|
| Alternating | INT8 | 298.68 / 83.05 | 61.26 / 41.90 | 7 | 9 |
| Alternating | FP16 | 210.14 / 131.06 | 76.78 / 45.94 | 8 | 9 |
| Alternating | FP32 | 141.86 / 95.55 | 71.46 / 43.28 | 8 | 9 |
| Random rows | INT8 | 137.32 / 111.99 | 74.00 / 62.96 | 6 | 10 |
| Random rows | FP16 | 146.99 / 132.41 | 62.38 / 46.49 | 8 | 10 |
| Random rows | FP32 | 93.44 / 103.18 | 67.70 / 48.12 | 8 | 10 |
| Random 2D | INT8 | 108.26 / 82.49 | 74.87 / 64.56 | 7 | 12 |
| Random 2D | FP16 | 172.24 / 177.37 | 78.20 / 60.47 | 6 | 12 |
| Random 2D | FP32 | 111.29 / 97.64 | 75.36 / 57.54 | 8 | 12 |

The two versions selected identical formats and retained the same
payloads as above. The largest relative image difference was 2.01e-7.
Original relative residuals were below 0.00243 for INT8, 7.54e-5 for
FP16 and 5.14e-6 for FP32. Both versions passed the replay estimates.
Combined peak RSS was 310,992 KiB, including both plans and caller
inputs. These paired results compare implementations at fixed storage
on a shared CPU. They do not establish which storage format is fastest.

Repeating the experiment in a fresh process again gave 66 faster pairs
out of 72 and a lower median in every row. Alternating INT8 took
84.49 / 42.78 ms, random rows 75.28 / 69.02 ms and random 2D
90.77 / 73.10 ms. Combined process peak was 308,228 KiB.
