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

By default, following the [storage trials](cg-map-choice.md), try INT8 real and
imaginary components with one FP32 scale per coil (peak component
divided by 127), FP16 pairs and FP32 pairs in increasing payload order.
A zero scale uses one. Use `storage="int8"`, `"fp16"` or `"fp32"` to pin
a single format. A storage cap that excludes every requested format
raises `MemoryError`. A failed numerical trial can only move to another
allowed format during calibration. Failure to qualify raises
`FloatingPointError`. Replay never changes format.

The default path uses complex64 products, one decoded coil at a time, with an FP64
adjoint projection rounded to complex64 for its right side. The
default iteration limit is 100. Each surviving candidate solves the example,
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

## Choosing precision with a relative image target

```python
plan = mr.tune_sense_storage(
    problem, accuracy=0.02, image_accuracy=0.05, generated=True
)
print(plan.storage, plan.calibration_image_bound, plan.refusals)
out = plan.solve(next_data)
print(out.relative_bound, out.image_bound)
```

With `generated=True`, CG uses the existing generated CPU normal passes
and native solver. Selection tries BF16 pairs then FP32 pairs, with
complex64 products. Pin either with `storage="bf16"` or `"fp32"`.
Unavailable passes are skipped during selection. If none are available
within budget, the caller gets an error. The solver and the checker use
the same retained map storage. The payload includes a shared 4N-byte
FP32 mask, 16 bytes for the estimates and 4CN or 8CN map bytes for C
coils and N pixels. Pass workspace is separate. The result has
`products=None` because counting products via a Python callback would
change the execution path.

Either path accepts an optional `image_accuracy` target τ between zero
and one. It bounds relative error against x★, the solution for the
original maps, measurements and damping. It says nothing about distance
from an unknown physical ground truth. If g is the upper bound on the
original gradient above, the original normal plus λI has smallest
eigenvalue at least λ. Consequently

    ||x − x★|| ≤ g/λ
    ||x − x★|| / ||x★|| ≤ g / (λ ||x|| − g).

Require a positive denominator and check the last bound against τ on
every solve. This check can be conservative at weak damping. It needs no
reference image or retained full-precision map copy. Without this option,
the result keeps its original three fields.

Before CG, skip formats with δa ≥ λτ/(1 + τ). Their perturbation term
alone exhausts the allowance in this estimate. For the remaining margin
m = λτ/(1 + τ) − δa and L = (a + δ)² + λ, request a CG tolerance of
min(`accuracy`/4, m/(2L + m)). A relative stored-system residual t below
one implies a residual per unit image norm at most Lt/(1 − t), so this
aims to spend at most half the margin on iteration error. Rounding,
the other perturbation term and the iteration limit can still prevent
acceptance. The measured residual and image checks decide.

For the four-coil 128² case in `test_sense_storage.problem(128)` with
`accuracy=0.02`, generated selection at τ = 0.05 retained 327,696 bytes
in BF16 and reported an image bound of 0.02356 or less. At τ = 0.002
the map test skipped BF16 before CG. FP32 retained 589,840 bytes and
reported an image bound below 0.00032. Selection minimizes admitted
payload. It does not rank execution times.

## Default storage and CPU example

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

## Measured and taken out: the fused INT8 loops

The three sections below describe loops that decoded the maps, projected
and applied the adjoint in one pass (#803, #812, #816). They were kernels
written by hand for one product, which this project does not take, so they
are gone and their entry points with them. The numbers stay as the mark
for the general passes: the same product as a fold over places of the
image, with weights stored in 8 bits. The commands run on 1cfd7ab8.

## Fusing INT8 decode with the alternating-line normal

A rebuilt CPU formula library provides `mrlang_cpu_sense_int8_pairs`.
For a verified alternating mask on one axis, it decodes both complex
sensitivities at an alias pair directly from INT8 and their shared
per-coil scale. With sensitivities a and b, input values x and y, and
parity sign s, form w = (ax + sby)/2 and add (conj(a)w, s conj(b)w)
to the two output sites. This computes the same projection between
multiplication and adjoint multiplication described above. The loop
holds decoded values locally for both products. It writes one image
without materializing a decoded coil or a coil image per CG step.
FP32 arithmetic, checks on the full centered complex128 operator,
and storage eligibility stay the same. Without the entry point, or
for another format or mask, the existing tensor implementation runs.

### Comparing the previous INT8 path, fused INT8 and FP32

```sh
dir=$(mktemp -d)
git show 9960945b:src/mrlang/_sense_storage.py > "$dir/original.py"
PYTHONPATH=src:src/tests MRLANG_WISDOM=0 taskset -c 4 python src/tests/bench_sense_storage.py "$dir/original.py" --int8-pairs
```

All three paths use the same eight coils, damping 0.5 and 0.02 target.
The masks keep odd rows or even columns in the centered array. Rotate
the three paths on one thread in one process, with one warmup, three
timed calibrations and twelve complete timed replays per path. Times
include the residual checks. Each group of three numbers below gives
medians in ms for previous INT8, fused INT8 and FP32, in that order.
Wins count faster fused replays against each comparator out of twelve.

| Run | Mask | Setup | Replay | Wins vs previous / FP32 |
|---|---|---:|---:|---:|
| 1 | 128² rows | 141.15 / 102.33 / 137.75 | 64.04 / 46.31 / 60.83 | 11 / 9 |
| 1 | 128² columns | 82.04 / 68.96 / 77.67 | 82.01 / 71.81 / 103.05 | 8 / 8 |
| 1 | 256² rows | 456.16 / 314.39 / 471.59 | 230.19 / 187.60 / 215.26 | 9 / 9 |
| 2 | 128² rows | 91.58 / 85.61 / 83.00 | 60.95 / 45.34 / 75.42 | 10 / 10 |
| 2 | 128² columns | 141.79 / 104.62 / 108.35 | 32.73 / 25.87 / 36.20 | 10 / 12 |
| 2 | 256² rows | 345.69 / 284.39 / 333.50 | 153.15 / 122.20 / 152.75 | 12 / 11 |

All versions used nine CG products for rows and eight for columns.
The largest relative change between INT8 images was below 8.1e-8.
Original relative residuals were below 0.00243 for INT8 and 2.61e-6
for FP32. Every replay passed its estimate. Both INT8 paths retained
278,576 bytes at 128² and 1,114,160 bytes at 256². FP32 retained
1,064,976 and 4,259,856 bytes. Process peaks of 337,560 and 336,084 KiB
include all three plans, imports and inputs. The x86-64-v4 runs shared
the host with other jobs. The absolute times varied substantially.
These comparisons cover complete solves on alternating lines only.

## INT8 normals on regular product masks

The CPU formula library also supports complete product grids with
three through eight aliases. Alternating lines keep the pair loop.
The storage selector infers candidate strides from the nonempty rows
and columns of the mask in ordinary FFT order. Both lengths must be
divisible by their respective stride. The candidate must contain one
residue per axis and every site of that product must be acquired.
This accounts for all nonempty rows and columns, excluding extra points.
A hole, irregular sampling, a larger group or a missing native symbol
keeps the existing FFT path. The factorization and solver selection
rules for direct reconstruction are independent of this CG optimization.

For strides r and s, offsets a and b in ordinary order and image size
H × W, group the sites (u + iH/r, v + jW/s) at each base position
(u, v). The coil-weighted DFT of a group at any acquired frequency
has the same relative factors

    zᵢⱼ = cᵢⱼ exp(−2πi (ai/r + bj/s)).

Here c is the decoded sensitivity for one coil. Orthogonality of the
remaining Fourier indices makes different base positions independent.
The unitary normalization gives a factor 1/(rs) in the normal.
Accumulate the group sum of zᵢⱼ xᵢⱼ, divide by rs, then multiply by
conj(zᵢⱼ) at each site and add into the output. The loop retains at
most eight phased values per group, with offsets and phases computed
once per normal application. Positive damping keeps the global
system definite even with fewer coils than aliases. Projection of
the data and verification still use the full centered complex128 FFT.

### All offsets at a common target

With a rebuilt x86-64-v4 CPU formula library, run the following from
a trusted checkout. The baseline uses the tensor FFT path on these
masks. The harness checks that both implementations select the same
storage at 0.02 and reports every refusal before timing admitted cases.

```sh
dir=$(mktemp -d)
git show e8596b5b:src/mrlang/_sense_storage.py > "$dir/original.py"
PYTHONPATH=src:src/tests MRLANG_WISDOM=0 taskset -c 4 python src/tests/bench_sense_storage.py "$dir/original.py" --int8-grids
```

The same eight-coil disc, damping 0.5 and rotation protocol as for
pairs were used. Both versions chose INT8 for six of thirteen masks.
Seven required FP16. In centered array coordinates these were all
nonzero offset pairs at 2 × 2 and (0,0), (0,1), (0,2), (1,1) at 2 × 3.
Their INT8 estimates ranged from 0.0200195 to 0.0253807.

Each triple gives previous INT8, fused INT8 and FP32 medians in ms.
Setup includes calibration with a fixed storage choice. Replays include
CG and verification. The two runs used separate processes on CPU 4.

| Size | Strides | Offset | Setup, run 1 | Replay, run 1 | Replay, run 2 |
|---|---|---|---:|---:|---:|
| 128² | 2 × 2 | 0,0 | 87.32 / 82.03 / 83.41 | 51.57 / 49.22 / 56.84 | 51.24 / 45.95 / 51.97 |
| 126² | 3 × 1 | 0,0 | 79.22 / 68.73 / 86.43 | 48.65 / 37.83 / 45.79 | 57.78 / 42.25 / 56.08 |
| 126² | 3 × 1 | 1,0 | 104.63 / 88.72 / 97.30 | 69.08 / 50.14 / 67.89 | 55.63 / 43.45 / 55.71 |
| 126² | 3 × 1 | 2,0 | 101.39 / 77.47 / 98.98 | 61.21 / 49.92 / 57.36 | 62.23 / 49.65 / 59.60 |
| 126² | 2 × 3 | 1,0 | 83.47 / 71.13 / 85.03 | 58.92 / 41.84 / 52.01 | 59.17 / 40.29 / 59.67 |
| 126² | 2 × 3 | 1,2 | 245.79 / 181.64 / 172.74 | 104.05 / 70.20 / 103.73 | 71.64 / 50.97 / 65.77 |

Fused INT8 was faster in 127 of 144 replays against previous INT8
and 128 against FP32. Every path used nine CG products except for
ten on the final row. Relative INT8 image changes stayed below
2.09e-7. Original relative residuals were below 0.00217 for INT8 and
9.65e-6 for FP32. INT8 retained 278,576 bytes at 128² and 269,940 at
126², unchanged. FP32 retained 1,064,976 and 1,031,956 bytes.
Combined process peaks were 313,124 and 313,752 KiB. Timings on
this shared CPU varied, especially on the last row. These figures
apply only to the six admitted masks.

## When the omitted samples form a product grid

The same INT8 loop also applies when the **missing** frequencies
form a complete product grid. Examples include keeping every line
except each third one, or dropping one sample in every 2 × 3 cell.
These masks usually have acquired samples in every row or column.
A test of the acquired support alone would miss this structure.

For a missing grid D, the coil-space projection is

    Fᴴ (I − D) F = I − Fᴴ D F.

In the phased coordinates of the previous section, form the same
average w of zᵢⱼ xᵢⱼ over each group. Accumulate
conj(zᵢⱼ) (zᵢⱼ xᵢⱼ − w) at each site. This avoids forming a second
coil image or decoding the maps again. The phases use the offsets
of the omitted sites. The Python check finds rows and columns with
at least one hole, infers the candidate strides in ordinary FFT order
and verifies every proposed omission. It uses two line projections
and a strided view of the existing mask. No full inverted mask is
retained. Incomplete grids, groups above eight and older modules
without the new entry point keep the tensor FFT path. The original
normal residual and replay estimate still use the acquired mask.

### Matched CPU measurements

Repeat the preceding benchmark with the following command and the
rebuilt CPU formula module. Strides and offsets refer to the **omitted**
samples in centered array coordinates. The problem uses eight coils,
damping 0.5 and a 0.02 target. Both versions selected INT8 for all 13
offsets. Each triple gives medians in ms for previous INT8, fused INT8
and FP32, rotating order over three setups and twelve verified replays
after warmup. Product counts matched within each row.

```sh
dir=$(mktemp -d)
git show f3ab27c3:src/mrlang/_sense_storage.py > "$dir/original.py"
PYTHONPATH=src:src/tests MRLANG_WISDOM=0 taskset -c 4 python src/tests/bench_sense_storage.py "$dir/original.py" --int8-missing
```

| Size | Strides | Offset | Setup | Replay | CG products |
|---|---|---|---:|---:|---:|
| 128² | 2 × 2 | 0,0 | 85.79 / 73.21 / 107.29 | 52.33 / 38.45 / 49.41 | 8 |
| 128² | 2 × 2 | 0,1 | 117.53 / 85.52 / 104.82 | 62.05 / 46.78 / 64.38 | 8 |
| 128² | 2 × 2 | 1,0 | 95.67 / 82.52 / 89.31 | 49.14 / 41.04 / 54.94 | 8 |
| 128² | 2 × 2 | 1,1 | 75.93 / 73.78 / 75.15 | 49.17 / 37.79 / 49.64 | 7 |
| 126² | 3 × 1 | 0,0 | 94.43 / 76.63 / 94.81 | 89.84 / 59.45 / 86.59 | 9 |
| 126² | 3 × 1 | 1,0 | 128.24 / 106.82 / 133.51 | 66.32 / 47.41 / 72.37 | 9 |
| 126² | 3 × 1 | 2,0 | 111.56 / 96.38 / 119.24 | 74.46 / 49.29 / 79.30 | 9 |
| 126² | 2 × 3 | 0,0 | 121.92 / 103.26 / 117.01 | 76.82 / 51.74 / 77.79 | 8 |
| 126² | 2 × 3 | 0,1 | 122.58 / 94.36 / 111.04 | 76.73 / 50.66 / 75.46 | 7 |
| 126² | 2 × 3 | 0,2 | 123.25 / 105.71 / 123.85 | 106.82 / 80.30 / 112.24 | 7 |
| 126² | 2 × 3 | 1,0 | 134.73 / 97.74 / 153.80 | 102.54 / 67.28 / 94.95 | 8 |
| 126² | 2 × 3 | 1,1 | 154.66 / 110.39 / 134.09 | 65.25 / 45.01 / 71.22 | 7 |
| 126² | 2 × 3 | 1,2 | 120.41 / 102.80 / 113.13 | 65.48 / 47.49 / 60.63 | 7 |

On this shared CPU 4 run the fused path won 144 of 156 comparisons
against the previous INT8 path and 142 against FP32. Relative image
changes between INT8 implementations stayed below 1.52e-7.
Original relative residuals were below 0.00236 for INT8 and 9.38e-6
for FP32. Both INT8 paths retained 278,576 bytes at 128² and 269,940
bytes at 126², versus 1,064,976 and 1,031,956 bytes for FP32.
The combined process peak was 312,512 KiB. Results include setup
and replay checks. Timing depends on host load, sampling and image
content. This experiment covers only the specified product omissions.

## Precision in the general CPU passes

[precision_passes.py](../../bench/precision_passes.py) checks one question
independently of automatic scheduling. For a fixed generated Cartesian
SENSE normal, does using BF16 pairs for coil maps retain the speed of
FP32 components? Both execute in complex64. No precision-specific
product kernel is called. No result from this probe selects a schedule.

With the CPU lines library built and `PYTHONPATH=src`, pin the process to an
available CPU. For example, on a host with CPU 3 available, run

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python bench/precision_passes.py \
    --n 128 --rounds 12 --repeats 12 --budget 8388608 --tolerance 0.005 --max-ratio 1
```

The first enumerated general schedule for full-precision maps fixes the
schedule name for both variants. A missing schedule or incorrect storage
is an error. Each variant must meet the same relative image tolerance
against a complex128 Fourier reference with the original maps, and a
2e-5 tolerance against its own stored values. The modeled byte limit
counts distinct retained tensor storage, input, output and reported
workspace for one pass. It excludes planning, process overhead, library
scratch and the reference arrays. The probe warms each pass, times
repeated calls with a preallocated output, alternates which precision
runs first and checks the final result again. JSON rows include the
library digest and all samples. The optional maximum ratio compares the
medians for each pattern and fails after printing all rows on any miss.

Two runs on a shared CPU with eight coils, the settings above and seed
254 gave these BF16 / FP32 median ratios. The larger case changes only
`--n`. The library SHA-256 was
`ab2da12d80d9c76a51e60a63bd7232fb093615e6f56431e57f78232f21b4a09f`.

| Size | Pattern | Run 1 | Run 2 | Modeled KiB FP32 / BF16 |
|---|---|---:|---:|---:|
| 128² | Alternating lines | 1.139 | 1.166 | 1344 / 832 |
| 128² | Grid | 1.099 | 1.037 | 1472 / 960 |
| 128² | Grid complement | 1.057 | 1.096 | 1472 / 960 |
| 128² | Irregular | 1.074 | 1.160 | 1472 / 960 |
| 256² | Alternating lines | 1.112 | 1.332 | 5376 / 3328 |
| 256² | Grid | 1.086 | 1.271 | 5888 / 3840 |
| 256² | Grid complement | 1.135 | 1.142 | 5888 / 3840 |
| 256² | Irregular | 1.071 | 1.204 | 5888 / 3840 |

BF16 won 56 of 192 paired samples and missed parity in every row.
Worst relative errors were below 0.00166 against original maps and
1.80e-7 against stored values. Absolute times varied substantially
between runs. These are development measurements of repeated general
passes. Full solves, INT8 projection, comparison against specialized
implementations and GPU qualification each need their own evidence.

### Controlling the map values

Add `--matched-values` to feed the FP32 pass the exact values represented
by the BF16 pairs. Both now use the same complex128 reference for stored
values. Both must still meet the original unrounded image tolerance. This
isolates the effect of representation and execution at fixed map values.
Keep the default comparison for end-to-end accuracy against full precision.

In a CPU development replay on a shared Xeon Platinum 8573C, only the
target of the general lines library changed. Both builds used the
`support.cu` and `any.cu` host code at `e7be2ca7` with GCC 14.2,
`-O3 -ffp-contract=fast -fno-math-errno -fopenmp-simd`. The runtime and
CPU affinity stayed fixed. The JSON field `runtime_cpu_level` describes
runtime selection. Identify the actual lines build by `lines_sha256`.

We used the command above with `--matched-values --rounds 16 --repeats 16`
at each size, swapping the order of the two builds on the second run.
Each row summarizes eight BF16 / FP32 ratios (four patterns twice).
The last column counts individual paired rounds where BF16 ran faster.

| Lines target | Size | Median ratio | Range | Ratios ≤ 1 | Rounds won |
|---|---|---:|---:|---:|---:|
| x86-64 | 128² | 1.088 | 0.945–1.172 | 1/8 | 52/128 |
| x86-64 | 256² | 1.051 | 0.993–1.121 | 1/8 | 52/128 |
| x86-64-v4 | 128² | 0.997 | 0.883–1.111 | 4/8 | 72/128 |
| x86-64-v4 | 256² | 0.944 | 0.858–0.998 | 8/8 | 79/128 |

The respective SHA-256 digests were
`03f6ec40e730677519f2ca37bae127cf9e4160d7351b0096f64c847e531c638d` and
`b41d06c16fbc0d84dc2020080e5a898ed582055f6098a3c456d7cc2c0cf702a6`.
All passes stayed within the 8 MiB model. Relative errors were below
0.00166 against the original and 2.07e-7 against stored values. The
strict speed check still failed for some small cases even on v4.
The spread across runs warrants keeping the per-pattern check.

### Forcing the other generated schedules

Use `--order all` and `--order reverse` in separate processes to repeat
the comparison for every listed schedule. The benchmark requires equal
sets of names in the two precisions and enforces the same memory and
error limits for every pair. The default `--order first` keeps the
original comparison. Elapsed time determines `--max-ratio`. The
`caller_cpu_ms` samples measure only the calling thread, with two extra
clock reads bracketing the elapsed interval. They help identify time
spent off CPU in single-thread runs and exclude work on other threads.

```sh
for order in all reverse; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python bench/precision_passes.py \
        --n 128 --matched-values --order "$order" --rounds 16 --repeats 16 \
        --budget 8388608 --tolerance 0.005 > "passes-$order.jsonl"
done
```

With the same v4 lines build as above, all 28 pattern/schedule pairs
ran in both orders. The fastest median in each precision gives an
optimistic estimate of what choosing among the existing plans can do.
Times in the table are milliseconds per call. Each column picks its
own winner within that run.

| 128² pattern | Plans | FP32 forward | BF16 forward | FP32 reverse | BF16 reverse |
|---|---:|---:|---:|---:|---:|
| Alternating lines | 10 | 0.5415 | 0.5583 | 0.5008 | 0.5254 |
| Grid | 6 | 0.5765 | 0.5732 | 0.5638 | 0.5614 |
| Grid complement | 6 | 0.5711 | 0.6117 | 0.5636 | 0.5405 |
| Irregular | 6 | 0.5734 | 0.5728 | 0.6018 | 0.5704 |

At identical schedule names, BF16 reached parity in 13/28 rows forward,
17/28 in reverse and only 7/28 in both. The median absolute change in
ratio between orders was 0.068 on elapsed time and 0.062 on caller CPU
time. Only 6 of 1,792 timed batches exceeded caller CPU time by over
10%. Descheduling alone does not explain the variation. In particular,
on alternating lines even the fastest BF16 plan took 3–5% longer than
the fastest FP32 plan in both runs. Selecting a slow FP32 control would
obscure that gap. No timing here changes production selection.

### Full CG on generated CPU normals

[precision_cg.py](../../bench/precision_cg.py) compares full `mr.cg` calls.
Both precisions use the same named generated schedule, normalized maps
for eight coils, the same complex64 right hand side and a shift of 0.25.
The right hand side comes from applying the original shifted normal in
complex128 to a known synthetic image. The benchmark checks relative image
error and residual in the original system independently of the solver's
stopping test on stored weights. Both must be at most `--target`.
The first solve is recorded separately. Timed solves alternate order and
must reproduce their first image exactly. Preparation, reference work and
comparison of the returned images are outside the timed interval.

With the CPU lines and solver libraries built, run from the repository root

```sh
PYTHONPATH=.:src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 \
    python bench/precision_cg.py --n 128 --rounds 16 --tol 0.001 --target 0.002
```

The modeled budget covers one plan's distinct retained tensor storage,
reported pass workspace, the right hand side and four CG vectors. It
excludes other process memory, reference data, library caches, allocator
overhead, setup and the other benchmark variant. This is a feasibility
check after planning, not a measured peak or hard allocation limit. A
solve over budget is skipped, a missing comparison has a null ratio,
and `--max-ratio` requires both solves to fit.

Two runs on the same shared CPU with the v4 lines library above used a
budget of 8 MiB, seed 254 and 16 alternating rounds per pattern. The
solvers library SHA-256 was
`22f313b2d7bfa3ba96f904edfd9ace0a66755b18ede059acebe75317ff7a489f`.
Each row aggregates four sampling patterns at two sizes run twice.

| CG tolerance | Median BF16 / FP32 time | Ratios ≤ 1 | Worst BF16 image error | Worst BF16 residual |
|---|---:|---:|---:|---:|
| 1e-5 | 0.972 | 12/16 | 0.001106 | 0.001080 |
| 1e-3 | 0.980 | 12/16 | 0.001694 | 0.001396 |

The larger saving came from stopping earlier when the requested quality
allowed it. At 1e-3 each of the 16 BF16 comparisons took less time than
at 1e-5, with a median time ratio of 0.572. The analogous FP32 ratio
was 0.577. These fixtures passed the 0.002 target at both settings.
A tighter tolerance on the stored problem alone cannot ensure the same
residual against the original maps.

| Size | Modeled KiB FP32 | Modeled KiB BF16 | Tighter budget in bytes |
|---|---:|---:|---:|
| 128² | 1728–1856 | 1216–1344 | 1572864 |
| 256² | 6912–7424 | 4864–5376 | 6291456 |

Repeating the 1e-3 run with `--budget` set to the last column admitted
only BF16 on all eight problems. All eight passed both accuracy checks.
The results do not set a default tolerance or choose a production plan.

The shift matters. At 128² with `--shift 0.01 --tol 1e-5`, the BF16
grid solve had relative residual 0.001631 against the original maps
but relative image error 0.003144. A residual-only gate at 0.002 would
have accepted it. The benchmark rejected it. The known-image check is
available on these synthetic problems and cannot be assumed on scans.
