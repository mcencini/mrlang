# Four CPU formats for complex dictionary search

**Retain exhaustive FP32 matching for these CPU workloads.** Each
oneDNN candidate screen took longer than the existing public matcher.
INT8 changed 7 of 64 first choices on the two-decay fixture. Rescoring
eight candidates in FP32 recovered those seven but missed 50 of 64 on
a near-tie control. Checking for a tie at the cutoff would still have
missed 32 of them. A conservative screen with actual exhaustive fallback
recovered all measured labels. This is empirical evidence, with no
machine-level equivalence promise.

## Matched inputs and contractions

Earlier experiments [rounded stored rows](dictionary-half.md),
[decoded INT8 tiles](dictionary-tiles.md) and
[rescored FP32 candidates](dictionary-rescore.md). This
[comparison](../../bench/dictionary_arithmetic.py) quantizes **both**
operands of the contraction on the same fixtures, preserving all 32
complex coefficients per row. It compares with public
`mr.Dictionary.match` using exhaustive grouped CPU search. A separate
FP32 oneDNN screen controls for the different arithmetic and ranking
order. Timing includes query normalization and packing, scoring every
atom, ranking, FP32 rescoring and any fallback. The screen only returns
labels and diagnostics. The public baseline also produces scales.

Use 4,096 atoms and 64 queries per fixture. Random rows and two-decay
rows with rotating complex phase use complex Gaussian noise at 10% of
the mean absolute signal. The other fixtures perturb each of 64 random
centers with 64 independent complex Gaussian vectors scaled by 10⁻³ or
10⁻⁴. Their queries have no added noise. All queries multiply a sampled
atom by a complex scale.

Normalize directions in complex128 before coding. Form real rows
[a, b] for real and imaginary parts. For a query u + iv, column pairs
[u, v] and [v, −u] produce the real and imaginary components of the
Hermitian product. The shared [oneDNN adapter](../../bench/subspace_arithmetic.cpp)
delegates all contractions to strict matmul primitives. FP32, FP16 and
BF16 inputs use FP32 accumulation and output. Signed INT8 uses INT32
accumulation and output. The implementation identifiers in the
[raw data](data/dictionary-arithmetic.jsonl) distinguish AVX512 BF16
from the AVX10 implementation selected for both FP16 and INT8.

For each INT8 row and query, divide by the largest absolute real or
imaginary component over 127, round to nearest with even ties and clamp
to [−127, 127]. The positive scale cancels in normalized correlation.
Store the reciprocal code norm in FP32 per row and compute it per
query. For each component the absolute integer sum is bounded by
2 × rank × 127². The admitted rank limit of 512 keeps that below 2²⁴,
so it fits INT32 and converts exactly to FP32. Every format takes the
FP32 magnitude and multiplies by both reciprocal norms.

## What the guard accepts

Stream 512 rows at a time. Keep nine normalized scores per query.
Nonnegative FP32 bit patterns form the high part of each ranking key
and the complemented original row ID breaks ties in ascending order.
Rescore the first eight originals in FP32 after sorting by original ID.
The ninth score bounds all remaining *computed* scores.

Measure the largest chord between each original and renormalized coded
direction, separately for rows and queries. Their sum bounds the
combined rotation in the [angular test](dictionary-adaptive.md) on
these inputs. In exact arithmetic the corresponding angle is at most
2 asin(sum / 2), since the individual angles add and asin is convex on
[0, 1]. Apply that test's upper function to the ninth score plus an
allowance of 2(2 rank + 8) times FP32 epsilon. Add the same allowance
to the resulting bound. Require a strictly higher rescored winner and
a gap above twice the allowance to the second rescored choice.
Otherwise run the public exhaustive scorer on the unresolved queries.
Zero queries always go to exhaustive matching. The floating-point
allowance is a development assumption. For an exact requirement use
the original exhaustive path directly.

Misses below are per 64 queries relative to the public CPU matcher.
The last column counts exhaustive fallbacks. All 1,024 guarded decisions
across the four formats and four fixtures agreed with the baseline.
All random cases had zero misses and zero fallbacks.

| Fixture | Format | Top 1 misses | After eight | Winner absent | Misses without cutoff tie | Fallback |
|---|---|---:|---:|---:|---:|---:|
| Two decays | FP32 | 0 | 0 | 0 | 0 | 5 |
| | FP16 | 0 | 0 | 0 | 0 | 5 |
| | BF16 | 1 | 0 | 0 | 0 | 7 |
| | INT8 | 7 | 0 | 0 | 0 | 40 |
| 10⁻³ | FP32 | 0 | 0 | 0 | 0 | 64 |
| | FP16 | 1 | 0 | 0 | 0 | 64 |
| | BF16 | 30 | 10 | 10 | 1 | 64 |
| | INT8 | 61 | 50 | 50 | 32 | 64 |
| 10⁻⁴ | FP32 | 62 | 62 | 54 | 2 | 64 |
| | FP16 | 61 | 62 | 52 | 2 | 64 |
| | BF16 | 62 | 62 | 53 | 3 | 64 |
| | INT8 | 63 | 64 | 55 | 2 | 64 |

In the closest clusters even FP32 changed labels. The oneDNN screen
uses separately normalized queries, followed by PyTorch reductions for
rescoring. The public CPU matcher uses power-of-two signal scaling and
its own reduction order. The baseline winner was present but lost in
8 to 10 rescored prefixes per format. This is why the guard checks
ambiguity inside the prefix as well as excluding outside candidates.

## CPU cost and decision

One thread on a shared Xeon Platinum 8573C, system oneDNN 3.7.2.
Rotate the order of the five routes across five warm calls. Median
milliseconds follow. Other CPU work was active. The data include setup,
oneDNN scratch and every measured sample.

| Fixture | Exhaustive | FP32 screen | FP16 | BF16 | INT8 |
|---|---:|---:|---:|---:|---:|
| Random | 6.00 | 25.95 | 23.86 | 23.72 | 19.58 |
| Two decays | 1.00 | 18.72 | 14.05 | 20.44 | 20.33 |
| 10⁻³ | 2.39 | 16.95 | 13.07 | 16.70 | 16.51 |
| 10⁻⁴ | 1.19 | 21.16 | 20.05 | 23.78 | 18.10 |

The original atoms, wide directions and reciprocal lengths occupy
3,178,496 tensor bytes. The screen adds 1,064,960 bytes for FP32,
540,672 for either half format or 278,528 for INT8, including the
reciprocal norms. Each tile produces 256 KiB of paired outputs and
32,768 rankings before merging the saved nine. No full score matrix
is retained. These counts exclude other transient tensors, native
tables and library overhead. There is no peak-memory saving claim.

**Defer INT4.** INT8 already required exhaustive fallback on 40 of 64
decay queries and both entire clustered fixtures. Halving its payload
would save only another 128 KiB beside the retained original table.
There is no evidence here for a speed or accuracy benefit from further
narrowing. GPU Tensor Core measurements remain separate.

## Reproduction

Use the [oneDNN prerequisites](subspace-arithmetic.md#reproduction),
CPU formula library and an available CPU core.

```sh
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests MRLANG_JIT=0 MRLANG_WISDOM=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 python -m bench.dictionary_arithmetic
taskset -c 4 python -m pytest -q bench/test_dictionary_arithmetic.py bench/test_subspace_arithmetic.py
```

## CUDA comparison and package check (#254.05, .07, .08, .14)

The [CUDA experiment](../../bench/dictionary_cuda.py) uses the four
fixtures above. It returns complex scales too. It requires SM80 or
newer and CUDA PyTorch with FP32 `mm(out_dtype=...)` for half and
BF16 and signed `_int_mm` for INT8. It disables TF32 and reduced
precision reductions. INT8 accumulates in INT32. Even the maximum
component at rank 512, 1024 × 127², is below 2²⁴. The inputs are padded
with zeros for the GEMMs. CPU tests widen half and BF16 operands in
software and run the same ranking, bounds and recovery code.

The ninth score plus both chord errors bounds omitted correlations
in real arithmetic. The FP32 safety margin is empirical. The guarded
method rechecks eight rows in FP32, falls back on ambiguous results
and reports misses separately. Exact mode always uses the public
exhaustive matcher until arithmetic and ranking errors are certified.
Require identical labels and scales there. A candidate for deployment
also needs zero guarded misses, scale agreement at rtol 2e-5 and
atol 2e-6, and a measured end-to-end benefit at no greater peak memory.
The benchmark reports synchronized setup, first and warm times in ms
and absolute PyTorch allocator peaks in bytes, including the retained
reference table and temporary buffers. These exclude driver and library
allocations. Check process memory separately before claiming savings.

With matching installed CPU, CUDA and CUDA lines wheels, the first
command checks SHA256 records, unpacking, exported symbols and formula
capacity without a compiler or card. `--catalog` binds the installed
runtime and verifies eight generated 2D and 3D coil signatures (FP32 and
BF16, forward and adjoint), a signal model and the BF16 normal in both
generic lines and cuFFT callbacks. It also executes the CPU references.
`--distribution` adds the other CUDA modules and checks cuFFTDx build
targets. It defers external cuFFT calls until a card is present.
`--device` checks the distribution and compares labels exactly and
complex scales and coil actions against independent double references at
the tolerances above. It reports the absolute PyTorch allocator peak
for the device workload, excluding external library and driver memory.
All commands disable JIT and remove compiler paths.

```sh
python -I tools/check_precision_cuda.py
python -I tools/check_precision_cuda.py --catalog
python -I tools/check_precision_cuda.py --distribution
python -I tools/check_precision_cuda.py --device
export PYTHONPATH=$PWD:$PWD/src/tests MRLANG_JIT=0 MRLANG_WISDOM=0
python -m pytest -q bench/test_dictionary_cuda.py bench/test_precision_cuda_wheel.py
python -m bench.dictionary_cuda --rounds 9
python -m bench.dictionary_cuda --atoms 65536 --rounds 9
for mode in fp32 fp16 bf16 int8; do
  ncu --metrics sm__inst_executed_pipe_tensor.sum -o "dictionary-$mode" \
    python -m bench.dictionary_cuda --family random --mode "$mode" --rounds 1
done
```

Attribute Tensor Core usage only to score GEMMs with matching
profiler counters and HMMA or IMMA instructions. Record SIMT or
unsupported runs separately. Use the unprofiled runs for timing.
No GPU result or change of production dispatch is implied.

Portable replay of one pass at 4,096 atoms across all 16 combinations
gave zero guarded label misses and maximum relative scale norm error
1.17e-7. The INT8 prefix omitted 50/64 near and 55/64 clustered winners.
These are CPU checks of the recovery logic, with no CUDA timing evidence.

For each method the untimed audit normalizes the original atoms and
queries independently in CPU complex128, one score tile at a time.
`min_ceiling_slack` measures the smallest gap between the reported
exclusion ceiling and the highest omitted score. Check for zero
`ceiling_violations` across all queries and zero `accepted_violations`
among those returned without fallback. A negative gap invalidates the
empirical bound even when the final label happens to agree. Finite
replay still supplies no machine-level certificate.
