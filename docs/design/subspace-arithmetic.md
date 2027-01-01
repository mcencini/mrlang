# Native BF16 arithmetic in CPU temporal analysis

**Keep full precision as the CPU default.** On three synthetic MRI
workloads, native BF16 dot products with FP32 accumulators beat the
current BF16 storage path. FP32 was faster still, including when both
precisions used the same library. BF16 also missed the tighter accuracy
limits. There is no case here for an automatic production rewrite.

## Contraction and checks

The [driver](../../bench/subspace_arithmetic.py) applies a fixed real
temporal basis W to complex echo frames X. Compare five ways to evaluate
Y = WX at the same rank.

- Public `mr.Mix` with FP32 weights and complex64 frames.
- Public `mr.Mix(..., storage=torch.bfloat16)` with BF16 weights.
  This changes storage alone.
- PyTorch FP32 matrix multiplication on interleaved real and imaginary
  columns, with highest FP32 precision and autocast off.
- oneDNN FP32 matmul on the same interleaved columns.
- oneDNN BF16 matmul. Round W once and round both components of X to
  BF16 per application. Accumulate and return FP32 components. There
  is no intermediate BF16 output rounding.

A [benchmark binding](../../bench/subspace_arithmetic.cpp) delegates the
whole multiplication to oneDNN with strict arithmetic, strict accumulation
and an explicit scratch allocation. The primitive descriptors reported
`brg_matmul:avx512_core_bf16` and `brg_matmul:avx512_core` for the
two modes. The driver requires evidence of a BF16 or AMX implementation
to report native BF16. The binding is for serial measurements with fixed
contiguous CPU frames, no training or differentiation. It adds no kernel
or runtime dependency to MRLang.

Use the leading left singular vectors of a real exponential dictionary of
256 rates spanning 0.25 to 4.25 s⁻¹. Echo times cover 0.01 to 0.8 s.
Each voxel has signal exp(−tR + 0.4iR) with R from 0.3 to 4 s⁻¹ and
independent complex Gaussian noise scaled by 0.001. SVD and generation
use double precision. Round the basis to FP32 and frames to complex64
once before establishing the complex128 contraction reference.

Check relative Euclidean coefficient error. Then expand the coefficients
with the same original basis and estimate the decay rate by least squares
on the log magnitude versus time with a free intercept. This high-SNR
fixture has no background. Expansion, log and reduction use double
precision for **every** method. Report RMS rate change from the reference
and RMS error against truth separately. Reject nonfinite calibration
outputs and invalid logarithms. The benchmark checks these particular
inputs, without certifying other acquisitions.

The [tests](../../bench/test_subspace_arithmetic.py) check odd shapes,
complex phase, overflow, forward and reverse differentiation refusals,
and compare with independently rounded operands multiplied in complex128.
A sum of 1 and 2⁻¹⁰ survives although its BF16 representation rounds to 1.
Conversely a true difference of 2⁻¹⁰ between nearby echoes is lost when
the two inputs round to the same value. Wide accumulation cannot recover
that difference.

## Paired measurements

[Records](data/subspace-arithmetic.jsonl) cover one Xeon Platinum 8573C
thread on a shared host, PyTorch 2.16.0+cpu, system oneDNN 3.7.2 and
a local CPU build at c1d9e93d. The table gives median milliseconds over
ten warm calls, rotating the order. The native column includes input
conversion. A separate replay splits that conversion from multiplication
of already packed input. Individual medians need not sum to the combined
median. Descriptor construction, first call, validation, synthesis and
rate fitting are outside the warm times. The records include setup,
first call and every warm sample. First calls may reuse compiler caches.

| Frames × rank × voxels | Mix | BF16 storage | PyTorch FP32 | oneDNN FP32 | Native BF16 | Pack alone | Prepacked BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 × 4 × 4,096 | 0.060 | 0.597 | 0.077 | 0.082 | 0.166 | 0.088 | 0.073 |
| 64 × 8 × 16,384 | 0.996 | 15.31 | 0.702 | 0.850 | 1.746 | 0.798 | 0.936 |
| 128 × 16 × 32,768 | 11.51 | 174.69 | 8.18 | 7.68 | 24.54 | 8.91 | 8.18 |

Each fresh BF16 image costs 0.5, 4 or 16 MiB of temporary storage while
the original remains live. Native BF16 scratch took 4,992, 9,088 and
17,280 bytes respectively. Packing alone took longer than the fastest
FP32 contraction on all three shapes. Even reusing prepacked frames
failed to beat the best FP32 median on these inputs. Timing differences
at this scale may vary with CPU contention.

| Rank | BF16 coefficient error | BF16 rate drift (s⁻¹) | BF16 rate error (s⁻¹) | FP32 Mix rate error (s⁻¹) |
|---|---:|---:|---:|---:|
| 4 | 0.000718 | 0.001768 | 0.003521 | 0.003039 |
| 8 | 0.000810 | 0.001568 | 0.002670 | 0.002154 |
| 16 | 0.000799 | 0.001005 | 0.001806 | 0.001496 |

All five methods met the development limits of 0.002 relative coefficient
error and 0.002 s⁻¹ RMS drift. Only the three FP32 methods met 0.0001
and 0.0001 s⁻¹. The fastest eligible warm route was the same at both
thresholds for each shape. This is a local CPU comparison. It leaves GPU
Tensor Core benchmarking and whole-program precision selection open.

## Reproduction

Use an available BF16 CPU core, oneDNN 3 with BF16 support and matching
3.x API, g++, PyTorch with oneDNN headers and the usual CPU JIT environment.

```sh
export MRLANG_JIT=1 MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 python -m bench.subspace_arithmetic
taskset -c 4 python -m pytest -q bench/test_subspace_arithmetic.py
```

## CUDA handoff (#254.14)

[Device replay](../../bench/subspace_cuda.py) uses the same three
shapes, stored inputs, CPU complex128 reference and two accuracy gates.
Compare the existing Mix kernels, BF16 storage, FP32 matmul and native
FP16/BF16 inputs with FP32 reduction **and output**. Keep autocast, TF32
and reduced-precision reductions off. The timed pipeline includes fresh
input conversion, temporal analysis and a complex128 synthesis and
log-linear rate fit on the card. The worse of device and independent
host RMS rate drift determines eligibility alongside coefficient error.
Rank does not change.

With installed AOT wheels, Ampere or later and CUDA PyTorch supporting
`torch.mm(..., out_dtype=torch.float32)` for the two low formats, run

```sh
export MRLANG_JIT=0 MRLANG_WISDOM=0
python -m pytest -q bench/test_subspace_cuda.py
python -m bench.subspace_cuda --rounds 9
for mode in fp32 fp16 bf16; do
  ncu --metrics sm__inst_executed_pipe_tensor.sum -o "subspace-$mode" \
    python -m bench.subspace_cuda --mode "$mode" --frames 128 --rounds 1
done
```

Check HMMA and Tensor Core counters on the analysis GEMM itself. Use
unprofiled times for decisions. Compare setup, first, warm contraction
and warm full pipeline milliseconds. Peaks are absolute PyTorch allocator
bytes, with the resident baseline and logical fresh pack size reported
separately. Check external allocations before claiming a memory benefit.
A faster contraction alone cannot justify deployment if the full pipeline
loses, accuracy fails, or the memory budget is exceeded.

The three-shape software replay on CPU admitted Mix and FP32 alone at
the strict gate and all five methods at the relaxed gate. This verifies
the comparison and its thresholds. Physical GPU arithmetic, peak memory,
launch attribution and performance remain outstanding.
