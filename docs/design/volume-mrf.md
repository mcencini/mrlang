# CPU precision in quantitative MRF and Cartesian SENSE

This is a development study for [#254](https://github.com/mcencini/mrlang/issues/254).
The two programs test the public dictionary and operator selectors at the
point of use. Neither selector sees complete reconstructions when choosing.
All data are synthetic.

## Reproduction

Use a Linux checkout with CPU kernels including EPG, SENSE, lines,
solvers and formula. Start each command in a fresh process. To compare
plans, pin execution to one physical CPU and leave it free of other jobs.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
export MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
MRLANG_LINES_CPU=0 taskset -c 1 python -m bench.volume_mrf > mrf.jsonl
taskset -c 1 python -m bench.sense_precision_frontier > sense.jsonl
python -m bench.volume_mrf --compare mrf.jsonl
python -m pytest -q bench/test_volume_mrf.py
```

These measurements used an Intel Xeon Platinum 8573C, Linux, Python
3.12 and PyTorch 2.16.0+cpu. The source matches d543d71c. We built a
local x86-64-v4 subset of the AOT catalogs using LLVM 18. The formula
module used GCC 14 at -O3 and the solver module used GCC 14 at -O1.
Use the normal release build for deployment estimates. The MRF runs
used plain CPU kernels to keep all five cases on one backend. The
Cartesian precision experiment needs generated CPU passes. Initial
environment checks failed while the runtime, FFT, Mix and pass libraries
were absent. We built them before measuring those arms.

Each arm runs in a fresh fork after imports, with one worker. The driver
shuffles the arms with seed 25420. We used three invocations of
`--case` for `real small` on CPU 1, `long complex` and `dynamic` on CPU 4.
Concurrent builds and tests shared the CPU quota during these runs.
Timing differences between replays of the same method show substantial
host noise. CPU wall times include setup and
conversion. A cold run starts with no prepared dictionary or normal.
A warm run repeats the same reconstruction, recomputing the right side.
Fixture simulation and reference checks are outside the timed interval.
Linux peak RSS includes the interpreter, allocator, inputs, synthetic
data and preparation. It is measured after all timed solves and before
reference checks. The tight configurations combine an MRLang workspace
budget with a retained-storage limit and measure whole-process peaks
separately. Neither limit caps process RSS.

## Fingerprinting

[Driver](../../bench/volume_mrf.py) · [Measurements](data/volume-mrf.jsonl)

The [#150](https://github.com/mcencini/mrlang/issues/150) dictionary
benchmark and this study use the [same simulator](../../src/tests/mrf_dictionary.py).
It applies a 500-pulse, 20-state MRF train on a log T1/T2 grid with
T2 ≤ T1. The leading eigenvectors of the temporal Gram matrix form
the compression basis. The tight path accumulates the Gram matrix in
blocks of 8,192 tissues and regenerates the signals for projection.
The open path keeps all blocks. Both include the full basis calculation
and atom generation in the cold total.

| Case | Spatial shape | Rank | Rows | Acquisition |
|---|---|---:|---:|---|
| small | 256 × 256 | 5 | 5,075 | Compressed |
| real | 16 × 64 × 64 | 5 | 36,881 | Compressed |
| long | 8 × 32 × 32 | 10 | 36,881 | Compressed |
| complex | 8 × 32 × 32 | 5 | 36,881 | Compressed with off-resonance |
| dynamic | 8 × 32 × 32 | 10 | 36,881 | 500 time points |

Four ellipsoidal tissue regions use the nearest grid points in log space
to (420, 45), (850, 80), (1290, 93) and (1900, 140) ms. Complex density
varies smoothly within each region. We encode with four normalized coil
maps, centered unitary Fourier transforms and complex Gaussian noise
scaled to 0.003 of the data norm. Compressed cases sample lines per
coefficient with probability 0.77 plus four central phase-encode lines.
The dynamic case samples 32 of 256 lines per pulse without replacement.
It generates the acquisition from the **uncompressed** tissue responses
and reconstructs in the rank-ten subspace. By linearity, transforms of
the four tissue images suffice to synthesize every acquired line.
An independent dense DFT test checks this calculation on odd and even
spatial dimensions. These are CPU-sized volumes with on-grid tissues.
No claim extends to patient data, off-grid bias or a 256³ deployment.

Each cold solve includes the dictionary simulation, encoding and normal
setup, adjoint, eight CG iterations, dictionary setup (including selection
when applicable), three FISTA steps with step size 0.95 and the final
parameter fit. A test counts four projections in FISTA. The selector
calibrates on a strided sample of 2,048 CG voxels with a 0.05 log-parameter
RMSE limit, one match and four projections. It compares all eligible
default fixed methods. Ordinary uses FP32, compact uses FP16 directions,
ordered and regrouped add indices for short signals, and compiled decodes
the long compact directions for the formula backend. Tight runs set
32 MiB for workspace and 64 bytes per row for retained dictionary
storage after projection and matching. Calibration, caller-owned atoms,
derivatives and outputs are outside that retained storage. The archive
includes rejected methods. Warm time is the median of two replays.

Acceptance uses the original tissue and data rather than agreement with
the selected calibration labels. T1 and T2 each allow 2.5% RMS relative
error. Image coefficients and complex density each allow 2% relative
norm error. Phase allows 0.02 radians RMS and the independently recomputed
acquisition residual allows 1% relative error. A separate timed backward
pass checks the fixed-label projection identity `P* P x = P x` to 1e-5
relative error and records the peak RSS including this check. This tests
a projection pullback away from label changes. It does not differentiate
the selection decision.



## Cartesian SENSE

[Driver](../../bench/sense_precision_frontier.py) · [Measurements](data/sense-precision-frontier.jsonl)

The second experiment fits a 192 × 192 complex image with eight normalized
random coil maps, a 65% sampling mask and 12 steps of CG with damping
coefficient 0.01. The right side uses the original maps. The generated
normal product can store the maps and mask independently in FP32 (`f`)
or BF16 (`b`). The first letter denotes maps. We enumerate these fixed
schedules and use `tune_precision` on the same operator and right side
for 12 expected uses. The tight path allows 2.25 MiB MRLang workspace
and 44 bytes per pixel for the generated normal including its own
workspace. Both full-map schedules exceed this limit before lowering.
Original inputs and right-side preparation still contribute to RSS.

Cold time includes operator preparation, the initial adjoint, precision
lowering or tuning and CG. Warm time is the median of five new adjoints
and solves on the prepared normal. We require coefficient bounds at most
0.02, relative image error below 2% and an original-system relative
residual below 0.002. The latter uses separate complex128 centered FFTs
with the original maps, mask, data and regularization term.

