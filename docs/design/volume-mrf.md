# CPU precision in quantitative MRF and Cartesian SENSE

This is a development study for [#254](https://github.com/mcencini/mrlang/issues/254).
The two programs test the public dictionary and operator selectors at the
point of use. Neither selector sees complete reconstructions when choosing.
All data are synthetic. All 47 arms met the numerical limits. We found
no evidence that automatic selection moves the speed–memory frontier.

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

### Results

Each pair gives the automatic result followed by the best eligible fixed
result for that column. The named method is one minimizer, including
ties. These runs compare deployment choices under the same budgets.
The fastest and smallest results need not be the same program.

| Case | Limit | Auto choice | Cold ms | Warm ms | Peak RSS MiB |
|---|---|---|---:|---:|---:|
| small | open | regrouped | 4856.5 / 1643.3 regrouped | 1478.5 / 498.6 regrouped | 383.0 / 383.0 ordered |
| small | tight | regrouped | 892.2 / 1340.6 regrouped | 406.7 / 466.6 regrouped | 383.5 / 383.5 compact |
| real | open | regrouped | 7003.1 / 2815.4 regrouped | 1204.1 / 503.6 ordinary | 447.8 / 447.8 ordered |
| real | tight | regrouped | 3859.1 / 3885.7 regrouped | 826.4 / 1223.0 regrouped | 432.2 / 432.2 compact |
| long | open | compiled | 2817.1 / 2440.6 ordinary | 91.1 / 92.1 ordinary | 447.8 / 447.8 compact |
| long | tight | compact | 4394.1 / 5459.2 compact | 1654.2 / 4067.3 compact | 368.1 / 368.1 compact |
| complex | open | regrouped | 8026.9 / 3241.5 ordered | 192.4 / 155.9 ordinary | 492.1 / 492.1 ordinary |
| complex | tight | regrouped | 15443.8 / 6143.0 regrouped | 219.8 / 128.8 regrouped | 500.8 / 500.8 compact |
| dynamic | open | compiled | 2353.2 / 1750.4 ordinary | 205.0 / 189.1 ordinary | 447.9 / 447.9 compiled |
| dynamic | tight | compact | 5005.4 / 3004.6 compact | 1920.8 / 1804.2 compact | 440.0 / 440.0 compact |

All 39 arms passed. Across both budgets and all methods, worst RMS T1
and T2 errors were 1.683% and 1.318%. Maximum relative errors were
0.747% in the coefficients and 1.502% in complex density. Phase stayed
below 0.00574 radians RMS and acquisition residuals below 0.892%.
The largest projection pullback defect was 1.80e-7 or less.

For the dynamic acquisition, both automatic plans recovered T1 and T2
within 1.681% and 1.318%, with 0.8911% acquisition residual. The
ordinary open plan reached 1.682%, 1.314% and 0.8904% respectively
(rounded). The tight budget reduced the retained automatic table from
7.35 to 1.13 MiB. Peak RSS fell by 7.9 MiB. The open case had already
reached its 447.9 MiB peak during atom generation. The tight case also
changed atom generation to streaming, so this peak difference cannot
be attributed to table compression alone. The budget ruled out ordinary
and compiled search. The remaining compact scorer took 334 ms for one
projection versus 26 ms on the compiled path. Its two warm FISTA loops
took 1,466 and 1,410 ms versus 55 and 50 ms. This is a recurring cost.
Automatic setup added a separate 1,242 ms on the tight path, compared
with 5 ms to construct fixed compact.

The open automatic cold runs all lost to the best fixed cold run.
Even repeated executions of the same selected method can disagree
substantially. For example, on the tight long case compact was the
only eligible candidate, yet the automatic run appears 2.46 times
faster warm. Treat small ranking differences and apparent wins as
inconclusive. Atom generation and the allocator can dominate peak
RSS. Tightening the budget raised the complex case peak by 8.8 MiB.
The original `bench_dictionary.py cpu 4 "5 of 5k"` smoke check also
returned 100% matching labels against exhaustive search. Its per-call
peak reset initially failed on read-only procfs. It now reports
unavailable there. The full matrix uses independent process high-water
marks and needs no reset.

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

| Limit | Method | Maps, mask | Cold ms | Warm ms | Retained KiB | RSS MiB | Residual | Image % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| open | auto | fb | 586.7 | 18.1 | 2376 | 273.3 | 1.908e-7 | 1.698 |
| open | bb | bb | 387.2 | 27.1 | 1224 | 268.2 | 1.434e-3 | 1.705 |
| open | bf | bf | 346.2 | 20.2 | 1296 | 268.5 | 1.434e-3 | 1.705 |
| open | fb | fb | 372.0 | 19.6 | 2376 | 269.5 | 1.908e-7 | 1.698 |
| open | ff | ff | 330.9 | 20.0 | 2448 | 269.5 | 1.908e-7 | 1.698 |
| tight | auto | bb | 449.8 | 16.6 | 1224 | 268.8 | 1.434e-3 | 1.705 |
| tight | bb | bb | 364.0 | 18.5 | 1224 | 268.2 | 1.434e-3 | 1.705 |
| tight | bf | bf | 511.3 | 20.3 | 1296 | 268.5 | 1.434e-3 | 1.705 |

All eight arms passed. The normal used 288 KiB of workspace in every
arm. Rounding just the binary mask is exact. Rounding the coil maps
increased the residual to 0.001434, still inside the declared bound.
Both automatic runs chose the storage format of the fastest warm fixed
run for their respective budgets. Their cold costs were 587 and 450 ms,
compared with 331 and 364 ms for the fastest fixed cold schedules.
The selected and fixed products are identical once prepared, so
differences in their warm timings do not demonstrate a speed advantage
from tuning. The practical benefit here is finding a feasible
representation when the original normal cannot fit.
