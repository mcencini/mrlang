# Estimate original residuals without retaining FP32 maps (#254 M3)

The [CPU experiment](../../bench/cg_map_budget.py) keeps BF16 coil maps
and one byte of local error information per site. The original FP32 maps
are released before solving. At a 1% relative normal residual budget the
local estimate admitted 18 of 24 systems, versus three with a single
global estimate. At 1e-5 both refused all 24. Checking only the rounded
operator would have incorrectly accepted every system at that tolerance.

These are approximate solves. The estimate does not replace the original
FP32 checks required for [strict refinement](cg-refinement.md). A refusal
requires retaining or recreating the original encoding for another solve.
No production precision policy changed.

## Real-arithmetic argument

Let A use original maps and Q use their BF16 versions. Both apply
coil multiplication followed by centered unitary Fourier transforms
and the same binary sampling mask. Form b once with A. Solve the shifted
normal system using Q. At site i, let dᵢ be the Euclidean norm across
coils of the map difference. Let δ = max dᵢ and let a and q be the
corresponding maximum norms of original and rounded coil vectors.
Fourier transformation preserves norms and masking cannot increase them.

For E = A − Q, the discrepancy is AᴴA − QᴴQ = AᴴE + EᴴQ. Consequently,
for r = b − QᴴQx − λx, the original residual norm is at most

    ‖r‖ + a ‖d ⊙ x‖ + δ ‖Qx‖.

The global estimate replaces both extra terms by (a + q) δ ‖x‖.
Divide by ‖b‖ in both cases. The local version rounds d up into
255 equal intervals, checking the decoded envelope against the measured
double-precision values. The shared scale is zero for exact maps.
Nonfinite map statistics and invalid residuals are refused. This argument
does not bound FP32 FFT, CG or reduction roundoff. The benchmark audits
each estimate against a complex128 dense reference after solving.

## Accuracy and cost

[Records](data/cg-map-budget.jsonl) cover the [same development
fixtures](cg-cost.md). Four coils on a 16×16 grid, seeds 254–259.
Median relative errors and estimates in percent, with median time for
three warm solves per seed including the final estimate. CPU 2, one
worker, native CG with counted normal callbacks.

| Sampling | Shift | Global | Local | Actual residual | Image error | Solve ms | Check ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50% | 0.1 | 0.99 | 0.62 | 0.18 | 0.20 | 2.06 | 0.32 |
| 50% | 0.001 | 1.37 | 0.81 | 0.23 | 0.28 | 2.52 | 0.37 |
| 20% | 0.1 | 1.50 | 0.80 | 0.17 | 0.30 | 2.36 | 0.32 |
| 20% | 0.001 | 3.92 | 1.66 | 0.32 | 13.21 | 5.99 | 0.39 |

At 0.5% both estimates refused every solve despite every original
residual meeting the target. At 2% the local estimate admitted all
systems. The weakly shifted, sparsely sampled group still had median
image error above 13%. Residual acceptance alone cannot promise
quantitative image accuracy.

Map payload fell from 8,192 bytes to 4,384 (4,096 BF16, 256 codes,
32 scalar bytes), a 46.5% saving. The test verifies release with a weak
storage reference and rejects a budget one byte short. This budget excludes
Python object overhead, masks, data, solver and estimate workspaces,
and setup including original and widened maps. Setup including RHS
formation took 6.63 ms at the median. Combined Linux process peak RSS
reached 317,896 KiB including diagnostics. No peak-memory claim.

Run with CPU solver and encoding support from 48cee76e plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_budget
python -m unittest bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream
```
