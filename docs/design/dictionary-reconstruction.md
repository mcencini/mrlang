# Dictionary rounding inside a quantitative reconstruction (#254 M1)

Rounding raw atoms to FP16 changed **3 of 6,912** labels when fitting
the fixed FP32 reconstruction. Using that same rounded dictionary for
every projection inside FISTA changed **1,366** labels. The rate maps
still met the development thresholds in all twelve FP16 cases. BF16
passed ten and row-scaled INT8 passed none inside FISTA.

## Experiment

The [CPU driver](../../bench/dictionary_reconstruction.py) follows
the small inversion-recovery test in src/tests/test_dictionary.py.
Use 400 candidate rates from 0.3 to 6 per second, 40 frames at 50 ms
spacing and the same four leading right singular vectors for every
precision. Signals are $1-1.8\exp(-Rt)$, optionally multiplied by
$\exp(0.3iRt)$. Truncate the basis once in double precision before
rounding any rows. Simulate off-grid rates on 16 patches of a 24 × 24
image with complex scale, three smooth normalized coils and random
20% Cartesian lines per frame. Use two development seeds, both real
and complex tables, and no added noise, 40 dB or 20 dB measured
signal-to-noise norm ratio on sampled data. The truth is simulated
in the fixed subspace. This omits model mismatch.

The native CPU matcher exhaustively scores every row in FP32.
The input table is either unchanged or rounded once to FP16, BF16
or symmetric INT8 with one FP32 scale per atom across both components.
Widen before constructing the dictionary. Run the same three checks
on each table.

* **Final** matches eight iterations of SENSE CG.
* **Post** matches the same fixed FP32 FISTA image in all formats.
* **Iterative** starts at CG and runs 40 steps of native FISTA with
  step 0.95 and the table's InDictionary projection at each step,
  then matches that image. Normalized maps and an orthonormal basis
  give an encoding norm at most one before arithmetic rounding.

Compare against the same stage in the FP32 run. A case passes if
RMS rate drift is at most 0.02 per second, relative complex scale
error at most 1% and wrapped phase RMS at most 0.01 radians. These
are development thresholds, not clinical acceptance criteria. Labels
are reported separately. A gap at most 2e-6 between the two best
normalized scores marks an ambiguous voxel.

## Accuracy

[All 48 runs](data/dictionary-reconstruction.jsonl) include matched
indices as change counts, acquisition residual, image error and
per-stage metrics. Below are means over twelve iterative cases.
Bias and RMSE compare to truth. Drift compares to FP32.

| Input | Changed labels | Rate bias | Rate RMSE | Rate drift | Scale error | Phase RMS |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 0 | −0.00052 | 0.04510 | 0 | 0 | 0 |
| FP16 | 1,366 | −0.00057 | 0.04523 | 0.00978 | 0.181% | 0.00140 |
| BF16 | 2,689 | −0.00029 | 0.04664 | 0.01580 | 0.418% | 0.00278 |
| INT8 | 5,276 | 0.00259 | 0.09046 | 0.07509 | 1.148% | 0.00919 |

On CG images alone, FP16, BF16 and INT8 changed 474, 1,755 and
5,041 labels. On fixed FP32 FISTA images those counts were 3, 195
and 3,332. The feedback through the prior matters. With no added
noise INT8 iterative rate RMSE was 0.07051 versus 0.01516 for FP32.
At 20 dB these became 0.13035 and 0.10141.

Independent complex128 correlations use the same decoded atoms in
tiles of 16 voxels. All disagreements occurred in ambiguous voxels.
Maximum normalized score loss was 3.14e-7 or less. The complex scale
was checked against the selected row's direct least-squares solution.
For each table the native prior's backward pass at the CG image
agreed with the selected complex128 rank-one projector to 3.34e-7
maximum absolute error. This checks the fixed-label derivative only.
The dense checks cover matching and projection, not a second solver.

## Costs and limits

Warm median times in milliseconds include conversion, dictionary
construction, adjoint, CG and final fit. Total also includes FISTA
and matching its result. Simulation and independent audits are outside
the timer. The order was fixed with FP32 first on each new operator,
so cache setup and runtime variation prevent a speed comparison.

| Input | Through fit | Total | Raw bytes for real / complex |
|---|---:|---:|---:|
| FP32 | 23.95 | 73.92 | 6,400 / 12,800 |
| FP16 | 12.27 | 59.71 | 3,200 / 6,400 |
| BF16 | 13.83 | 72.09 | 3,200 / 6,400 |
| INT8 | 14.16 | 70.27 | 3,200 / 4,800 |

This isolates the numerical effect of storage rounding. The native
matcher still consumes FP32. Every run retains the original table
for comparison, decoded atoms, normalized wide rows, inverse norms,
parameter values, compiled tables, measurements and solver state.
The raw byte column describes the conversion input to widening.
Combined Linux process peak RSS reached 313,412 KiB including audits
and caches. No memory or latency saving is claimed. Native compact
execution, large 3D experiments, hardware comparisons and end-to-end
error guarantees remain open.

Run with native CPU solver, formula and encoding support.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.dictionary_reconstruction
python -m pytest -q bench/test_dictionary_reconstruction.py bench/test_dictionary_half.py
```
