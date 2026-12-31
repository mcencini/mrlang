# Quantitative reconstruction with dictionary feedback on CPU

- [x] Compare ordinary and compact dictionaries in a complete subspace
  reconstruction, including every iterative projection and the final fit.

On eight paired development scans, the selected FP16 dictionary used
**89% less retained dictionary storage**. It won three timing pairs.
The warm median was slightly slower. The worst RMS rate drift was
0.00474 s⁻¹ despite 3,687 changed labels among 4,608 voxels. Use a
separate label criterion when atom IDs themselves matter.

## Reproduce

Use the native CPU formula, lines and solver libraries in a fresh
process. The [driver](../../bench/quantitative_integration.py) and
[raw record](data/quantitative-integration.jsonl) use the CPU paths from
0afbda39. Run from the repository root with the usual native environment.

```sh
export PYTHONPATH=$PWD:$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_JIT=1 MRLANG_WISDOM=0
taskset -c 3 python -m bench.quantitative_integration
python -m pytest -q bench/test_quantitative_integration.py
```

With seed 858, generate 16 off-grid relaxation rates per 24 × 24 scan,
spatially varying complex scale and three smooth normalized coils.
Use the inversion-recovery signal
`(1 − 1.8 exp(−Rt)) exp(0.3iRt)` at 40 times spaced 50 ms apart.
Acquire six random Cartesian lines per frame using centered complex128
PyTorch FFTs. Reuse the mask across scans. Add independent complex
noise at 1% of the measured signal norm, then round the data to
complex64. Simulation uses the complete time courses. The reconstruction
uses only the first four temporal singular vectors of a 4,096-row
dictionary spanning 0.3–6 s⁻¹, so truncation error is present.

Both runs target the same sampled least-squares objective subject to
each coefficient vector being a complex multiple of an atom. The compact
prior approximates this constraint by rounding normalized directions to
FP16 and scoring in FP32. We check feasibility against the original
complex64 atoms. For each scan both runs independently apply the adjoint
and eight CG steps, then 40 FISTA steps of length 0.95 with
`mr.priors.InDictionary`. The [test](../../bench/test_quantitative_integration.py)
counts 41 projections, one at the CG start and one per FISTA step.
The last dictionary match yields a rate and complex scale per voxel.
No derivatives are requested. Projection is nonconvex and this fixed
iteration comparison gives no global optimality guarantee.

## Setup and replay

One independent scan supplies the initial CG image to
[`mr.tune_dictionary`](dictionary-cpu-select.md). Request one match and
41 projections, a 0.02 s⁻¹ RMS tolerance on the calibration rate map,
five warm rounds and a 2 MiB retained dictionary allowance for both
policies. The selected method was ordered compact search. If the tuner
chooses ordinary storage on another machine the driver still runs an
explicit native FP16 comparison and records the actual tuner choice.

Construction of the encoding and normal took 453.74 ms. The first
adjoint and CG took 57.85 ms. Dictionary calibration took 616.03 ms,
including construction and first match and projection of each candidate.
The ordinary trial went first and incurred lazy initialization. These
setup measurements do not predict warmed execution speed.

| Measurement | Ordinary | Ordered FP16 |
|---|---:|---:|
| First complete run after calibration | 49.46 ms | 49.97 ms |
| Median of eight fresh scans | 34.64 ms | 36.23 ms |
| Retained dictionary bytes after first run | 1,233,920 | 131,584 |
| Worst relative acquisition residual | 0.010084 | 0.010087 |
| Worst RMS rate error against truth (s⁻¹) | 0.008827 | 0.008911 |
| Worst relative original atom fit error | 0.000199 | 0.000223 |
| Largest original normalized score loss | 3.06e−7 | 2.97e−7 |

Replay alternates order and includes adjoint, CG, FISTA and final match.
Simulation and independent audits are untimed. Retained bytes count
unique dictionary tensor allocations including parameter values and
native search tables. Peak Linux process RSS was 320,868 KiB including
imports, original tables, both policies, calibration, solver workspace
and audits. This peak cannot attribute a memory saving to either solve.

## Acceptance checks

Recompute the original sampled residual in complex128 with a separate
Fourier and basis product. A dense DFT checks this implementation on a
small image. Rescore every original atom in complex128 and compare the
returned scale times its selected original atom with the output image.
Require residual below 5%, RMS rate error below 0.1 s⁻¹, relative
fit error below 0.001 and normalized score loss at most 2e−6.
Also apply the [dictionary drift limits](dictionary-reconstruction.md)
to every fresh scan, independently of calibration. Relative scale drift
peaked at 0.188% against a 1% limit. Wrapped phase RMS peaked at
0.00180 rad against a 0.01 rad limit. The rate drift limit was 0.02 s⁻¹.
These are development checks on one synthetic acquisition family.
