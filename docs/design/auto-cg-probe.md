# When does a circulant pay for one CG solve?

This [CPU probe](../../src/tests/bench_auto_cg.py) starts #259 with
one user-specified system and algorithm. The only choice is whether
to build a circulant. A fresh call to the existing ADMM helper
`_precond.chosen` accounts for problem structure, iterations and
available memory. No change to public CG or its defaults.

## Eligibility

Construct the normal from the encoding and require a positive finite
shift in the normal FP32 range. For an exact AᴴA this gives a unique
solution. The shift is supplied by the experiment. Never insert one
to make preconditioning eligible. With A = [1 0] and b = (1,0),
one CG step from zero returns (1,0). Using the positive definite
inverse preconditioner [[2,1],[1,2]] gives (1,0.5). Both residuals vanish.
A singular problem therefore needs more information about which
solution the caller intended.

This probe assumes the encoding implements the intended normal to
sufficient accuracy. A positive shift alone cannot certify a perturbed
or [quantized normal](toeplitz-int8.md). Arbitrary user operators,
trained parameters and differentiation through the policy remain open.

## One CPU worker

Use 64 by 64 images, six smooth coil maps, a shift of 0.001 times
the estimated largest eigenvalue, up to 300 iterations and tolerance
1e-5. Warm each method once and alternate order across three measured
pairs. Total time includes proposal and setup. Recompute the relative
residual of the original shifted system independently after each solve.
Suppress speedups unless every run reaches tolerance.

| Input | Plain ms | Proposed ms | Setup ms | Spectrum KiB | Largest residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full grid | 3.43 | 3.74 | 0.20 | 0 | 1.26e-7 |
| Spiral | 40.77 | 35.17 | 13.00 | 16 | 7.62e-6 |
| Radial | 54.17 | 42.89 | 14.13 | 16 | 6.85e-6 |
| Three coefficients | 208.19 | 157.53 | 29.60 | 96 | 8.70e-6 |

The proposal declined on the full grid and still cost time to check.
On the other three examples the median ratio ranged from 1.16 to 1.32.
The last solutions differed by up to 0.123% in relative norm despite
meeting the same residual threshold. Spectrum size excludes temporary
storage and the extra CG vector. Peak memory, cross-machine timing,
accuracy over a wider distribution and end-to-end derivatives still
need measurement before adopting any automatic policy.

[Samples](data/auto-cg-probe.jsonl) used 262cde15 Python with the
existing Cloud CPU modules including the 83757ef8 lines build. These
short timings on a shared host are exploratory. With a CPU build and
the Python package on the path, run from the root with wisdom off.

```sh
MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/tests/bench_auto_cg.py
python -m pytest -q src/tests/test_auto_cg_probe.py
```
