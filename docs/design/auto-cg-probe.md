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

## Does the choice survive a change of shift?

On the same four inputs, sweep the shift from 0.0001 to 10 times the
estimated largest eigenvalue. The original proposal pays setup at every
shift on all three non-Cartesian problems. At ratios 0.1 and above this
took over 25% longer than plain CG on all nine comparisons.

Test one cheap screen. When the structural and iteration guards allow
setup, apply the normal N once to the right side b and compute
`q = Re(bᴴNb) / (bᴴb)`. Skip the circulant when
`sqrt(1 + q / lam)` is below the existing minimum iteration count for
setup (10). This is a heuristic motivated by the square root of the
condition number in the CG convergence estimate. A single direction
can miss large eigenvalues. The estimate neither guarantees convergence
nor changes the requested stopping criterion. The shift sweep informed
the heuristic, so these are exploratory results.

| Relative shift | Spiral | Radial | Basis |
| --- | ---: | ---: | ---: |
| 0.0001 | 1.25 / 1.38 | 1.48 / 1.25 | 1.74 / 1.82 |
| 0.001 | 0.98 / 1.34 | 1.24 / 1.34 | 1.45 / 1.18 |
| 0.01 | 1.00 / 1.04 | 1.14 / 0.96 | 0.99 / 0.91 |
| 0.1 | 0.59 / 0.91 | 0.51 / 1.17 | 0.55 / 0.92 |
| 1 | 0.21 / 0.72 | 0.39 / 0.79 | 0.63 / 0.89 |
| 10 | 0.32 / 0.79 | 0.31 / 0.94 | 0.40 / 0.75 |

Each pair shows plain time divided by total time for the original
proposal and screened proposal respectively. Each has its own plain
control. Medians include setup and the extra product. All measured
residuals passed. Both skip the grid, where even the identical solver
varied appreciably in these short timings. The screen chose the
circulant for the first two ratios alone and reduced slowdowns over
25% from nine to four of the 18 cases above. The extra product can
itself cost too much on easy solves. Keep this policy experimental.

[Raw pairs](data/cg-shift.jsonl) used the same Cloud CPU modules,
one worker pinned to core 3 and Python from dc9b70d5. Run
`python src/tests/bench_cg_shift.py` with the environment above.
