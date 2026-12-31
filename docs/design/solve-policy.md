# Replay a measured CPU solve

For a fixed encoding and positive damping, save the numerical choice
from [CPU tuning](cpu-integration.md#timing-a-solver-policy) as plain JSON.

```python
import json
from pathlib import Path
import mrlang as mr

plan = mr.tune_solve(mr.LeastSquares(encoding, data, damp=0.1),
                     memory="128MiB", accuracy=1e-5, rounds=6)
path = Path("solve.json")
path.write_text(json.dumps(plan.export(), allow_nan=False))

# Another process may rebuild the same fixed encoding.
policy = mr.load_solve_plan(encoding, json.loads(path.read_text()))
decision = policy.solve(next_data)
print(decision.result.method, decision.precision, decision.result.reason)
```

The measured plan can retain an automatic baseline. Export instead
pins the observed method (direct, CG, LSQR or LSMR), the factor precision
where applicable, Jacobi scaling and the optional Toeplitz route.
Pointwise direct solves have no dense factor precision. Export refuses
a baseline with different methods or precisions across timed samples.
The record includes damping, accuracy, iteration cap, residual check
interval, solver memory allowance and whether to use implicit derivatives.
It contains neither measurements nor the tensors.

Version 1 requires complex64 CPU data, the same PyTorch thread count,
outer memory budget, factor sequence, logical shapes, transform options
and compact weight contents. Binding hashes those inputs. Reuse checks
tensor versions and bindings. Keep the encoding fixed, including through
backward, and avoid writes that bypass PyTorch version counters.

Replay calls the ordinary solver with the pins and no timing trials.
Eligibility, workspace admission and original equation checks still apply
to new inputs. An infeasible pin may fail at execution. The guarantee
covers the numerical choices above for an unmodified record. Iteration
counts, tiling, compiled schedules, bit patterns across machines, speed
and total peak RSS are outside that guarantee.

Run `python -m pytest -q src/tests/test_solve_policy.py` with the CPU
libraries. This checks fresh encodings, altered settings and weights,
dense references, Jacobi and a convolution solve with data derivatives.

## Keep the method fixed while tuning

Use `mr.tune_solve(problem, method="cg")` to compare plain and Jacobi
CG without attempting another solver. LSQR and LSMR have the same
option. With `method="direct"`, only direct factor policies compete.
With eligible Cartesian field mixtures, CG can also compare independent
and [Schur field splits](field-split.md). Only CG and auto allow
`try_toeplitz=True`. If no permitted choice
succeeds, calibration raises. Ordinary `mr.solve` calls are unchanged.

## Check the reconstruction before ranking by speed

A small normal residual can coexist with large error in a weakly
observed direction. When accurate independent reconstructions are
available, require every trial to reproduce them.

```python
plan = mr.tune_solve(
    problem, samples=[another], references=[ref_first, ref_another],
    accuracy=1e-5, max_image_error=0.01, rounds=4,
)
for trial in plan.trials:
    print(trial.method, trial.rejection,
          [sample.relative_image_error for sample in trial.samples])
```

Supply one fixed, finite, nonzero complex64 or complex128 CPU image per
acquisition, starting with the original. Each must solve the **same**
problem, including damping, weights and normalization. A noise-free
phantom generally does not solve a damped fit to noisy data. Use the
relative L2 distance to the reference, evaluating the difference in
complex128. All candidates still have to meet the original residual
test. The calibration cost includes validation, while candidate timings
exclude it. Reference images and temporary comparison storage are outside
the solver-array budget. Neither the plan nor its export retains images.

This empirical screen concerns only the supplied primal examples. It
does not bound new images or gradients. In particular, keep checking the
quantities of interest separately on independent data. In a one-thread
CPU run on the [condition sweep](solver-acceptance.md#sensitivity-to-the-stopping-test)
at condition 100,000 and damping 0.01, a 1% limit rejected the LSMR
trial (3.11% image error despite passing the normal residual) and kept
CG, LSQR and double direct. This ranking can vary by machine.
`src/tests/test_solve_accuracy.py` reproduces the failure mode using
two independent directions with singular values 1 and 0.001.
