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
