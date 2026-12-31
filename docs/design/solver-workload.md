# Choosing a CPU solver for repeated acquisitions

Use `mr.tune_solve` for representative acquisitions with fixed controls,
image references when available, and a cotangent when replay includes
a data pullback. This already times the actual kernels, setup repeated
on each call, memory traffic inside the method, numerical retries,
convergence checks and optional pullback under the solver-array budget.
Only numerically accepted trials enter deployment pricing.

```python
# measured is a table collected for these trials on the deployment host.
def measure(policy):
    row = measured.get(policy.selected)
    return mr.SolveCosts(**row) if row is not None else None

batch = calibrated.for_workload(100, budget=1 << 30, measure=measure,
                                risk="worst")
print(batch.estimate, batch.estimates, batch.tuning_ns)
decision = batch.solve(data)
```

[The complete example](../../bench/solver_workload.py) constructs
measurements on demand. A trial without measurements is excluded.
A total peak above the allowance also excludes it. The caller must
profile the actual software, thread count, operator, data distribution,
device and derivative contract. The selector checks the CPU plan's
source and execution context before and after the callback. A saved
policy pins a numerical choice. Repeat profiling after changing the
environment. The measured peak is an admission estimate, with no
guarantee on future RSS, new inputs or contention.

For N acquisitions charge each surviving trial its one-time startup
premium plus N times the solve and extra movement cost. Round additional
bytes divided by measured throughput up to the nearest nanosecond.
Omit transfers already timed by the trial. Use the paired mean for the
observed workload or the slowest observed sample for every call with
`risk="worst"`. Both totals and the observed primal iteration range
are reported. These are sample scenarios, without a probabilistic
guarantee. Tuning cost is common and already incurred. Add it and any
offline profiling time separately when deciding whether to calibrate.
Trial rounds are bounded at 3–31. Rejected methods leave the pool.
Replay retains the existing stopping checks and explicit pins.

## CPU evidence

At cc65ca73 on Linux x86-64-v4, one thread, complex64, 12 observations,
four unknowns and 4,096 independent locations, positive damping 1.
The five warm samples per candidate include a data VJP. Require the
original normal residual at 1e−5 and relative image error at 1e−4.
Check the selected primal and VJP against independent complex128
linear algebra to 1e−4. Each eligible policy is exported and replayed
in a fresh process, including construction, one cold execution and
five warm executions. Use Linux VmHWM for the complete process peak,
including inputs, outputs, native libraries and allocator caches.
Subtract the median warm call and separate input copy from cold time
to estimate the startup premium. Imports precede timing. Measure an
additional 393,216-byte input copy per acquisition. Outputs stay local.

| Uses | Total ceiling in bytes | Selected | Mean forecast | Slowest-sample forecast |
|---:|---:|---|---:|---:|
| 1 | 1,073,741,824 | LSMR | 410 ms | 411 ms |
| 100 | 1,073,741,824 | CG | 2,266 ms | 2,372 ms |
| 100 | 286,830,592 | LSQR | 2,807 ms | 3,169 ms |

[Raw observations](data/solver-workload.json) include 2.85 s calibration
and every measured candidate. The tight ceiling is deliberately the
smallest observed high-water mark to exercise admission. Small differences
in process peaks can reverse across launches. See [matched measurements](solver-peaks.md)
for larger imaging operators. These choices illustrate sensitivity to
horizon and budget. They do not establish universal winners.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0
taskset -c 1 python -m bench.solver_workload
python -m pytest -q src/tests/test_{solve_cost,tune_solve,solve_policy}.py
```

## CPU selection review

- [x] 259.01–02 and .09. [Preview, override, lock and replay](solver-planning.md)
  including pinned numerical choices and derivative workspace.
- [x] 259.03–05. [Direct separation](solver-decisions.md),
  [elimination](elimination-decisions.md) and [packed local solves](packed-solve.md).
- [x] 259.06–07. [Preconditioners](preconditioner-selection.md)
  and [explicit-only methods](solver-planning.md#methods-kept-explicit).
- [x] 259.08. Estimate repeated deployment including total memory,
  movement, setup and sensitivity to the acquisition mix.
- [x] 259.10. [Imaging and derivative comparisons](solver-planning.md#imaging-comparisons)
  and [joint fit](echo-selection.md) including the custom mixed win.
- [ ] Actual A40 and available multi-device evidence remains separate.

The [isolated CPU wheel check](../../tools/check_solver_wheel.py) at
cc65ca73 passed 289 tests with zero JIT compilations, including
the workload controls, failure paths and derivative replay.
