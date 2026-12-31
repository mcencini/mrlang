# Historical planner replay for #412 S1

Run from the repository root with a CPU lines library, C++17 and PyTorch.

```sh
PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.schedule_history
PYTHONPATH=src python -m pytest -q bench/test_schedule_history.py
```

Each JSON line contains the ordinary CPU planner report from `_composed.told`,
a separate structural probe and the error of the public normal against
explicit complex128 coil sums and centered transforms. The structural probe
calls `compose::detail::planned` on live factor records with three spatial
axes, default limits except for table support and a grouping cap of 1024.
This tests representability independently of which schedule a particular
backend accepts. The public CPU path can use separate picks around a round
where the structural probe puts the table in the transform.

Five 16³ development examples with eight coils on 8c4861d7 gave relative
errors below 1.2e-7. The following checks exercise properties of the plans.
No historical issue number is an input to a decision.

| Regression | Planner observation | Control |
| --- | --- | --- |
| #332 repeated real sampling | Eight squared middle weights, one per coil | Identical values in distinct storage give sixteen ordinary real weights |
| #372 partial Fourier | A 2 × 2 lattice with 3/4 coverage on the second axis produces eight table-fed ROUND passes in a single group | Before lattice reduction the plan has 24 passes and no table loads |
| #402 whole planes | A mask constant along any one of the three axes gives one plane group | A fully varying volume gives none |

The #372 probe establishes the grouped fold shape that can feed coil
retention. It cannot say whether a particular launch keeps a sum in shared
memory. The #402 probe reaches the plane grouping rule without measuring
registers or spills. Likewise, `moved_bytes` is the planner estimate. Neither
the CPU trace nor the structural probe identifies a compiled card kernel.
Joining per-kernel resources to launches and linking remembered decisions
to original trials remain separate S1 obligations.

## Enumeration and execution checks

The probe also enumerates `compose::plans` twice on the same live factors,
changing only `Limits.tables`. The reference stays fixed. Under each set
of limits it counts matching eligible and uncompiled candidates using
`detail::same`, the planner's structural comparison. It asks for the
reference by name and checks the restored layout with the same comparison.
A printed plan name alone cannot establish equivalence.

The Python report links that name to CPU choices in the same factorization
via `reference_routes`. Each eligible pass route is rebound by its exact
name, checked against the trace's moved bytes, workspace and launch count,
then run directly. The separate `kernels` choice binds the kernels of the
parts. `route_errors` records errors against the independent complex128
reference. Missing, duplicate, inconsistent or numerically wrong eligible
routes fail the replay. The recorded byte and launch counts are planner
estimates, not hardware observations.

On the Linux CPU development build at b8efe7fc, with wisdom disabled and
both OMP_NUM_THREADS and MKL_NUM_THREADS set to the column count, the
five inputs gave the following numbers of executed CPU choices.

| Input | One thread | Four threads | Structural reference without tables |
|---|---:|---:|---|
| Volume | 6 | 6 | Listed and restored |
| Partial Fourier | 20 | 22 | Uncompiled |
| Readout axis 0 | 14 | 16 | Listed and restored |
| Readout axis 1 | 13 | 15 | Listed and restored |
| Readout axis 2 | 11 | 11 | Listed and restored |

All 64 and 70 executions had relative error below 1.18e-7. Enabling
tables in the native probe admitted and restored all five reference
layouts. In particular, the partial Fourier `<round1>` layout is absent
from eligible CPU routes because of a kernel limit. The CPU trace labels
this refusal `not_representable` with reason “samples added up beside a
transform”. The native experiment separates that limit from a search
omission. The selected CPU route used explicit picks around the round.
This is no evidence about register use or actual coil retention on a card.
