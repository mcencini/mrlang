# Byte counts in CPU reconstruction plans

[SolverPanels.lean](../../verification/MriVerification/SolverPanels.lean)
checks two integer decisions used by [the CPU planner](../../src/mrlang/_precision_solve.py).
Run it from the repository root with the pinned Lean 4.19.0 toolchain.

```sh
lean verification/MriVerification/SolverPanels.lean
```

## Choosing a tile

In `_aliases` and `_adjoint_layout`, take `sites` to be the number of
independent groups, `base` the solver bytes charged once, `panel` the
positive per-group byte estimate, and `cap` the effective byte budget.
The latency policy admits a group only when `base + panel ≤ cap` and
limits a tile to 1024 groups.

* `admissible` characterizes all positive widths satisfying the three
  limits, including the case where the budget falls below the base.
* `selected` proves that after admission the selected width is positive
  and that the modeled peak is at most the budget.
* `next_rejected` proves that if more sites remain and the 1024 limit
  has not been reached, one extra group would exceed the budget.

Memory priority can deliberately run one group. The same admission
test covers that choice. A separate cap on the Gram in private experiments
can further restrict the width.

## Paired CG

In `_iterate`, S and L are the smaller and larger vector byte counts.
The paired plan runs the two solves at different times. Both recurrences
use four short vectors and one long vector. Checking the wide equation
can instead use three long vectors and a short vector. `compact_fits`
shows exactly when the budget covers both phases. `savings` proves the
reduction from the ordinary paired peak of 4L + S is min(3(L − S), L).
For the eight-coil 64×64 complex64 example, S = 32 KiB and L = 256 KiB,
so the reduction is 256 KiB.

These theorems use natural numbers. They do not prove that the Python or
native code implements the model, that the listed arrays cover every
allocation, or that floating-point results meet an error tolerance.
The executable boundary and actual batch checks are in
[test_problem_solve.py](../../src/tests/test_problem_solve.py) and
[test_problem_grad.py](../../src/tests/test_problem_grad.py).
