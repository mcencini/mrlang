# Native slab candidates for the solver list

First independent slice of Part 2.1 of #151; see [whole-step.md](whole-step.md)
and [solvers.md](solvers.md). No change to a running solve yet.

`runtime/common/arrange.h` already asks the cost model for an axis order
and a size of the places to solve together; `cost.h::places_at_once` and
`items_at_once` choose sizes. `_places.py`, `_layout.py` and `_each.py`
still construct and apply an outer layout, or isolate the linear solve
using `runtime/parts.h` (`Cut` / `solve_apart`). The solver loop itself
already runs in C++. The missing pass is analysis of the *list*: ranges
which can run on a few places even when an adjacent prior mixes them,
and their arrays and other working memory. It belongs before
`Step::repeated` in [list.h](../../runtime/common/list.h), not in another
Python list of acquisition forms.

## A split is a capability, not a shape guess

`runtime/common/step_slabs.h::analyze` takes the actual native
`list::Step`, one candidate logical axis and extent, an array-axis
binding for each numbered array, and a restricted-kernel capability
and scratch bound for each node. It identifies maximal contiguous
admissible spans and a conservative slab width for each span. No
tensor values are inspected or allocated by the planner. Repeat this
analysis for candidate axes, as permitted by the same layout policy.

An array's dimension must be identified explicitly: a TGV field or
subspace tensor can have a leading direction/coefficient axis not
present in the image. Equal lengths are not evidence of the mapping.
A shared read can be invariant across places; a shared write, unknown
binding, unproven restriction, or a node whose `across` includes the
chosen logical axis ends a span. The restriction must establish
disjoint writable addresses between places (including those of
aliased views), correct sliced layouts, and equivalent arithmetic
without cross-place side effects. A kernel must be valid at every
positive width within the cap.

In particular, `across==0` is necessary, but not sufficient. In the
current IR DOT, SQUARE and NORM say zero although they produce whole
image scalar effects. Conditional nodes, SOLVE (its reductions,
tolerances and stopping policy are not spatially pointwise), opaque
PROX/STEP/BACK, operations with learned scalar outputs, and unknown
operation kinds remain barriers in this first analysis. The pass does
not split one of these by using an equally sized array or by relaxing
a tolerance. A separate solver-specific admission must reuse
`runtime/parts.h::solve_apart` and `Cut::limit`; it must preserve the
existing tolerance and numerical convergence guarantee, not assume the
finite-iteration trajectory of a whole CG is identical to that of
several local CG solves. Until that is established, SOLVE stays whole.

## Holding arrays and finding a width

Reuse `Node::reads/writes` from `runtime/common/list.h` to see additional
arrays, not just the terms of a sum. For each candidate span, a temporary
is tile-local if its entire lifetime is inside the span, the first
write precedes every read, and it is not an input, output, constant,
saved array or state carried between turns. Anything crossing the
span, or explicitly kept by the caller, stays full-sized. Arrays
read before their first write cannot be scratch. This requires the
existing list semantics that a declared initial write makes the
entire array for that place, not only part of an uninitialized region.

Let R be the bytes of these full arrays plus the caller's other
resident bytes (including weights, externally held vectors and any
allocator cells retained outside this span), L the sum of bytes of
all tile-local arrays *per place*, and F_i and P_i the fixed and
per-place scratch of operation i. The conservative allocation
condition for width w is

```
R + F_i + w (L + P_i) <= budget            for every i in the span
```

The planner accounts for all tile-local arrays even when an ideal
liveness allocator could reuse several, and reports a separate
live-by-operation peak for future allocation/reuse. The supplied
scratch estimates must include staging/packing, gathered maps, vendor
workspaces, lowered scratch not represented as a numbered array, and
any additional retained room. An executor must release dead arrays
outside the span or count them in its resident memory. These are
bounds for explicit tensor/workspace storage under this ownership
model, **not** measured peaks or a bound on allocator/device overhead.

A caller supplies the cap from existing axis/place/frame cost rules
(0 means prefer the whole extent if it fits). The pass computes the
largest admissible cap under the common budget, balancing the width
like `cost.h::even` so the final tile costs less extra work, without
overflowing ceil-division. If a single place cannot fit, width is 0
and the span is not admitted for this budget; do not silently allocate
it whole. An extent-sized width is already whole, not a cut. Invalid
shape, index or checked byte arithmetic declines the plan. No new
timing model or arbitrary performance threshold is introduced.

Fixed-width kernels can keep their existing AOT ABI. `tile` describes
the last tile as in `parts.h::Cut`: use a full-width address window
ending at the last place; mask the already committed prefix, write
only the fresh suffix. The committed intervals partition the axis
exactly, including a non-divisible tail. A backend must enforce this
for *every* externally visible write, or refuse the restriction. It
does not suffice simply to run the last widened range twice.

## Evaluation and next step

The standalone host test `src/tests/step_slabs.cpp` uses random native
Step lists, independent scans of each array's accesses and exhaustive
small-width enumeration to check spans, scratch/live bounds, budget
admission and exact committed coverage. A second miniature interpreter
compares full-list execution and tiled-span execution on random data,
including permuted array axes, repeated writes, shared reads, a global
scalar reduction, conditional nodes and opaque callbacks as barriers.
It uses exact agreement where there is no change in the arithmetic
order. It intentionally is **not** a random whole solver or generated
card-kernel test. The Python wrapper only compiles and runs the C++
test.

Next: extend backend facts with explicit axis provenance, restricted
kernel/stride capabilities and bounded scratch so these candidate
spans can become ranges between Step and Compiled placement. Remap
operator axes with the existing ordered layout policy, arrange actual
buffers and cut descriptors, and connect scalar/tolerance semantics
for independent linear solves and whole repeated solves. Run fresh
whole-solve seeds against the written-out iterations, including
gradients, and validate actual host/card kernels and exact-head A40
time **and** peak memory, under both free and tight budgets. This
standalone analysis itself changes no execution path and has no A40
measurement to request.
