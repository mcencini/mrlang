# Ordered affine recurrence: reference and feasibility notes (#256)

This is groundwork for #256 and #173, not a feature proposal prescribing a
public API, or a claim that the current compiler implements a general scan.
Read against main at `c0448d44ea57f4e493e6bdd811c87a8af1bfcb83`. Implementation
and integration wait for the stabilization of #151; no new native kernels,
catalogue entries, algorithms or precision defaults are introduced here.

## What already exists

- [Train tables](../../src/mrlang/_epg.py) represent the ordered events and
  separately the samples, their times and basis factors. The frontend folds
  waits and dephasing where legal, eliminates unreachable states, and can
  restrict the state to a real subspace or apply the off-resonance phase on
  samples alone. These same tables feed
  [mri.epg](../../compiler/include/mrlang/Dialect/MRI/MRIOps.td).
- [LowerEPG.cpp](../../compiler/lib/Dialect/MRI/LowerEPG.cpp) already traverses
  orders and carries the requested tissue tangents beside them, omitting
  known zeros. On CPU a lane is a voxel; on GPU one thread is a voxel or a
  warp spreads its orders. A time-parallel strategy must compete with these
  layouts, not an unoptimized sequential Python implementation.
- [_repeats.py](../../src/mrlang/_repeats.py) finds repeated blocks covering
  enough of a one-order, one-part, on-resonance shaped train, with no sample
  shift. Its current detector limits periods to 128 rows, one to four samples,
  and requires the estimated saved rows to reach half the train. It compares
  tabulated act and number signatures (numbers rounded to 1e-9); it is not
  proof of equality for an arbitrary recurrence or its parameter tangents.
  The native path accepts T1, T2, B1, B0 and inversion efficiency, with up to
  three derivatives in a launch. The `MRLANG_REPEATS` switch instead selects
  an existing compiler repeated path for applicable cases via
  `mri.epg repeated(start, period, repeats)` (see `_epg.py`).
- [repeats.h](../../runtime/repeats.h) reads each prescribed step. In
  `Voxel::advance` the order is spoil/shift, wait (relax with recovery),
  off-resonance turn when applicable, then fixed-Z action or rotation.
  `samples` reads transverse components after the row, delays and phases
  the observation without feeding it back into the state. `run` advances the
  opening and trailing rows individually; propagates three axis states with
  zero recovery and a zero state with full recovery through the period;
  records both period map and sample maps; and applies those maps to the
  entering state for every repetition. `apply` supplies exactly the
  affine tangent terms, including the derivative of the recovery column.
  [CPU](../../runtime/cpu/repeats.cpp) and
  [CUDA](../../runtime/cuda/repeats.cu) then weight and average the samples,
  including temporal basis projection. These observation reductions are not
  generally equivalent to discarding intermediate samples.
- [Shaped pulses](../../src/mrlang/_transition.py) are integrated as a
  slice/flip-dependent table in double precision; `repeats.h` reads either
  fixed rotations or Hermite-interpolated spinors with their slopes. The
  separate [sampled pulse primitive](../../runtime/pulse.h) and
  [frontend](../../src/mrlang/_pulse.py) already evaluate spinors or
  magnetization and replay segments in the backward pass. Do not silently
  substitute 3x3 maps for their existing compact rotation representation or
  change pulse discretization.
- [Pools](../../runtime/pools.h), [pool tables](../../src/mrlang/_pools.py)
  and [the pooled adjoint](../../runtime/epg_adjoint_pools.h) compute
  longitudinal affine and transverse linear interval operators. Coupling
  between pools, RF and order shifts can make a composed propagator much
  denser than individual steps. The [dipolar order extension](dipolar-order.md)
  adds another component per order. It is not a three-number Bloch state;
  its gradient uses the compiler tape. Flow/diffusion and the support of
  truncated EPG states must remain as prescribed by the current simulation.
- [The adjoint](../../runtime/epg_adjoint.h) stores checkpoints, replays a
  segment and sweeps backward to row/sample and tissue cotangents; dual
  numbers also differentiate a derivative of the signal. The frontend
  [gradient path](../../src/mrlang/_adjoint.py) maps row gradients back to
  the user's parameters. A scan must preserve those dependencies, as well
  as requests for mixed derivatives, not merely reproduce forward values.
- [Steady state](../../src/mrlang/_settling.py) already derives an affine
  period from four probes and solves its three-state fixed point when
  eligible; otherwise its extrapolation from playings has explicit
  convergence/roundoff criteria. Its `_solve` differentiates the solve.
  A new recurrence strategy is not license to change the settling criteria,
  initialize from equilibrium instead, or assume every period is contractive.

## Exact ordered algebra

For a fixed input parameter point and fixed state-independent event
description, write an update as `T = (A,b)`, acting by `T(x)=A x + b`.
The earliest event is on the left in the following chronological notation:

    T1 then T2 = (A2 A1, A2 b1 + b2)
    I = (identity, zero)

Associativity follows by expanding the three-event composite: both bracketings
yield `(A3 A2 A1, A3 A2 b1 + A3 b2 + b3)`. The identity acts on both sides.
Noncommutativity is essential: a translation followed by a rotation or shear
need not equal their reversal, even with exact arithmetic. An ordered prefix
through n rows produces the entering state for row n+1 and the state after
row n; the empty prefix gives the original initial state. A reduction suffices
if the only requested quantity depends on the final state. A fixed reset means
new initial state, not reuse of the preceding segment's prefix.

For each requested parameter direction, carry `(dA,db)` with the map. The
same product rule yields derivatives of the chronological composition:

    d(A2 A1) = dA2 A1 + A2 dA1
    d(A2 b1 + b2) = dA2 b1 + A2 db1 + db2
    dx_next = A dx + dA x + db

These are first directional derivatives, not a full row-by-state Jacobian.
They inherit associativity from composition at the differentiable parameter
point. For a sample described by `y = C x + e`, apply its own observation
map at its precise event boundary, and use `dy = C dx + dC x + de`.
A projected output may depend on many samples and on weights; check their
effective dependencies and derivative requirements before removing leaves.
Likewise, an adjoint of the real state/sample representation must propagate
observation cotangents through the exact transposed update, including all
parameter terms; the current backward/mixed-derivative machinery has to
participate. The reference below checks forward directional derivatives,
not the full adjoint or its mixed derivatives.

For a period map with a unique, well-conditioned fixed point (invertible
`I-A`), its state and directional derivative solve

    (I-A) x = b
    (I-A) dx = dA x + db.

The derivative is the same fixed-point problem, not differentiation of a
fixed number of plays. This identity does not establish invertibility,
settling convergence or accurate evaluation for an arbitrary period.

## Eligibility and cost

An eligibility check needs the actual state shape and representation, event
intervals/flags, order support and masks, sample boundary and projection,
initial/steady-state semantics, parameter dependencies, requested derivatives,
and the precision and memory budget. At a fixed parameter point, composing
coefficients that depend on the tissue or prescribed pulse remains legal;
depending on a current state, adaptive stopping, callbacks with unknown
effects, or value-dependent topology is not generally affine. At parameter
boundaries with discrete topology or clipping, do not claim new derivatives
that the present path does not define. Verify the table-to-IR correspondence
and preserve event order, even when users request only a subset of observations.

Let N be rows, S requested observation boundaries, d state entries, p carried
directions, k the chunk length, and B independent voxels/slice positions.
Dense affine storage alone is (p+1)(d*d+d) scalar entries per record; explicit
global propagation records for every row and voxel therefore cost
O(B N (p+1) d*d) before samples, scratch and cotangents. Dense composition
takes O((p+1) d^3) arithmetic, versus O((p+1) d^2) for a dense update of a
state and its directions, or less for structured/sparse row updates. The
actual cost must count coefficient formation, loads, predication, reduction
and traffic, not assume all steps are precomputed.

| Candidate | Dependency/work and storage tradeoff |
| --- | --- |
| Existing row traversal | N dependent steps per voxel, sparse/structured updates, state and requested tangent storage (plus currently selected backward checkpoints). Strong baseline when voxels already fill the machine. |
| Existing periodic map | Cost to form a period via d+1 basis/recovery trajectories (and its sample maps), then one map application per repetition. Current repeated output path still emits every needed sample. A long repetitive train may favor this over composing each row. |
| Ordered final-only tree | N-1 dense compositions with logarithmic dependency depth in the ideal parallel model. No full prefix array needed; tree workspace/traffic and construction still count. Repeated identical periods could be raised to a power when only the final state is needed, with derivatives, but this changes rounding order. |
| Ordered full prefix scan | O(N) compositions in an up/down tree, O(log N) ideal depth. Full dense prefixes are expensive; do not make this the default merely because the algebra closes. |
| Selective tree prefixes | Build one tree, query requested boundaries in original order (naive O(S log N) additional compositions); shared traversal or local recomputation can avoid dense global prefixes. A basis output may still require all samples. |
| Chunked/hierarchical | Form O(N/k) chunk maps from existing structured row operations, carry chunk prefixes, and replay rows locally only where outputs or reverse pass require them. Dense map scratch falls with chunk count; local work, checkpoint costs and occupancy still matter. |

Small one-order Bloch states (including modest direction count) are the
first candidate. Large EPG with shifts, multiple pools and dipolar order
often loses sparsity under repeated composition; even a legal dense
propagator can be prohibitively expensive. Test structure-preserving variants
or choose the existing path. For a spinor-only pulse use the compact group
representation if needed rather than automatically materializing dense maps.

Exact associativity does not hold for FP32 arithmetic as implemented on the
machine. Matrix products, recovery cancellation, long accumulations of phase,
underflow, conditioning of the steady state, and independent summation of
projected samples all require measured error against the existing best
implementation and high-precision references. Deterministic tree order is
not necessarily bitwise equivalent to sequential order. Do not weaken existing
tolerances, change precision, or choose an approximate strategy implicitly.
Users must retain the ability to select the original traversal and their
algorithm and precision/budget; diagnostics should report why scan/reduction/
chunking is legal, which was chosen, estimated scratch and traffic, and why
there is a fallback. Explicit user choices must take precedence over a cost
heuristic, subject to legality and clear error reporting.

## Checked reference and remaining tests

Run the standard-library executable reference from a checkout:

    python compiler/test/test_affine_scan_reference.py
    MRLANG_SCAN_SEED=12028 python compiler/test/test_affine_scan_reference.py

It includes an exact rational, ordered-tree reference for 80 seeded cases
of two- and three-entry states (including two parameter directions and
initial-state derivatives); empty, short and odd prefixes; selective queries,
chunk boundaries, independent segment resets, repeated periods, an explicit
noncommuting order witness, an exact fixed-point/tangent residual, and
independently displaced parameter-value evaluations. This is a future scan
oracle, not a test of a production scan lowering.

A separate part builds the actual, unchanged `runtime/repeats.h` using the
CPU vector-number type under UBSan, with provided rotation matrices and one
slice position. It calls `Voxel::run` for opening, repeated, and trailing rows
with flags, waits, off-resonance turns, delayed samples and separate lapses;
compares the ordered complex samples and tissue tangents by T1 and B0, and
alternately T2 or inversion efficiency, against independent FP64 scalar
propagation and central finite differences. The test scales absolute
derivative error by max(1, abs(parameter)) and uses a 2e-5 bound for these
small fixtures only. Two seeds (256, 12028) each passed 9,340 native
value/direction comparisons, with worst scaled errors 1.62e-6 and 9.78e-6.
The independent exact checks are not a machine-precision proof.

No new compiler IR, production scan or GPU code was exercised. The native
probe bypasses the Python period detector, profile interpolation, mapped B1,
slice reduction, basis projection and full ABI; these need their own
correspondence tests. No host/card timing or peak memory measurements were
made. Before #256 can close, validate those paths, larger structured states,
mixed and adjoint gradients, cancellation and poorly conditioned long
trains, current steady-state initialization, and synchronized CPU/A40/Ada
performance at matched output accuracy and tight/unrestricted memory.
