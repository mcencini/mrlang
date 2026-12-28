# Incremental evaluation: dependency and invalidation contract (#257)

Design/test reference, not an implemented cache or a new planner. This note
narrows the problem of #257 to exact reuse across evaluations. The scan
representation belongs to #256; shared compiler interfaces belong to #297/#298.
The source audit is at main `c0448d44ea57f4e493e6bdd811c87a8af1bfcb83`.

## Start from what is already kept

- [Ownership](ownership.md): `_linop.py`'s `bare`, `same` and
  `LinearOperator._kept` already give an operator its adjoint, normal and plans,
  without a reference cycle. A bare handle shares the operator dictionary,
  not its kept entries. Persistent operator identity is useful for ownership;
  it is not proof that all underlying numbers are unchanged. The operator
  docstring currently asks users to remake differentiable operators when
  weights change; `_keep_live` separates recorded weights and kernel values.
- [Memory and streams](memory-and-streams.md): `_stream.py`'s `choose`
  keeps short-lived choices by input device, settings and solver state;
  its slab stage cache has a version list and a mark for the native Walk.
  The stage comment specifically requires `mr.release` after writes not
  observed by PyTorch, such as NumPy writes. Its small `whole(w)` moved
  weights keep the source alive, not a general mutation-aware artifact DAG.
  The existing event-ordered Walk is a starting point for safe transfers.
- `_choices.pick`'s wisdom key includes machine name, compiler/kernel versions,
  case and candidates; `_compile.symbol` hashes canonical form, relevant
  even-size promise and pipeline version. Those are code/choice caches, not
  evidence that a numerical Toeplitz function for a previous trajectory holds
  for the next one.
- [Whole step](whole-step.md): `runtime/common/list.h` already has numbered
  values/scalars, operator `what` handles, node reads/writes, transpose needs,
  scratch/kept/spent arrays, repeated state and memory placement. Extend these
  facts at list admission and make retention an existing scheduling choice.
  Do not introduce a second cache runtime or independent budget.
- `_repeats._period` recognizes repeated rows (with rounded comparisons);
  `runtime/repeats.h::Problem` carries row and sample tables, tissue, rotations,
  profile, factors, derivative chain/targets and output geometry. The actual
  implementation constructs one affine map and observation maps per period
  and applies them in its loop, with derivative state. That is reuse *within*
  an evaluation, not cross-execution memoization or a guarantee of
  sequence-independent initial conditions. A period-selection heuristic is
  not a valid equality key for numerical artifacts.

## A value identity is not a storage address

A candidate memoized node denotes a function of its **complete** inputs,
including all scalar coefficients, operator constants, policy and effects.
Assign an input generation at admission and compose dependency signatures:

| Kind | Identity for reuse | What may outlive execution |
|---|---|---|
| Code/structural plan | canonical form and specialization guards; e.g. metadata, backend, ABI, compiler version, precision and applicable policy | immutable data-free compiled code; scoped or data-free plans |
| Data-dependent plan/artifact | operation semantic revision and exact input signatures, geometry, materialization/storage format and mathematical/accuracy policy | scoped immutable numeric arrays/handles; never raw pointers into recycled workspace |
| Intermediate/checkpoint | corresponding function/block and input or preceding checkpoint signatures; include boundary state, index/range and relevant parameters | immutable state only if bounded retention wins; derivation needs recorded separately |
| Live solver or differentiation state | current execution, solve initial state and stopping semantics, differentiation targets/transform, cotangents/tangents, gradient graph lifetime | none by default; exact numeric reuse is distinct from solver warm starts or stale autograd links |

For an observed tensor input, the logical token contains a lifetime-unique
storage/allocation identity (or a retained owner guaranteeing identity is
not recycled), an observed mutation generation, and view descriptor:
shape, strides, storage offset, dtype, device and relevant representation
metadata (e.g. conjugate/negative view). Keep alias groups or conservatively
share a mutation generation across the storage; a write through another alias
invalidates every dependent read of the group. Reallocation at an identical
address is a new allocation identity. Rebinding the input is a new observation
even if its bytes are equal; equality-based sharing would need its own exact
identity contract. If a disjoint region proof is absent, invalidation of
disjoint views of a mutated allocation is conservative and correct.

Use the existing PyTorch version mechanism where it tracks all possible
writes. Independent wrappers over shared external storage may not share the
same counter; raw host/native writes, device-side mutation and inference-mode
inputs without counters need explicit version/immutability contracts or are
not eligible. Observe actual generations before reading, admit immutable
snapshots or order against writers, publish only after completion, and reject
a result if the token changed during preparation. The version check alone
does not synchronize a concurrent write. Never key by pointer, shape alone,
numeric similarity or rounded period match. Floating inputs use exact bit
representations under the declared policy, not Python/MLIR scalar equality
that merges signed zero or NaN cases.

## Compose by dependency, not by changed parameter name

Start at the existing list's definitions/uses, incorporating versioned
writes, aliases, range boundaries, explicit scalar bindings, operator
constants and declared effects. `Node::reads` and `writes` are useful array
facts, **not sufficient cache keys**: e.g. `Term::c.scalars`, `Node::t`, learned
scalar binding, `What` (operator and solve semantics), scratch `room` and
repeat/stop conditions have different roles. Reused memory cells do not
identify distinct logical values. For multi-output nodes capture all relevant
dependencies (selective outputs only when proven independent). Unknown
callbacks, mutable external state and unmodeled effects are barriers.

A node is eligible only when its operation is pure/deterministic under the
chosen policy, all relevant input tokens and its semantic key match, and
its value is resident and readable within the current scope and ownership
rules. If a node was evicted and rebuilt with the same signature, dependent
resident immutable results can still hit: eviction is not a semantic edit.
If a relevant input changes, invalidate its descendants, not sibling branches.
Changing a regularization parameter should invalidate solves and derived
outputs, not the independent trajectory/calibration/basis artifacts; editing
ACS data invalidates calibration and both contrasts that use it, even when
only one direct data input was edited. Prefer exact signatures with explicit
dependencies; hashed keys must still provide collision-safe equality.

The induction argument for deterministic DAGs is small: unchanged observed
leaves denote the same values; if every input of an eligible operation has
the same denotation (or stable immutable identity that guarantees it), the
same function under the same policy yields the same value. When a token
changes or observation is not possible, evaluate the node cold from its
current inputs, including every necessary effect. Traversing in dependency
order gives the same outputs as cold evaluation. This does not prove that the
native effects/alias metadata is complete or that floating kernels using a
different reduction schedule are bitwise identical. Those are implementation
obligations; under an exact policy, never select a numerically different
algorithm/precision to get a hit.

### Randomness and differentiation

Random-source identity is an input: a deliberately shared immutable noise
realization appears once and feeds every consuming branch. Independent draws
must remain independent even if two numeric samples coincide; changing the
source, replicate index, seed/counter span, algorithm/backend or realization
generation must invalidate consumers. Materialized immutable noise samples
are eligible under that explicit contract. With stateful RNG, a skipped node
must not skip generator advancement; unless advancement and replay have a
defined, validated effect contract, treat the draw and dependent nodes as
execution-local. Unknown callbacks likewise execute, not memoize.

A valid numerical hit is not a reusable Autograd graph. Save the primal
only when permitted by the differentiation path, and reestablish current
links to the correct live inputs and current tangent/cotangent bindings.
Compute affected JVP/VJP and derivative checkpoints at the current targets
and execution; never silently detach, return a previous grad_fn, or carry
old accumulated gradients. Derivative artifacts may be reusable only with
a separate complete derivative dependency/lifetime contract. A solver warm
start requires explicit semantics (especially tolerances/stopping, derivative
and convergence); it is not memoization of an exact current solve. Retain the
user's existing algorithm and permit disabling reuse under the same
mathematical policy.

### State boundary conditions

For a fixed initial state, checkpoint after event k depends on that initial
state and every transition through k. A local edit invalidates its transition
and downstream checkpoints and affected observations/derivatives. A purely
observational readout change can be confined to that readout when proven not
to alter state evolution. Global tissue, field, pulse discretization, shapes
and actual transition-affecting sampling invalidate all that depend on them,
not just a local row.

If the initial state is periodic/steady state, it depends on the entire
cycle and its boundary condition; a late edit can invalidate the earliest
observations and derivatives. Treat the fixed-point solve as a real graph
dependency from the full period (and model/tolerance) into the initial state,
not as an unchanged leaf or the previous run's starting value. For a stable
periodic affine scalar toy train (s' = a_i s + b_i t), the cycle is
(s_{\rm end}=A s_0+B t), so (s_0=B t/(1-A)) and its tissue derivative is
(B/(1-A)). Editing any event can change both. The companion executable
fixture constructs such a counterexample rather than assuming a suffix
invalidates all periodic effects correctly. For real models do not infer
contractivity or uniqueness from this toy case; include the actual solver's
initial/boundary semantics.

## Hook into the planner and ownership

- Cache admission: immutable value with a scoped owner, semantic key,
  dependency signature and exact byte cost (including retained aliases/
  metadata/placement). Keep numerical artifacts within the acquisition/
  session scope, no global patient-data cache or automatic disk persistence.
  Do not attach live graph owners to kept entries or create reference cycles.
- Plan each artifact as an ordinary value live across executions, or as a
  recomputable value when retention loses. Existing memory/schedule passes
  choose device/host/recompute with remaining budget after solver state,
  scratch, recording and staged transfers. Use expected hit probability,
  saved work, validation/keying overhead, transfers and eviction cost within
  that one budget. Account for retained bytes exactly once and evict before
  admission if memory is short.
- Publication and reuse must obey producer stream/event ordering; retain
  until *all* in-flight consumers complete, then free safely. Eviction removes
  future availability, not active reads, and scope exit releases owners
  after events. Budget/placement changes may replan without changing the
  function's denotation; algorithm/accuracy/reduction policy changes
  invalidate the numerical artifacts they actually affect.
- Diagnostics: per node hit/miss and dependency/reason (avoid exposing data),
  bytes resident/evicted, validation/key overhead, transfer/rematerialization,
  and cold/warm timing. Disable/reject on unknown effects; preserve user
  control and include a cold-equivalent mode.

## Executable reference and next validation

`src/tests/test_incremental_reference.py` uses test-only, exact rational values
and one bounded last entry per node. The pure branched toy reconstruction and
linear state train have separately coded cold evaluators. Tests compare every
output/derivative and exact hit/miss sets for targeted branch, alias, noise,
policy and scope edits, 100 seeded randomized edits with eviction, unknown
callbacks/unobserved writes, and beginning/middle/end event edits. An early
periodic signal **and** derivative change when the last event is edited.
The model is not a production caching implementation, storage tracker,
autograd or simulator, nor evidence of GPU correctness or speed.

The next native pass must test actual PyTorch views/alias versions, native
writes, data rebinding, recorded JVP and VJP through repeated calls, multi-
stream wait/publication/eviction and scoped release (including the existing
collector-off release tests). Integrate into existing list/planner rather
than replacing it; compare real cold and incremental CPU and A40 results/
gradients at different budgets, cold/warm and eviction-thrashing workloads.
