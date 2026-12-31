# Multi-device placement: legality before scheduling (#258)

> **Scope note (30 December 2026):** The standalone mathematical
> reference is preserved from the tested checkpoint `b3987fc7`.
> The source inventory below describes its explicitly dated historical
> snapshot, not the current public API or implementation status.
> For current implementation, see `docs/design/distributed.md` and #258. Existing explicit distributed execution is not being replaced. The outstanding compiler placement, topology, whole-program and actual multi-card gates remain open.


Status: proposed pre-MRM contract and standalone executable reference;
not a new placement implementation or a measured performance result.
Audited against main `163e9e53ccd65f4efde2c223f72a44cd77ca1079`.
Coordinate integration with #151 after compiler stabilization. No new
handwritten kernels or encoding/solver catalogue.

## What exists today

- `src/mrlang/_distributed.py`: the user explicitly calls `mr.distribute`
  with an allowed device set/process group, optionally a partition axis or
  builder, image axis and low-memory request. `Part.range` (107) covers
  unequal slices but rejects fewer elements than parts. `_cut` (135)
  restricts existing factors rather than requiring a special kernel for
  each encoding. `_Side` (331) distinguishes shared, sharded and
  assembled values. `Distributed._reversed` (375), `_normal` (382),
  `_apply_native` (407), `_apply_live` (455), `_exchange` (562) already
  implement important portions of adjoint/normal, placement, reductions,
  and uneven output assembly. `_Enter` and `_Leave` (52, 70) express the
  dual operations for logical shared values and local contributions,
  including JVP.
- `_wish`/`_divided` (229, 303) have specialized NUFFT+coils Toeplitz
  eligibility and neighbor-team map exchange; `_neighbours_maps` (255)
  already handles host staging when needed, with explicit order and waits.
  This is evidence for an existing feature, not a basis for a generic
  encoding-specific dispatch table. `_planned` (399) and `_places` (723)
  account for multiple processes sharing a physical card.
- `src/mrlang/_stream.py::_restrict` (666) and `Split` (755),
  `runtime/common/slabs.h::Cut` (119): a generic legal leading-axis cut
  with shared/sliced input and stacked/summed output, rejecting mixing or
  unknown factors. `_stream.choose` (884) and `run` (1243) plan weights,
  budgets and buffers on one target device. `_places.plan` (145),
  `_layout.py` and `_items.py` exploit provably independent solve axes
  or items; do not confuse those with coupled domains.
- `runtime/common/list.h`, `budget.h`, `src/mrlang/_native.py::Program`
  describe numbered buffer/step and memory planning. The generic multi-card
  extension must carry the same ownership, alias, lifetime and effects
  facts rather than allocate a full program independently per card.
- Existing `src/tests/test_distributed.py` covers CPU logical parts,
  uneven nonempty partitions, several real Gloo process tests (including
  solvers, map/shared-parameter gradients and training), Toeplitz splitting,
  failure propagation, and explicitly rejected empty `Part.range`.
  Preserve this real-runtime coverage. This reference neither imports the
  package nor replaces those tests or claims current empty-shard support.
  Docs `docs/design/memory-and-streams.md` and `whole-step.md` describe
  the broader planning architecture; the explicit distributed operator is
  already real, even where generic multi-card planning is still missing.

## Contract

Placement consumes the user's selected operator, loss, numerical mode,
solver state/algorithm, stopping rule, allowed devices, memory limits and
manual placement constraints. It may optimize communication, overlap,
residency or legal factorization with those held fixed. No invisible device
selection, solver change, tolerance weakening, iteration change, altered
weighting/regularization, or hidden precision substitution. A user must
be able to force explicit decomposition/placement, disable search and make
a manual communication choice; if that plan is illegal or does not fit,
diagnose rather than silently choose another algorithm.

For a logical linear map, describe each shard by input extraction R_s,
output injection E_s^H, and local block B_s. In exact arithmetic:

- A = sum_s E_s^H B_s R_s;
- A^H = sum_s R_s^H B_s^H E_s.

For shared input and stacked output (ordinary coil decomposition), local
normals sum **if output supports are disjoint** and downstream weighting
respects that separation. Disjoint input/output produces independent
blocks. For summed output, A^H A generally includes cross terms even when
inputs are disjoint: first aggregate A x, then compute A^H of that logical
result, or prove a valid equivalent. Similarly A A^H can couple shards
where A^H A does not (cf. `Distributed._normal`). Do not assume a chosen
partition remains legal through adjoint, normal, weights, priors, or
Jacobian just because forward execution fit.

For the user-chosen weighted objective

    L(x, theta) = 1/2 Re((A(theta)x-y)^H W (A(theta)x-y)),

Hermitian positive W may couple output shards; evaluate W r with its
actual dependencies before distributing A^H W r or computing the shared
parameter VJP. Block-diagonal W can remain local, including dense blocks.
Correlated W needs cross-shard values (or another *proved identical*
evaluation); arbitrarily whitening, dropping correlations, or replacing W
by a diagonal is an algorithm change. Aggregate gradients of each logical
shared parameter once. Include global regularizers, state, replicated
loss contributions and normalization once, with explicit multiplicity;
optimizer update semantics are not changed by placement.

Distinguish logical owner, physical replica, shard indices/axis and local
storage from communication events and lifetimes. For a stencil/domain cut,
infer exact boundary dependencies from the operator and its boundary
condition, and reverse/adjoint halo dependencies for the adjoint/VJP.
Unknown dependence, unsupported collective, opaque effect, invalid budget,
or forbidden device must fail closed or use an authorized legal fallback.
An unequal/empty physical shard must not change the mathematical domain.
For empty shards, either support identity/no local work with a consistent
collective schedule or reject the plan/ask the user to permit an agreed
active subset; never silently drop work or a participant. Existing
`Part.range` rejection is valid pending this extension.

One logical global norm/dot (and count, if requested) combines all disjoint
owned data and counts replicated values only once. A global stopping rule
is not a set of independent local stops. Coordinate the agreed predicate
before any divergent collective; retain the selected reduction/tie/RNG/
determinism policy. Current construction explicitly warns about rounding
drift across heterogeneous processes; support agreed stopping semantics or
diagnose the unsupported mode instead of disabling user tolerance.
Include global argmax with index/tie provenance where applicable, not
arbitrary local winners.

## Predictable scheduling and accounting

Expose candidates and reasons for rejection: one card, replicated model
with partitioned samples, independent item/block, domain+halo, legal
stacked/summed operator, explicit gather or retained shards, and user
manual placement. Compare cost only after legality, using actual topology
and available headroom of the *allowed* device set (including host-staged
fallback, explicit synchronization and overlapping copies with correct
buffer lifetimes). No assumed P2P/NVLink from accelerator model name.
Provide per-card and aggregate peak memory, persistent/temporary buffers,
replication, workspace and host-staging bytes, and per-operation
communication accounting; report infeasibility before launch.

This oracle checks a deliberately specified rooted schedule, not a claim
about any transport implementation: with p active payload ranks including
root, n shared elements of size e, broadcast and sum-at-root each deliver
(p-1)ne endpoint payload bytes; a sum distributed back via that schedule
delivers 2(p-1)ne. Gathering disjoint output slices delivers e times the
nonroot output element count; retaining them with legal downstream
consumers costs zero immediate gather payload. Reuse an existing valid
replica without rebroadcast. In the example halo schedule, count unique
(source owner, destination owner, element) transfers once, not every
stencil access; adjoint dependencies have their own schedule. All numbers
exclude protocol overhead, synchronization/control messages, link
contention, topology, allocator overhead, and extra host staging. Real
all-reduce/tree/ring/P2P/host-staged schedules have their own accounting.
Do not infer time or speedup from endpoint bytes.

## Standalone acceptance reference and integration

From repo root after staging:

    python compiler/test/test_distributed_contract_reference.py -v

Uses Python standard library (unittest, Fraction, complex), no GPU,
compiler import or scientific package. Exercises 128 seeded small complex
linear block decompositions over the four combinations, including empty
and unequal slices; dense/partitioned forward, complex adjoint identity,
global normal; weighted block/correlated-coil normal and both image and
shared scalar VJPs (dense and finite differences; real inner products);
12 periodic domain/halo partition combinations and exact fractional CG
histories for a fixed iteration selection and explicit global tolerance;
payload accounting and explicit permitted device choices. Negative
controls distinguish local-sum shortcut for summed-output normal, dropping
cross-shard weight/gradient terms, duplicating global regularization or
replicated norms, rank-local stop, retransmitting valid replicas and
unauthorized devices. These are small exact oracles plus finite
differences, not general proofs or native differential tests.

When compiler integration is ready, run compiled plans with explicitly
chosen schedules against these same fixtures and actual runtime Gloo/
multi-device tests, retain full numerical controls, and add budget/
lifetime and communication-event correspondence tests. Validate every
claimed placement and topology on the actual scanner RTX4000 Ada pair,
with appropriate single-device controls (A40 is a useful independent
baseline, not a substitute for two-card evidence). Keep implementation
and hardware measurements distinct from this contract; report lowering
reasons, measured memory/transfer/synchronization and end-to-end time with
the selected algorithm and stopping rule held fixed. #324/#325 supply
complementary algorithm/reference tests; #257 is complementary stencil
support, not a claim that arbitrary halo lowering is implemented here.
