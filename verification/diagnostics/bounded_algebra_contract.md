# Bounded guarded algebraic extraction reference (#261)

This is independent pre-implementation verification groundwork for #261,
#151, and #173. It exercises a small exact algebra, finite exploration,
guarded/replayable extraction, and vector-DAG resource accounting.
**It is not a new compiler pass, production planner, e-graph, formal
proof, or benchmark of MRLang. No production files or algorithms are
changed.** The current compiler/Claude implementation lanes remain separate.

Audit snapshot: main `1864675833b7e56fa6ca004aa1806d762603f030`.
Checked existing #261 and #151 discussion, main design and tests, and current
Cloud checkpoint branches. The prior #259 numerical algorithm policy and
#289 structural fact work remain complementary; this reference addresses the
uncovered bounded algebraic exploration/extraction contract rather than
re-proving an individual structural fact, selecting a solver, or repeating
a device scheduling experiment.

## Current implemented foundations and scope

- `compiler/lib/Dialect/MRI/SimplifyProducts.cpp:27–51` selects the product,
  normal-specific, item or plane rules and invokes MLIR greedy pattern
  application. `compiler/lib/Rewriter/Rewriter.cpp:625–630` invokes the
  shared rules for the runtime descriptor. This is the established
  canonical/rewrite path; it is not an implemented equality-saturation
  engine.
- `NormalRules.cpp:40–55` compares operator structure/identity including
  adjoints and factors. `ShareEnds` (387–505) is already a useful n-ary
  sum transformation, with real coefficients, compatible marked summable
  weights, non-apart sum, and shared ends. It does not merely factor two
  adjacent terms. `src/mrlang/_rewrite.py::_Held` (130–172) describes operand
  identity and weight forms, checks live/rewritten guards, and can match
  certain equal map arrays; `_joined` (584–618) materializes compatible
  combined weights, preserving narrow storage when its conditions hold.
  Do not broaden those matching/precision/lifetime guards merely because
  a symbolic matrix identity is true.
- `NormalRules.cpp::GatherNumbers` (507 onwards) explicitly distinguishes
  a real number from a complex number moving past a factor, because a
  Jacobian with real parameters need not be complex-linear.
  `docs/design/formal-verification.md:202–229` lists existing rule
  theorems including `share_ends`, `real_number_moves`, and
  `complex_number_does_not_move`, plus randomized compiler correspondence.
  `compiler/test/denotation.py` interprets actual MRI operators for those
  tests. These are the proper foundations for future actual rule/proof
  certificates. The new reference neither replaces those tests nor claims
  new Lean proofs.
- `docs/design/rules-in-mlir.md:84–90` documents real shared-end savings and
  reports a shortest-path search over valid product cuts at most 3% better
  on 295 random CPU products. Do not repeat that experiment and call it a
  new global algebra result. `docs/design/compiler-contracts.md:17–25`
  gives the existing semantic, descriptor, compose/list, cost and verification
  ownership boundaries. Whole-step ordering/effects and resource planning
  stay with the native list and established planner, not a second rewrite
  language.

## Independent finite oracle

```sh
PYTHONHASHSEED=1 python verification/diagnostics/bounded_algebra_reference.py -v
PYTHONHASHSEED=901 python verification/diagnostics/bounded_algebra_reference.py -v
```

All five standalone stdlib tests passed twice, and Python syntax compilation
passed. The reference has explicit domain/codomain dimensions and a tiny
operator language (atom, sum, ordered product, adjoint, scalar, expression
lock). It explores a deliberately finite set of alternative **pure
real-linear** maps. This is an oracle for design/guard/extraction behavior,
not for discovering novel production rules. Each declared atom has an
identity, dependency version, purity and conservative complex-linearity
fact. Different identities do not become equal because their shapes or
current numerical data match. Approximate physics operators are distinct
opaque identities; no rule equates the approximate NUFFT/Toeplitz model
to another model, changes its accuracy contract, or performs an inverse/
unitary simplification from an unverified assertion.

Admitted example moves:

- associativity of ordered composition; real-linear distributivity in
  either direction over sums, including shared-end factoring by structural
  identity; sum association and commutation under **exact-algebra policy**;
- adjoint of composite (reverse order), sum, and double adjoint, under
  Euclidean real inner product on complex arrays;
- scalar move from input to output of a map: real scalars are admissible
  for real-linear maps, a complex scalar requires a proved complex-linear
  map. The tests retain the negative example of conjugation and an imaginary
  scalar, and a transform-like matrix and varying diagonal do not commute.
  There is no generic permutation or Fourier/weight movement rule.

For exact tests each atom denotes `A*x + B*conj(x)` with bounded Gaussian
integer matrices. The real adjoint is `A.H*y + B.T*conj(y)` under
`Re<x,y>`; complex-linearity is established for the generated atoms marked
as such by constructing B=0. Compare independent written-out application
to **every admitted depth-2 candidate** on both real and imaginary basis
vectors across 80 deterministic randomly shaped rectangular cases. Also
compare each candidate's extracted application DAG to the original and
verify the original's real adjoint pairing. Bounded integers make these
calculations exact in binary64; this is not finite-precision validation of
a production lowering. The test deliberately shows that exact sum
association need not be IEEE-identical on `1e16, -1e16, 1`.

## Bounded search, replay, and fallback contract

- Explore pure algebra subgraphs, not a user-selected solver algorithm,
  stochastic prior, opaque callback, explicit finite iterations or derivative
  algorithm. Expression locks prevent rewrites across/in a locked expression;
  an independent sibling can still be optimized. A mixed effectful region
  must first be partitioned at the boundary, rather than being treated as
  a pure linear map. The model refuses to lower such a region; actual
  effect ordering, mutation and independent subgraph discovery belong in the
  existing whole-step/list infrastructure.
- Example policy provides exact-algebra / strict (no proposed algebraic
  changes) modes, disabled families, maximum search depth, per-expression
  node count, state count and candidate edge count, peak bytes, machine and
  bound algorithm tuple. This policy is a **test model**, not an MRLang
  interface. Strict means return the existing expression, not a proof of
  bitwise runtime determinism; baseline scheduling is outside the example
  algebra search. A production numerically equivalent (non-bitwise) policy
  needs independent correspondence/accuracy admission under the declared
  precision and reproducibility contract, in addition to exact algebra.
- Deterministic breadth-first exploration uses fixed rule/path order and
  structural visited identities, no hash iteration in extraction. Max depth
  and expression size define the finite admitted universe. A reached state/
  edge work cap conservatively returns the unmodified baseline **only if it
  fits the declared toy peak constraint**; otherwise explicitly refuses.
  No partial mutation of the baseline or silent policy/budget relaxation.
  An overlarge initial expression bypasses search similarly. The oracle
  uses deterministic counters rather than a clock; production still needs
  real planning time, graph memory caps, and deterministic policy for
  watchdog expiry. A more sophisticated bounded best-so-far policy is
  possible if explicitly selected and independently validated.
- Every move records family, path and before/after subtree. Replay checks
  the input expression, typed metadata/versions, policy including disabled
  families and algorithm tuple, and machine. It re-enumerates guards for
  each proposed certificate step, checks type and limits and re-lowers to an
  acyclic plan with identical recomputed costs. Test invalid certificate,
  disabled family, altered version/target/algorithm and forged peak all
  fail. The snapshot is an in-memory structural equality fixture, not a
  cryptographic artifact format, trusted theorem certificate, or general
  plan-cache design. It conservatively refuses any version change; future
  production may prove safe plan reuse for identity-preserving shape/
  content updates with separate current guard checks and data-cache
  invalidation. Production must pin rule/theorem/ABI/target versions and
  record all assumptions needed by the actual lowerer; proofs alone do not
  imply applicability to a particular device.
- When no new legal choice beats the baseline in toy (work, peak) ordering,
  preserve baseline on ties. Do not infer solver equivalence from minimizer
  equivalence, or permit search to change algorithm, iteration count,
  tolerance, preconditioner, approximation, rank, precision or derivative
  contract. Search/replay is confined to the declared operator computation.

## Why extraction needs DAG and lifetime accounting

The model lowers each candidate to a deterministic topological vector-
application DAG with common subexpressions identified by exact operand
identity, adjoint flag and input node. It counts vector operations and live
immutable arrays, allocates a new output before releasing inputs at last
use, includes input/output, and charges 16 bytes per complex entry. It
does **not** assemble dense matrices, model actual CUDA/CPU buffers, fusion,
tiling, static weights, scratch, transfers, allocation/aliasing or time.
Its atom work units are synthetic; use existing MRLang cost and memory
planner for actual extraction.

Two counterexamples to simplistic extraction, verified by the tests:

1. `A(B+C)` is preferable by leaf work to `AB+AC` if A is expensive,
   but the shared intermediate may be larger. A synthetic rectangular
   example (A 1×8, B and C 8×1) costs **203 work units / 160 peak bytes**
   baseline and **110 / 384** factored. Under the modeled 160-byte limit
   baseline wins; under an impossible limit the oracle refuses instead
   of changing math or budget. Common right-hand applications can already
   share work in an unfactored expression: the DAG executes Q just once
   in `RQ+SQ`. A tree-only FLOP count would give the wrong comparison.
2. In a toy binary tree `(AB+DF)+AC`, with A relatively expensive, an
   immediate-work-improving local-rule policy is stuck. The depth-4
   exploration admits 16 states, considers 46 edges and selects a
   3-move certificate (sum commute, sum associate, factor): **108→58
   modeled work units**, 128 modeled peak bytes both. This is an example
   of why preserving temporarily equal-work alternatives can be useful,
   not evidence of improvement versus MRLang's real n-ary ShareEnds
   which may already group these terms. No measured timings or memories
   are inferred from either example.

## Integration gates (not completed by this reference)

1. Instrument and compare the actual current-best rewrite/compiler path,
   with all existing optimizations enabled. Quantify where that path
   excludes a legal and material alternative, not where our synthetic
   two-operand greedy policy loses. Select inexpensive dynamic programming
   or bounded search rather than a global e-graph if it pays better.
2. Start from the shared MRI denotation, rule/guard/theorem registry and
   actual source descriptions; preserve shape, real/complex linearity,
   layout, boundary, units and immutable vs live identity. Rule provenance
   for actual selected expressions must be independently checked, not read
   from the illustrative rule names here. Reject unproved Fourier/weight
   commutation, changed model approximations, unsafe mutation/CSE or
   derivative/control-flow rewrites. Preserve user decisions and allow
   opt-out or pinned regions without disabling unrelated optimization.
3. Validate actual lowerability/AOT and cost model with live intermediates,
   scratch/persistent/setup bytes, transfer/device constraints and legal
   scheduling. Extract only a verified acyclic executable graph under
   user budget. If no eligible candidate remains, use the legal canonical
   baseline or explicitly report infeasibility.
4. Actual forward/adjoint/normal and whole-solve/derivative correspondence
   including extreme cancellation, mutation/alias/stochastic/custom
   barriers, cold/warm planning and bounded/replayed plans. Use CPU/A40
   realistic MRLang cases and compare actual additional execution savings
   against planning overhead and cache amortization; actual packaging
   and code-size impact. If no material benefit, preserve current greedy
   implementation.

No full MLIR build, Torch/native run, GPU/worker use, Lean proof, empirical
memory/performance measurement or acceptance milestone is claimed here.
