# Where the compiler's contracts meet

Integration note for #297; dependencies #289, #294 and #295. Read with
[compiler-roadmap.md](compiler-roadmap.md), [passes.md](passes.md) and
[whole-step.md](whole-step.md), which describe the current compiler work. This
is a source audit and proposed integration contract, not an implementation
or a new IR. Sources inspected at main `70a8a4d90fc43c2443684fd56e887f9c7f8f821d`
(28 December 2026; initial audit at `a7297f4f0b0e3da3eaedae52a38dc9d96b103719`,
updated for the merged Blend pass). Paths and symbols below refer to that snapshot; in
particular, measure and re-audit the common pass boundary after #151 lands.

## Who owns what today

| Layer | Current implementation and the contract it should retain |
| --- | --- |
| Source expression and numerical intent | `src/mrlang/_linop.py::LinearOperator`: shapes, application, composition, adjoint, normal. `_nlop.py::NonlinearOperator`: evaluation and a derivative as a linear operator at a point. `priors.py`: transform and proximal map. `_solvers.py`, `_blocks.py::ProximalBlock.iterate`, `_unrolled.py::Unrolled` and `_fixed_point.py::FixedPoint`: chosen algorithm, stopping, state and differentiation target. These are not decisions the kernel planner should make. |
| Operator denotation and algebra | `compiler/include/mrlang/Dialect/MRI/MRIOps.td` states the operators' meanings, including real-part, transforms, composition and opaque symbolic operators. `compiler/lib/Dialect/MRI/NormalRules.cpp` and `SimplifyProducts.cpp` implement algebraic rules. `_linop.py::Emitter` writes operator IR. `_rewrite.py::_described` and `compiler/lib/Rewriter/Rewriter.cpp::Rewriter` bridge source products to those native rules; the descriptor transports flags and identity, not a second rewrite language. |
| Factor structure and pass legality | `runtime/common/rules.h::Factor`, `Along`, `Lines`, `Legs`, `Gridded`, `separable` and `readout`. `_rules.py::describe` and `compiler/lib/Dialect/MRI/EmitLines.cpp::described` describe source and IR factors to the shared rules. This is structural admission, not a statement that a target, layout, dtype or AOT binary can execute the product. See [pass-descriptors.md](pass-descriptors.md) and `src/tests/test_rule_descriptors.py`. |
| General composed passes | `_composed.py::_records` describes the actual weights, sizes, strides and addresses for `runtime/common/compose.h::{Factor,Plan}`; `runtime/cuda/lines/any.cu` executes the plan. `compose.h` uses a graph of images, live windows and reusable buffer parts; the factor layout is 44 words, with a matching C++ size assertion. `src/tests/test_composed.py` checks numerical results. This is a target/storage-facing projection of the expression and therefore a candidate consumer of the same upstream facts as the structural rules, not a second source of mathematical truth. |
| Scalar and state physics | `_equation.py` reads representable voxelwise PyTorch expressions; `runtime/formula_writer.h` generates formula programs that `_formula.py` runs. `_epg.py::Train.tables` writes an EPG event/state description; `mri.epg` in the dialect and `LowerEPG.cpp` lower its computation. These are existing compiler inputs, not precedents for adding one kernel per new model. |
| Derivative contracts | `_autograd.py::Once`, `Solution`, `ProximalSolution`, `Linearized` and `_nlop.py::NonlinearOperator.linearize`. For native steps, `runtime/common/list.h::Derivative`, `Transpose`, `Tangent` derive lists from their operations. `_model.py::_GaussNewton` specifies the fit sensitivity; `uncertainty.py` reuses first-order sensitivity. These mechanisms currently cover different derivative domains; they need a common description of what they differentiate, not an unrelated AD engine. |
| Whole-step graph and state | `_tape.py::{Plain,Native,Listing,Plan,Compiled}`, `_native.py::{Program,Pool}`, `runtime/common/list.h::{Node,Step,Compiled}` and `runtime/layers.h`. Numbered arrays and operator calls preserve data and operation dependencies; native list rewrites, differentiation and lifetimes operate across calls. Operator algebra belongs in the operator compiler. A list operation may call a separately planned operator or a callback; an effectful operation must retain its ordering here even if its tensor result is not used. |
| Resource planner and target execution | `runtime/common/{counts,cost,schedules,slabs,budget}.h` and `runtime/python/planner.h` count resource/time features and choose plans, exposed through `_choices.py`, `_schedules.py`, `_stream.py` and `_apply.py::_plan`. `_runtime.py::kernel` resolves compiled forms; `_wisdom.py` stores measured winners. `_distributed.py::distribute` already implements partitioned operator execution. The planner ranks eligible representations/schedules under a constraint; a measured winner is not proof of algebra, differentiability or accuracy. |
| Visible and external extension points | `_model.py::SignalModel`, `_nlop.py::TorchFunction` with optional JVP/VJP, `_torchop.py::TorchOp` with optional adjoint, `ProximalBlock.iterate` and the prior's `prox/transform` protocol. `_traced.py::Handle`/ `Part` mediate operator calls under PyTorch compilation. `_native.py::Program` calls separately planned kernels or callbacks. Preserve these paths, with transparent extensions where the DSL has semantics and a clearly marked barrier where it does not. |
| Verification | `verification/` and `compiler/test/denotation.py` express exact meaning independently of the compiler; actual rewrite and guard tests check correspondence. See [formal-verification.md](formal-verification.md). This is the place to add obligations and tests, not a numerical execution library; exact complex algebra, IEEE error, bounds/aliasing, and target validation are distinct claims. |

The operator representation, scalar expressions, event tables and native
operation lists need not become one data structure. They need translations
that preserve the claims in the table. The useful integration diagram is

```text
written expression / chosen algorithm + numerical contract
  operator / formula / event description
    mathematical properties and guarded rules
      target-independent legal candidates
  whole-step list (operators + state, effects, and derivative requests)
    shared resource accounting and legal lowering/scheduling
      AOT passes, libraries and declared callbacks
        execution; actual decisions, usage and numerical evidence
```

In particular, arbitrarily combining independently correct optimization passes
is not itself a correctness argument.

## Information that must cross those boundaries

The following is a *proposed contract checklist*, not new public classes or
an ABI proposal. Keep information on existing representations where possible.

1. **Denotation and identity.** Input/output shape, logical axes and units;
   real-coordinate vs complex-linear semantics, conjugation, transform
   direction, scale, sampling/centering and boundary conventions; exact vs
   approximate model/discretization. Identify operand values/dependencies
   separately from their layout and storage addresses.
2. **Facts and their validity.** For each fact `value, scope, premises,
   origin, invalidation`: symbolic proof/derived rule, explicitly declared
   assumption, runtime check, heuristic evidence, or unknown. Unknown is
   never false or zero. Approximate/empirical facts are not exact ones.
   Extend existing semantic facts/rule guards (#289); do not introduce a
   parallel property database independent of the IR. If a length, mask,
   dependency, scalar precision, parameter version or boundary changes, all
   dependent claims and candidate plans must be revalidated or dropped.
3. **Effects and ownership.** Reads, writes, in-place operations, external
   aliases, random/state tokens, callback ordering, synchronization/lifetime,
   and external data versions. An unknown callback can inhibit caching,
   duplication, reordering and eviction across it even if its linear map can
   be composed algebraically. Distinguish logical dependency and storage
   alias; both matter. Remote communication and halo operations have their
   own effects and dependencies.
4. **Derivative intent.** Requested direction, coordinate convention,
   differentiation targets (including captured parameters), point and
   validity domain, order and whether it is of the actual finite program,
   an implicit converged solution, or an approximation such as
   Gauss--Newton. Propagate this contract through operators, solver/state
   nodes and uncertainty/training. A first-order tangent/adjoint pair does
   not imply a second-order derivative of the underlying parameters.
5. **Locks, choices and evidence.** Separate user locks from allowed
   choices, heuristics and performance estimates. Keep a user-authored
   algorithm, objective, discretization, precision/error, derivative mode,
   stopping and order constraints binding. Describe eligibility failures
   before costing the remaining choices; show the chosen schedule/algorithm
   and numerical convention afterwards. Only the user's delegated choices
   can change an algorithm or relax accuracy. If a lock prevents an
   admissible plan, explain and refuse rather than silently substituting.

Use a single representation of each fact at the layer that owns its truth.
Crossings should transfer the relevant facts and provenance and explicitly
drop facts that the receiving representation cannot justify. In particular
the eight-word structural descriptor, the ten-word rewrite bridge and the
44-word storage-facing composer record serve different purposes. Do not copy
all public facts into these ABIs or assume that a data pointer conveys a value
identity, a proof or a dependency version. The recent `Blend` pass is a concrete
case: distinguish the declared matrix interpolation from how its entries are
materialized or made on the fly, and preserve the interpolation's error,
parameter derivatives and invalidation dependencies. Add correspondence tests
for the actual facts crossing these projections, rather than enforce artificial
field-for-field equality where their contracts differ.

## Four concrete integration risks

These observations are from the pinned source, not a report of test failures.

- **Opacity is not a general purity/effect certificate.** `MRI_OpaqueOp` in
  `MRIOps.td` is a symbolic linear operator marked `Pure`, with attributes
  such as `hermitian`, `isometry`, `along` and `normal`. Even a valid
  mathematical identity does not authorize removal or repetition of an
  effectful application. `_torchop.py::_tensors` searches closures, module
  parameters, defaults and globals to finite depth for captured tensors.
  This is useful for tracking gradients but not a completeness guarantee
  for read sets, mutation, RNG or external state. For #295, keep the existing
  opaque operator/derivative path, distinguish pure symbolic maps from
  effectful calls and preserve ordering on the execution/list side. Do not
  turn arbitrary Python inspection into a proof of properties.
- **An adjoint fast path is not a positivity certificate.** In
  `_linop.py::LinearOperator.H/N`, a `_hermitian` flag can return the same
  operator; `_unitary()` can describe left/right identities. Native rules
  already exploit structural attributes. #289 should distinguish Hermitian,
  PSD, SPD, domain-restricted invertibility and numeric conditioning.
  `B.H @ W @ B` with real negative weights can be Hermitian and indefinite;
  rectangular `B.H @ B` may be singular. Verify the guards of existing
  specializations as they are exposed, rather than let #259/#290 guess solver
  eligibility from a normal-looking expression.
- **Two transposes are not a Hessian.** `_autograd.py::Once` deliberately
  refuses unsupported second derivatives via `_Refuse`; the
  `transposing()`/`_Transposed` path of #230 differentiates
  `<J^T w, v>` in the *cotangent*, returning `J v` at a fixed point.
  `Solution` holds the solution fixed in the residual for first-order
  implicit differentiation; `_nlop.py::TorchFunction.linearize` detaches the
  evaluation point; `_model.py::_GaussNewton` uses `J.H @ J + lam I`,
  omitting residual curvature. These are intentional current scopes.
  Preserve refusal as the safe default until true parameter derivatives
  are implemented. An implicit solve differentiated a second time must
  account for changes in the linear system and solution, not merely run
  its current tangent rule twice. For an explicit finite iteration count the
  derivative of the whole iteration (including any declared stopping
  convention) is yet another contract.
- **Lifetime and reuse have different proof obligations.** The `_kept` /
  `bare` scheme (see [ownership.md](ownership.md)) prevents derived
  operator reference cycles; the operator docstring says live-weight
  operators are remade when weights change. `Emitter.weight` deduplicates
  tensor identities, and native lists recycle last-use arrays and
  `Compiled` caches programs/views with locks. These do not license a
  result cache across mutations or runs. For #257/#283, first reuse plans
  under valid structural keys; reuse values only with a correct dependency
  and version/effect contract (including external content, RNG, shared noise
  and aliasing). Derivatives must not read storage overwritten by an
  asynchronous execution or a subsequent linearization.

The same distinction between contract and current optimization knob matters
for manual control. `_stream.memory` already exposes budget/slab/streams/
device/copies/lend; `Unrolled` exposes iteration count/detach/checkpoint.
`_runtime.kernel` can select an available form via `MRLANG_LINES` (it only
uses the value if the form exists), and `_solvers.cg` floors the requested
tolerance at a rounding threshold as documented. Existing solver and precision
conventions should remain explicit and testable, not retroactively called
strict locks. New hard-lock semantics should validate and report the
effective choice, or refuse. In particular the current workspace accounting
is not itself a proof of a strict memory limit (#292 is addressing one such
case); `_choices.pick`'s machine/version-keyed wisdom is a performance
cache, not certification that a choice remains legal. Use existing controls
and diagnostics (operator `plan`, block `operations`, `solver_plan`,
schedule tables) rather than start another planner interface.

## Order of the first integrating slices

This is dependency guidance for #297, not an instruction to start follow-up
implementation before #151 is stable. Independent validation/design can
proceed, and the formal work #173 can continue in parallel.

1. **#151 establishes the actual factor → generated pass and whole-list
   interface.** Review after merging the current pass/lowering work, including
   the #280/#293 work and gradient/uncertainty PRs. Stabilize the
   common descriptor/plan correspondence tests; avoid duplicating a soon-to-
   change emitter or native planner.
2. **First shared contract slice of #289+#295.** Pick one already supported
   transparent composed expression and one opaque extension. Trace its
   mathematical properties from source through actual rewrite/descriptor to
   costed plan. Represent conservative unknown/proven/declared distinctions,
   scope and the explicitly requested algorithm. Reuse the native
   analysis/rules and existing public extension surfaces. Prove/check relevant
   facts and guards using #173. This slice is useful before the entire
   property inference or extension roadmap is completed.
3. **#294 uses that boundary.** Start with a parameterized linear solve and a
   transparent nonlinear expression, implementing independently testable
   mixed/HVP products only where the derivative target and domain are
   explicit. Route first- and higher-order products through existing native
   operators/lists where supported. In parallel document the opaque callback
   derivative contract. #290 can provide numerical methods without depending
   on every property/AD feature; #259 may choose among them only with explicit
   authorization and valid premises.
4. **Other consumers extend the shared contracts rather than duplicate
   them.** #287/#288 contribute reach/dependence/index structure; #256/#291
   contribute ordered state evolution and differentiation domains; #261
   consumes proven facts and numerical locks; #254 contributes precision/error
   constraints; #257/#258/#283 consume dependency/effect and resource facts;
   #230 consumes derivative and statistical contracts. Coordinate overlapping
   work rather than mark one issue fully blocked by another. Share cost
   counts and plan eligibility before trying to produce one more global
   cost formula.

## Minimal review fixtures for that first slice

Add these to appropriate existing test suites as implementations land. They
are proposed regressions, **not results from the source audit**. Use fresh
seeds for randomized cases, actual native compiler/plan paths, independent
references and controlled ablations; do not claim a CPU test validates a
GPU kernel.

| Fixture | Independent expectation / cross-feature guard |
| --- | --- |
| Complex rectangular matrix B, signed real W, nonuniform zero weights, compositions with B.H | Dense double reference, duality. Packed Hermitian normal rules may apply where legal, but indefinite W and null directions cannot justify SPD-only algorithms; explicit solver selection unchanged. Test a misleading declared fact and its scope. |
| Small diagonal K(p) = diag(1+p²,3+p); b independent of p; x=K⁻¹ b, real p in a positive-definite region | Analytic x'(p)=-K⁻¹ K' x; x''(p)=K⁻¹(2 K' K⁻¹ K' x-K'' x). Compare mixed data/parameter derivatives against analytic values and high-precision differences. A separately implemented fixed finite CG or other optimizer trajectory has the derivative of that trajectory, not automatically this expression. |
| Transparent extension with a custom weight and an opaque extension that mutates a counter or reads changing external state; compose with a transform and adjoint of the pure portion | Value and call-order reference; no duplicated/skipped callback, no stale result reuse, no unsupported derivative treated as zero. Pure compiled sides remain eligible for ordinary fusion. With an explicitly pure extension, invalid assumptions or mismatched shape/adjoint must be diagnosed where checkable. |
| Shared acquisition/parameter input modified in place or replaced; same shapes and device; another run with a different RNG seed and shared-noise input | Allowed plan reuse vs forbidden stale value reuse; compare recomputation after each permitted mutation, or explicit refusal/rebuild for unsupported mutations; retained derivative/probe state is not overwritten; no false independence for shared sources. Include disabling cache and explicit dtype/algorithm lock. |
| Native whole step composing a coil encoding, local prior, and chosen iterative solver under small and generous memory budgets | Same objective, steps/termination/derivative contract, output/residual and accuracy policy with eligible optimizations on/off. Verify effective budget/accounting and report when impossible; checked lifetimes including host/device transfers and opaque boundaries. Measure peak and time separately; qualify measurements by actual platform. |

Record the source version, guard/proof provenance, requested/effective choices,
and actual plan/fallback with each fixture. For the pre-MRM gate select a few
real scientific compositions plus these regressions, rather than attempt
every possible pairwise feature combination. #232 remains the manuscript
experiments tracker; prospective scanner orchestration remains outside this
integration scope.
