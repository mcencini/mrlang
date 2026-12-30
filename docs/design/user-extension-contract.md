# User extension contracts

> **Scope note (30 December 2026):** The standalone mathematical
> reference is preserved from the tested checkpoint `b3987fc7`.
> The source inventory below describes its explicitly dated historical
> snapshot, not the current public API or implementation status.
> Use `docs/design/compiler-contracts.md` and #295 for the current integration boundary. These examples do not establish an available public extension ABI, backend lowering or compiler-visible derivative support.


Scope: #295 M0, supporting #151, #173, #257, #259, #289, #291 and #294.
Audit snapshot: main `163e9e53ccd65f4efde2c223f72a44cd77ca1079`.
This is a contract and test-reference proposal, not a public API, implementation,
new DSL, plugin registry, external ABI, or extension-specific lowering pass.
Implement only after the composable compiler in #151 is stable.

## What already exists

| User surface | Compiler-visible today | Boundary / missing contract |
| --- | --- | --- |
| [LinearOperator](../../src/mrlang/_linop.py), [algebra](../../src/mrlang/_algebra.py) | Composition, sums, scaling, adjoints, normals, axis shapes; built-in factors feed MLIR or native composition. Plans are inspectable. | Base shape is a tuple, not complete semantics/effects/units. `_emit`, `Emitter`, `_unitary`, `_own_adjoint`, `_takes` and internal annotations are implementation details, **not** a public arbitrary-primitive registration ABI. |
| [TorchOp](../../src/mrlang/_torchop.py) | Existing linear-callable prototype path, optional explicit adjoint or PyTorch AD, named in plans. Built-in factors on either side can still fuse. | The callable itself is a PyTorch step, not fused or statically analyzed; it must really be linear. Closure tensor tracking is not an alias/effect proof. |
| [NonlinearOperator / TorchFunction](../../src/mrlang/_nlop.py) | Algebra with linear and nonlinear operators, `linearize`, explicit `jvp(x, dx)` and `vjp(x, dy)` or PyTorch AD. Shape, real-coordinate conventions and Jacobian operators are already present. | Custom derivative callback is not generally a native derivative program. Merely returning matching shapes does not prove derivative consistency, higher-order availability, or linearity. |
| [SignalModel](../../src/mrlang/_model.py), [equations](../../src/mrlang/_equation.py), [formula runtime](../../src/mrlang/_formula.py) | A trace of supported PyTorch voxel arithmetic on named stand-in unknowns; known maps, real/imag parts, scalar arithmetic, selections, reductions over nonspatial axes, products, derivatives/normal products. This already permits some novel signal equations without compiler edits. | `serves` is float32, nonempty rank 2–5, and a present formula library. The stand-in refuses looking at unknown values, spatial mixing, gradient of captured known data, or unsupported ops; a model exposing `jacobian`, `A_jvp` or `A_vjp` disables the formula reader. Fallback calls the user's model; output conversion in `_frames_first` is part of the current SignalModel convention. Do not equate this path with general arbitrary-PyTorch-to-native compilation. |
| [Train / EPGSequence](../../src/mrlang/_epg.py), [SequenceModel](../../src/mrlang/_sequences.py), [sampled pulses](../../src/mrlang/_pulse.py) | User-defined ordering of known events, parameterized compiled spin physics and specified derivatives. | A new evolution law, state structure or integrator beyond those known events is not an arbitrary transparent extension today. Reuse #291's discrete integration semantics. |
| [Rearrangements and convolution](../../src/mrlang/_shape.py), [Sampled](../../src/mrlang/_sampled.py), Gradient | Existing indexed and local operations, concrete boundaries; convolution can be a compiled composition of FFTs and multiplication. | Not a general custom stencil/sparsity/boundary language; some shape operators are PyTorch copies. Follow #287/#288's shared structure, not special cases for each new use. |
| [Prior](../../src/mrlang/priors.py), [ProximalBlock](../../src/mrlang/_blocks.py), [Unrolled](../../src/mrlang/_unrolled.py), [FixedPoint](../../src/mrlang/_fixed_point.py) | Custom proximal step/transform; user-defined frozen state and `start` / `iterate` on a tape (`apply`, `normal`, `sum`, `prox`, `split`, `solve`); native execution of eligible tape steps and a `native=False` PyTorch route. | Non-native proximal steps materialize at a boundary (`_tape.Native._called`); not all user code is a tape operation. The default `Prior._symmetric` is a private assumption, not a universal proof for custom denoisers or arbitrary proximal callbacks. The finite tape derivative vs implicit fixed-point derivative remain distinct user choices. |

The compiler side already has a conservative unknown-factor path
(`_rewrite._factor` starts as `OPAQUE`; `_composed._records` returns None for
unrecognized factors), numbered buffer programs with explicit callbacks
(`_native.Program`), and the native tape list and derivatives
(`runtime/common/list.h`, `_tape`). These are the natural integration points.
The existing source build enumerates forms (`tools/build_kernels.py`,
`tools/build_lines.py`); `_runtime.kernel` checks shipped libraries, and
`MRLANG_JIT` is opt-in. The public extension path must ultimately work with
general lowering/planning and AOT deployment, not a new catalogue entry for
every user-authored physics/reconstruction. There is no claim this migration
is complete. `_apply._check_precision` rejects native callbacks outside the
supported single-precision path; `_autograd.Once` explicitly refuses
unsupported second derivatives. Do not remove these diagnostics prematurely.

## Proposed minimum contract

Expose semantics through the existing operator/model/step abstractions; do not
freeze an internal factor record, MLIR dialect syntax, pointer or tape layout.
Start with contracts for composition, then add compiler-visible expressions
using the current DSL/general passes.

- **Meaning and version:** stable user semantic identity and version, operation
  kind and declared algorithm; versioned changes to that definition,
  derivative rule, semantic dependencies, or numerical contract invalidate
  cached plans and claims. Code identity/shape alone is not data identity;
  delegate dependency tracking to #257 rather than building a second cache.
- **Signature:** input/output/state shapes, roles and axes (including batch,
  voxel, coils and contrast when applicable), dtype and real/complex domain,
  explicit inner-product convention, units where meaningful, boundary and
  valid-domain rules, precision/method/tolerance policy. Runtime dimensions
  and strides have checked bounds; equality of shape does not allow an axis
  permutation, unit conversion, cast, or aliasing. A declaration has to
  satisfy the selected target's capabilities.
- **Execution:** transparent definition from existing supported constructs,
  explicitly chosen implementation (including manual algorithm), or opaque
  external callback. A transparent definition exposes dependencies and
  composition for eligibility; it does not mean every transformation or
  target is supported. Preserve use of existing backend and prebuilt/AOT
  packaging. A user-selected reference or fallback is an explicit choice,
  with the same required semantics and declared representation, and records
  the reason. No hidden target transfer, precision change, alternative
  discretization, approximation, or unrequested algorithm replacement.
- **Effects and ownership:** explicit input/output read/write/alias policy,
  borrowed vs owned memory, mutability, lifetime, layout/stride/device/ABI,
  stream completion, error handling, side effects, RNG/state & replay
  contracts. An unknown callback is conservatively effectful and opaque.
  A declared-pure opaque call is still opaque inside; duplication, elimination,
  reordering, hoisting, speculation, movement or replacement require additional
  evidence and permitted transformations. A pointer address is not proof of
  aliasing or lifetime. In a finite algorithm, preserve callback count/order,
  termination, observation timing, and state updates.
- **Derivatives:** make operation and derivative target explicit; distinguish
  real-linear vs complex-linear adjoints, JVP/VJP input/output signatures,
  parameter and state/RNG dependencies, finite/implicit/higher-order
  semantics (#294), and available orders. A user rule is an explicit
  implementation with its own supported methods and targets. Validate types
  and test adjoint/finite differences where justified; absence is a
  capability error, not zero. An unavailable derivative does not license a
  different rule or another algorithm. User may choose another consistent
  reference/derivative implementation explicitly.
- **Properties:** use #289's existing/shared inference and guards. Distinguish
  derived/proved facts, finite correspondence tests, externally supplied
  assumptions, and unknown. Validated metadata alone does not establish
  positivity, invertibility, linearity or equivalence. If users explicitly
  opt in to a scoped structural assumption, report that optimization
  depends on an assumption, not a proof. Invalidate on a changed dependency.
  In production, provenance and guards are assigned/checked by the
  trusted inference layer; caller text cannot manufacture a proof.
- **User control/diagnostics:** locks on algorithm, numerical policy, order,
  derivative target and permitted transforms must remain binding.
  Surface the chosen path, reason for rejected transformations, unsupported
  dtype/shape/target/ABI/operation/derivative, scoped assumptions and
  fallback. Invalid declarations and runtime errors are not an invitation
  to catch and rerun another implementation, potentially duplicating effects.

### Integration and progression

1. At stable #151, inventory supported transparent primitives and existing
   tape/model contracts; express capabilities and shape/axis/precision/effect
   information without changing current explicit algorithms. Keep opaque
   PyTorch/reference paths and `block.native=False` useful.
2. Extend general lowering only for supported transparent expressions,
   including user-defined local and dynamical expressions when #287–#291
   semantics exist. No new per-extension native kernel catalogue.
3. For selected external code, support an explicit, versioned opaque
   runtime boundary with clear memory, derivative and target restrictions.
   Give actionable incompatibility diagnostics; opaque does not mean
   arbitrary native pointer injection or unvalidated cross-target calls.
4. Compose user-authored examples with built-in operators and steps; show
   actual plan visibility, checked transformations, pointer/lifetime handling,
   numerical/derivative CI and #173 correspondence. Build AOT artifacts on
   supported targets without requiring end-user CUDA toolchains; compare
   matched user-selected contracts on CPU/A40, explaining genuinely
   unavoidable barriers. None of these implementation/hardware claims are
   established by this document.

## Independent acceptance-reference examples

`compiler/test/test_extension_contract_reference.py` is runnable with:

    python compiler/test/test_extension_contract_reference.py

It contains only test-local metadata and mathematical examples (not an API,
interpreter for MRI programs, optimizer, or second property system).

- A rectangular complex local operator with a clamped, duplicate column
  contribution, explicit adjoint, and diagonal composition. Verify against
  a separately constructed dense matrix on 100 seeded small inputs and
  adjoint identities. A claimed unitary property is false.
- A toy voxel signal with two real unknowns and two complex contrasts
  (no claim of a physical MRI model), explicit JVP/VJP and a composed
  complex encoding. Across 100 smooth inputs, compare to central
  differences, real-coordinate duality, and the encoding's Hermitian
  pullback. A sign error is rejected by an independent duality check.
  This checks only first-order smooth correspondence.
- A user-prescribed finite relaxed projection step with exact fractions.
  Three iterates from -2 are -1, -1/4 and 5/16. Moving projection past
  relaxation produces a different answer. A selected opaque stateful
  callback returns different results on two identical inputs; it is not
  correct to treat these calls as one expression.
- Reject incompatible shape/axes/dtype/unit/layout/device, invalid
  declaration/output, unapproved fallback, changed semantic revision,
  invalid external ABI, missing derivatives and stale/unsupported
  structural facts. Preserve explicit opaque/manual choices and
  optimization locks. Do not catch a selected callback's exception to
  retry a different implementation.

Cloud evidence: all six test groups passed on Python 3.12. Across the 100
signal cases, maximum absolute JVP finite-difference error was 8.47e-11,
real duality residual 4.44e-16, and composed VJP finite-difference error
1.25e-10. Temporary one-line mutants (unguarded fallback, opaque treated as
transparent, missing complex conjugation, moved projection, wrong JVP,
unconditionally trusted structural assertion) each failed the corresponding
test; the restored fixture passed.

These six test groups run on standard-library Python. The fixture's tagged
ports and decisions illustrate the contract rather than certifying real
tensor storage, external ABI, effects, native lowering, arbitrary supplied
derivatives, or legal compiler transformations. The design intentionally
requires execution-level evidence in future work.
