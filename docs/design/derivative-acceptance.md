# Higher-order differentiation acceptance

[Issue #294](https://github.com/mcencini/mrlang/issues/294), reviewed
against b8147966 and the additional [CPU M2 checks](solver-responses.md). **The composed CPU example
meets M1 and M3 for the supported compositions. [CPU M4 evidence](phase-response.md) is available. M2 and M4 device coverage remains open.** See the
[inventory](derivative-coverage.md) for individual transform orders and
refusals. Module paths below are relative to `src/mrlang/` and runtime
tests to `src/tests/`.

## Parent requirements

| Requirement | Implemented scope and reproducible evidence | Remaining obligation |
|---|---|---|
| M0, semantics and user control | The inventory defines real pairing for complex tensors, shared parameters, axes, stochastic replay, state and nonsmooth events. `_autograd.Once` guards opaque first-order paths. See `compiler/test/test_derivative_inventory.py`, `test_derivatives.py`, `test_similar.py` and `test_perk.py`. | M0 is complete as an audit. Users select the model, finite iteration count or root semantics explicitly. [Compiler contracts](compiler-contracts.md) still need independent locks, reasons, tolerances and failure reporting across all execution paths. |
| M1, composition and higher products | `_nlop.py`, `_autograd.py`, `_func_cg.py` and `_stencil.py` support selected nested JVPs, VJPs and Hessian products, including shared or packed weights, trained coils, batching and local operators. The [compiled CPU signal plan](signal-products.md) shares formula programs, captured maps and generated acquisition passes across mixed JVPs and VJPs. It composes readouts from sums, chains, automatic and explicit higher rules with shared stages. The [native schedule](signal-products.md#native-program-scheduling-and-storage) binds both derivative orders, skips proven literal-zero tiles and limits contrast scratch for independent-voxel loss and normal products. See `test_signal_tiles.py`, `test_signal_products.py`, `test_func_cg.py`, `test_cg_weights.py`, `test_stencil.py` and `test_finite_strain.py`. | Broader native lowering, #289 structure and memory planning across arbitrary operator graphs and devices remain open. User JVP/VJP callbacks do not supply higher rules automatically. Registration, composition and missing-rule diagnostics remain partial under [#295](user-extension-contract.md). |
| M2, finite algorithms | `_cg_steps.py`, `_gauss_newton_steps.py` and recorded proximal steps differentiate prescribed recurrences and eligible preconditioners. Tests in `test_cg_steps.py`, `test_encoded_echo_steps.py`, `test_proximal_curvature.py` and `test_elastic_steps.py` cover checkpointed reverse paths. [Finite SignalModel fits](gauss-newton-steps.md#cpu-comparison-on-a-common-objective) compare both mixed reverse orders with the stationary branch on the same trainable non-Cartesian acquisition. | Checkpointing restricts forward transforms. General native solver tapes, adaptive acceptance, line search and changing active sets lack this higher-order contract. |
| M2, solutions and calibration | Shifted CG, damped least squares and adaptive SENSE have selected checked response solves. [Stationary voxel fits](signal-equations.md#stationary-fit-sensitivity) use paired matrix-free products with residual curvature for data, prior and penalty changes. [Fixed acquisitions](signal-equations.md#stationary-fits-with-a-fixed-acquisition) couple the voxels and require global residual checks. [Shared Cartesian maps](signal-equations.md#stationary-fits-with-trainable-coil-maps), [real sampling weights](signal-equations.md#stationary-fits-with-trainable-sampling-weights) and [dense temporal bases](signal-equations.md#stationary-fits-with-a-trainable-temporal-basis) support joint explicit JVPs and VJPs at fixed locations. [Non-Cartesian trajectories and maps](signal-equations.md#stationary-fits-with-a-trainable-trajectory) can vary together with [sample weights and temporal bases](signal-equations.md#stationary-fits-with-non-cartesian-weights-and-bases). [Mixed second responses](signal-equations.md#mixed-second-responses-at-a-stationary-fit) include joint acquisition changes. The explicit products are detached. `_implicit_echo.py` includes residual curvature with small dense local Hessians, a definiteness test and condition and correction limits. The [matrix-free fixed-point system](solver-responses.md) checks primal and response residuals, active-set separation and local solution selection. See `test_root_response.py`, `test_implicit_sense.py`, `test_trainable_nufft_solve.py`, `test_elastic_equilibrium_api.py`, `test_grappa_calibration_reference.py` and `test_fixed_point_reference.py`. | Beyond smooth contractions, grouped diagonal IST and positive ridge calibration, noncontractive maps, changing support and arbitrary calibration geometries remain outside that scope. `_model._GaussNewton` omits residual curvature. Do not assume a smooth unique solution at rank loss, singularity, a branch change or nonconvergence. Broader refusal checks and explicit solution selection would be needed. |
| M3, reuse across consumers | `uncertainty.py` propagates first derivatives (#230), `_unrolled.py` supports training (#283) and `_adjoint.py` covers prescribed spin dynamics (#291). One [CPU product plan](signal-products.md) serves loss curvature, tissue predictor gradients and curvature under smooth user objectives, correlated noise with varying scale, prescribed event times in Euler and midpoint programs and a preconditioned normal solve with zero coefficient rounding allowance. See [uncertainty correspondence](uncertainty-correspondence.md), `test_training.py` and [discrete dynamics](discrete-dynamics-reference.md). `_tune_solve.py` can include a data pullback and `_adaptive_grad.py` differentiates the original equation. | Beyond [compiled CPU signals](signal-products.md), general partitioning, foreign extension lowering, full training graphs, varying covariance factors and implicit event-location derivatives remain open. Discrete and continuous adjoints, event sensitivities and derivatives of policy choices remain distinct. |
| M4, evidence | [Echo curvature](echo-curvature.md) measures setup, warm latency, peak RSS, scaling and product counts for signal → SENSE → CG → rate estimation. It checks complex128 references, adjoint conventions, checkpointing, mixed symmetry and step refinement. [Look-Locker fitting](echo-integration.md) compares precision under one stationary target and rejects an inaccurate compact proposal. | [CPU phase and rate comparisons](phase-response.md) include all Hessian columns, original residuals, manual FP32 and opt-in BF16 reconstruction at matched output limits, branch refusals and independent small-system checks. Matched A40 execution remains open. [#173](verification-acceptance.md) has algebra and access checks. General derivative transform and guard correspondence is open. |

## Comparing the requested derivative targets

[The new CPU test](../../src/tests/test_echo_derivative_targets.py)
holds noisy k-space data fixed and varies echo times and complex coil
maps independently. A four-echo, two-coil 3×3 problem uses `MultiEcho`,
`Sense` and a penalty of 1.5. The loss is the mean fitted rate parameter.
Both derivative orders use the ordinary APIs. No pipeline-specific
derivative is installed. Relative data misfit must exceed 1%.

The independent complex128 reference uses an explicit centered DFT.
For one finite update it projects onto four Krylov directions and checks
that the inner residual is nonzero. For the stationary branch it eliminates
complex water and solves the scalar rate equation with residual curvature.
Four-corner refits at steps 0.2, 0.1, 0.05 and 0.025 must show second-order
refinement before extrapolation.

| Requested product | Mixed time and map derivative |
|---|---:|
| One Gauss–Newton step, four CG steps | −7.77432e−4 |
| Six Gauss–Newton steps, four CG steps each | +5.10770e−4 |
| Checked implicit derivative at the six-step candidate | +5.10770e−4 |

The first step reverses the sign. Agreement after six steps is specific
to this input and direction. It does not justify replacing an unroll by
a stationary derivative.

From the repository root with CPU libraries installed, run

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q src/tests/test_{stationary_signal,echo_derivative_targets,encoded_echo_steps,implicit_sense,proximal_curvature}.py
python -m pytest -q compiler/test/test_{derivative_inventory,implicit_second_order_reference,extension_contract_reference}.py
```
