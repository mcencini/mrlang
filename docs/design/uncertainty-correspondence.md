# Uncertainty: from mathematical contract to execution

For the subsequent [CPU partition proof and numerical checks](cpu-numerical-audit.md#source-and-partition-correspondence),
see the Phase 2 audit. The historical notes below describe their pinned revisions.
The current `_linearity` also evaluates `_diagnostic_bend` for even changes.

Source correspondence audit for #230 and #173, as requested in #151.
Pinned main: `90e25fc2de7d86589d9bff69e1ecea5586e5694f` (29 December 2026).
Read with [uncertainty.md](uncertainty.md) and
[compiler-contracts.md](compiler-contracts.md). This is a map of the existing
implementation, not a proof of C++/CUDA correctness, new numerical algorithm,
or report of a new native test run. The names and paths in the tables were
checked against that commit. Follow-up at main `0f4800bfb62f0c771e759e9d8ece89c0a155f19e` confirms
#385's dtype allocation repair and the remaining odd-only perturbation
diagnostic described below. Re-audit the native interfaces after subsequent
compiler changes.

All theorem names below are in the `MriVerification` namespace in
`verification/MriVerification/`. The examples in the last column are
existing regression tests, not tests executed by this audit.

## Statistical and derivative correspondence

| Exact theorem(s) | Actual execution path and representation | Preconditions, remaining correspondence and test evidence |
| --- | --- | --- |
| `Uncertainty.covariance_pushforward`, `factor_pushforward`, `jacobian_affine`, `first_order_is_exact` | `uncertainty.py::Noisy` specifies an additive source; `covariance` computes requested entries of J C Jᵀ through `_by_gradients` or `_Sensitivity.forth` and `_Moments`. | Exact for an affine program with the specified covariance and an exact derivative. Nonlinear covariance, noise-law fidelity, approximate solver derivatives and finite draws are separate. Existing: `test_images_from_correlated_coils`, `test_cg_against_its_closed_form`, `test_a_fit_voxel_by_voxel`. |
| `Uncertainty.fork`, `join`, `independent_sources`, `a_shared_source_is_not_two`, `branches` | `_Sensitivity.__init__` records each positional source once; `covariance` and `_again` enumerate the positions as source IDs. All uses of one program argument share one realized perturbation. `_by_gradients` sums products over the supplied source positions. | Independent positional sources, not a general joint source graph; passing the same Noisy object twice does not itself declare a shared latent source. To model sharing, pass one source and reuse it inside the program. Unknown or captured inputs are conditioned on. Existing: `test_what_shares_its_noise_is_counted_together`, `test_maps_from_the_same_data`, `test_noise_of_a_calibration_that_the_data_share`. Explicit alias/identity rules are still needed for extensions; do not infer independence from different tensor objects or equality from matching storage. |
| `Uncertainty.realForm_mul`, `realForm_adjoint`, `circular_noise`, `quadrature_variance`, `coil_factor` | `Noisy._factor` (module helper `_factor`) builds a Cholesky factor in complex128 and stores complex64 pairs. `Noisy._run` describes outer/channel/inner, scale strides and quadrature count. `runtime/moments.h::draw_place` applies D L to independent normal quadratures; `back_place` applies Lᴴ D to a cotangent. | A real-coordinate adjoint, std per real quadrature, proper complex noise; covariance is D L Lᴴ D per quadrature convention. Cholesky accepts the supported positive-definite case; no general improper complex noise, nonlocal covariance or singular-factor promise. Floating conversion and RNG are not certified by these theorems. Existing: `test_draws_have_the_covariance_asked_for`, `test_the_factor_and_its_transpose`. |
| `Uncertainty.stages`, `forward_is_backward`, `transpose_of_a_transpose`, `chain_backward` | `_Sensitivity.back` uses `torch.autograd.grad`; `record` records Jᵀw with a differentiable cotangent and `_Along`; `forth` transposes the cotangent map for Jv with no repeated primal. The native/PyTorch operators supply the actual adjoints and tangents. | Requires the *same* linear derivative map at the recorded primal, including all requested dependencies and real inner-product convention. An internally consistent JVP/VJP pair is not proof of the correct derivative target. Existing: `test_one_run_serves_every_probe`, `test_the_derivative_of_steps_is_that_of_their_gradient`, `test_the_derivative_of_a_fixed_point_is_that_of_its_gradient`. |
| `Uncertainty.task_variance`, `task_variance_of_a_factor` | `_Outputs.ones` makes weights; `_by_gradients::numbers` applies `Noisy._back` to gradient pieces and `_total` accumulates their real products. `space=0` means outputs are task numbers, not spatial maps. | Each task's VJP must be that of the complete task (e.g. ROI averaging inside the program). A sum of voxel variances does not give ROI variance in a coupled image. Existing: `test_the_mean_of_a_region_needs_its_neighbours`, `test_fixed_point_reference.py::covariance_of_sum`. |
| `LocalityMasks.equal_card_separates`, `local_iff_zero_outside` | `Noisy._locally` checks source axis shape and channel mixing; `_apart` constructs separating equal-cardinality mask codes; `_local` probes support with random weights. `_by_gradients::summed` contracts each voxel's own source gradients. | The theorem requires **all** supported cotangents, not one random cotangent per mask, even with exact mask separation. A finite randomized admission test is not a structural certificate. A Jacobian at one point does not prove global locality. Existing: `test_sets_that_tell_every_two_voxels_apart`, `test_one_coupling_among_voxels_is_seen`. Compiler facts or exhaustive supported basis checks are needed for an unconditional exact-local claim. |
| `Uncertainty.chosen_outputs`, `chosen_block_positive`, `chosen_pairs`, `estimate_positive` | `_Outputs` names output tensors, leading channel indices and real/imag quadratures; `view` exposes one real channel across the spatial suffix; `pairs` is the diagonal or all upper-triangular pairs. `_Moments` groups channels to the native 32-output ABI and accumulates selected entries only. | All output shapes must share the selected spatial suffix. PSD is an exact-arithmetic property of a full chosen block, not a promise for an arbitrary collection of pairs or a rounded matrix. Existing: `test_more_outputs_than_one_call_takes`, `test_sums_of_draws_however_they_are_split`. |
| `Uncertainty.probe`, `probes_unbiased`, `estimate_positive`, `parts_add` | `covariance` records J, generates a fresh draw for each index k and applies J; `_Moments.add` with PRODUCTS dispatches to CPU `add_block` or CUDA `add_voxel`, and `maps` divides by K (known zero mean). | Independent zero-mean draws with correct second moments, fixed J, K>0. Unbiased covariance entries do not imply unbiased SD, guaranteed relative error, or nonlinear covariance. Existing: `test_probes_come_closer_as_one_over_the_root`, `test_sums_of_draws_however_they_are_split`. |
| `Uncertainty.comoment_eq`, `merge_means`, `merge_comoments`, `one_more`, `repeats_unbiased` | `replicas` reruns `_again` for each draw; `_Moments.add` with CENTRED updates a running mean and co-moment, and MERGE combines disjoint groups. CPU `add_block` and CUDA `add_voxel` implement the same weights in float arithmetic. `maps` divides by K−1. | IID output draws with finite second moments, K>1, and disjoint independent sample groups for statistical interpretation; exact merge identity itself only needs valid counts. A random state that is reset inside the program or correlated across replicas must be accounted for. Existing: `test_sums_of_draws_however_they_are_split`, `test_a_run_that_fails_is_said`, `test_dictionary_switching_moments.py::test_dictionary_switching_moments`. A Gaussian relative-SD error is not valid for arbitrary output laws (#385). |

## Solver sensitivities

| Exact theorem(s) | Actual execution path | Necessary distinction |
| --- | --- | --- |
| `Sensitivities.tangent_equation`, `tangent_solve`, `adjoint_solve`, `symmetric_solve` | `_solvers.py::cg` constructs the residual derivative at the returned x; `_autograd.py::Solution` applies a solve in forward and backward modes. `fista` and `admm` use the proximal solution contract, whose callbacks are stored in `ProximalSolution`. | The solution derivative assumes the relevant nonsingular derivative system and sufficient convergence of primal and derivative solves. It is not the derivative of a truncated sequence of iterations. See `test_cg_against_its_closed_form`, `test_a_solver_that_stops_early_is_told_from_noise_that_is_too_large`, and the independent separable complex-L1 reference in `test_fixed_point_reference.py`. |
| `Sensitivities.fixed_point_equation`, `residual_bound`; `FixedPointError.residual_bound`, `residual_error`, `iteration_bound`, `after_step_error` | `ProximalSolution`, native solver and fixed-point tangent/adjoint callbacks; `covariance` consumes the chosen derivative rather than rederiving its equations. | Residual bounds require the explicit inverse-norm or contraction hypotheses. No unconditional solver-convergence certificate exists; numerical residual and one-direction `_linearity` checks are diagnostics. Current finite-iteration and higher-order coverage must be stated separately. |
| `Sensitivities.without_curvature`, `regularized_covariance`, `tangent_equation` | `_model.py::_data_for`, `_GaussNewton.jvp/backward` and `_solve` propagate through a frozen linearized normal system; #373 adds the residual term for uncertain encodings and linear models in their unknowns. `_varpro.py::_Varpro._along` calls the native `varpro_along` pass. | For a nonlinear model the omitted curvature generally changes the estimator derivative even with converged fitting. Covariance of a regularized estimator is not its inverse Hessian. Existing: `test_gauss_newton_on_the_samples`, `test_noise_of_a_calibration_that_the_data_share`, `test_reconstruction_and_fit`. The mixed calibration reference d5871480 and #373 test a concrete linear-in-unknowns case, not universal nonlinear sensitivity. |

## Native boundary and unclosed proof obligations

The Python ctypes structures `_Draw` and `_Sums` mirror `Draw` and
`Sums` in `runtime/moments.h`. The dispatch is `_launch`, then
`mrlang_cpu_draws/moments` or `mrlang_cuda_draws/moments`. CPU draws call
`draw_place/back_place` from the common header; CPU moments use a separate
blocked implementation `add_block`; CUDA `k_draws/k_moments` use the common
header. Thus exact proofs of moment formulas are not a proof of either compiled
loop, their agreement, or that descriptors encode legal addresses.

- **Source identity and partition:** `key_of`, `philox`, `normal`,
  `draw_place` use seed, source number, draw number, absolute place and channel.
  `Noisy._drawn` and `Drawn.part/parts/values_made` preserve a draw as it is
  requested in slabs, including the factor's earlier channels. The same source
  object in one argument is reused at forks; different argument positions use
  different source IDs. Existing tests
  `test_a_draw_depends_on_nothing_else`, `test_a_draw_in_parts_is_the_draw`
  and `test_a_budget_makes_draws_a_coil_at_a_time` check examples.
  `SourcePartition.source`, `planes`, `channels` and `scale` give the
  positional and slab identities. `unpack` and `counter_injective` recover
  the draw and channel from the native counter word and lane. These results
  concern the generator inputs. Independence, normality and agreement of
  rounded transforms across devices remain separate statistical assumptions.
- **Shape, dtype and memory.** Both entry points check the shared
  `runtime/moments.h` descriptors before signed products or offset
  arithmetic. `SourcePartition.extent`, `at_bounded`, `scale_bounded`,
  `sigma_bounded` and `view_bounded` cover declared float offsets.
  `grid` covers the one-dimensional CUDA grid capped at `2^31-1` blocks
  of 256 threads. Empty draws return without a launch. CPU checks the
  pair indices directly. CUDA relies on the table checked by `_Moments`
  before device transfer. The raw ABI still assumes valid storage and
  an unchanged table. No pointer extent is inferred from a raw address.
  The caller orders producers before the consumer. CUDA dispatch records
  the consuming stream on all borrowed tensors for allocator retirement.
  Host tracing checks the pointer set. Physical reuse needs the CUDA test.
- **Reduction:** prove or test the CPU blocked path and CUDA per-voxel path
  against independent direct sums, not only against each other; include
  complex quadratures, single/multiple pair groups, empty partition merge,
  noncontiguous views, large offsets, NaN and extreme scales, with arithmetic
  rounding considered separately. No proof of a fused final-store implementation
  here; the current explicit native accumulation is the baseline.
- **Derivative and validity:** `_again`, `_kept`, `_linearity`, `_failed`
  are runtime diagnostics, not theorems. At this base #379 retains aliased
  finite-difference outputs and detects some mismatched derivative targets.
  Neither one-direction comparison nor random-mask admission proves the
  derivative globally correct. At the follow-up commit `_linearity` compares
  the odd central difference to the tangent: at a stationary point of an even
  nonlinear map it can return zero despite nonzero nonlinear output variance.
  The independent `verification/reference/check_linearity_even_terms.py`
  records this limitation; a separate even-displacement diagnostic and
  explicit replica recommendation remain pending. Nonfinite replicas are not silently dropped;
  the affected covariance is invalid. The discrete dictionary projection
  requires full replicas to capture atom switches. Explicit derivative
  semantics, support and failure policies stay separate from moment correctness.

## Other noise laws

The `Noisy.draw` override in [uncertainty](uncertainty.md#draws-and-sums)
provides the whole-source sampler boundary. The joint law, per-source
identity and reproducibility belong to the sampler. The runtime checks
the returned buffer and reuses a single sample across all branches.
`test_replica_law_survives_forks_and_chunks` enumerates both laws below
and their independent joint distribution.

For a concrete exact acceptance fixture, compare two centered scalar laws:
X = ±1 with probability 1/2 each; and X = 0 with probability 3/4,
±2 with probability 1/8 each. Both have variance 1. For the shared-source
program returning (X², 2 X²), the first law has zero output covariance;
the second gives covariance block [[3,6],[6,12]]. The means are (1,2) in
both. For a linear output X the variances agree. This separates the actual
replica law from the covariance-probe law, and shared-source reuse from
independently resampling the second branch. A draw keyed by source/draw
must remain one draw when read twice or in two slabs. A sampler unable to
honor indexed draws should use an explicitly whole-source path with a
documented memory cost, not silently resample. For nonlinear laws do not
offer a Gaussian SD-error guarantee; see bd8b3560 and #385.

No full native build or GPU used for this audit. The theorem names and
corresponding paths/test identifiers were checked on the pinned main.
This document covers the initial theorem-to-function table requested in
#230; it leaves the actual compiler/native proof correspondence, statistical
extension, fused execution, source ranges, and memory safety gates open.

## Executable correspondence for #173 and #230

From the checkout with Lean 4.19 on PATH, a C++17 compiler and OpenMP:

    python verification/diagnostics/check_moments_abi.py --lean

The check compares 66 actual ABI layout fields and constants, 138 native
guard, counter and centred-law witnesses against Lean, and 651,844 native
CPU entries against direct reference sums under UBSan. No extreme metadata
is dereferenced. The law comparison checks the float result against an
integer within `1e-5` before comparing that integer with `SourcePartition.cross`.
`shared` and `nonlinear_laws` establish the exact shared-source calculation.
These checks do not prove compiler correctness or general rounding bounds.

The grouped `PRODUCTS` descriptor extends the original ABI only at the
new `probe_group` entry. It adds a per-output stride for each successive
lane. The check compares all groups of four against scalar updates with
different row padding and voxel strides. The host rejects invalid widths,
mismatched counts and stride overflow before dereferencing any input.
`Propagation.probes` covers the ordered fold when each direction is
independent. On the device each voxel keeps one owner across all lanes.

After rebuilding the CPU and CUDA modules, run these checks with both the call and moments libraries installed.

    python -m pytest -q src/tests/test_cpu_moment_reference.py src/tests/test_uncertainty_plan.py
    python -m pytest -q src/tests/test_uncertainty.py -k 'replica_law or draw_in_parts'

On CUDA require identical repeated samples on the same device, exact
variance 2 and grouped second moment 4 for the two-stream fixture, and
the per-test tolerances for finite moment, calibration and partition
comparisons. A skipped physical
stream test gives no evidence about asynchronous allocator reuse.
