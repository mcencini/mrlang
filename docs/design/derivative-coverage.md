# Which derivative does a program compute? (#294 M0)

The initial audit covered 1a9283a3. The CPU solver update below covers
372b903f and the public mechanics interface. A derivative belongs to a particular program,
argument set and execution path. A first derivative in both modes does not
establish a mixed second derivative. A compiled primal does not imply a
compiled backward pass.

## Semantics at the program boundary

Treat each complex tensor as two real arrays. Pair tangents and cotangents
with the real part of the sum of conjugate products. A VJP is the transpose
for this pairing, including projection onto real parameter spaces. Thus a
real-linear image map can have a VJP without being complex differentiable.
For a vector output fix the cotangent before asking for the Hessian of its
real pairing. If the cotangent also varies, include that derivative.

Use the operator's declared input and output axes. A leading batch accepted
by a solve indexes independent systems. A shared coil map, basis, scalar
shift or repeated tensor argument has **one** perturbation and collects
cotangents from every use. A mapped axis of independent experiments differs
from an image or coil reduction axis. A batched derivative must preserve
this distinction. For a changing operator, differentiating just its image
argument loses the weight term. For example, the tangent of Aᴴb includes
both Aᴴ db and (dA)ᴴ b. Both occurrences of A also contribute to d(AᴴA).

Fix all other inputs, including state, numerical policy, random numbers
and discrete geometry, for one pathwise product. A changed initial iterate
is an input to a finite recurrence. A converged unique root is independent
of a warm start when that start stays in the same basin. Recompute from the
same checkpoint with the same weights and stochastic choices. Mutation
between forward and replay invalidates the derivative unless the original
values were saved. A cached plan, a timing decision and a memory limit are
execution choices, outside the differentiated function.

## Transform inventory

| Entry and arguments | Supported path and evidence | Boundary |
|---|---|---|
| Linear application and adjoint | Ordinary reverse and forward products. Recorded factor operations preserve parameter dependence on eligible paths. See `_autograd.py`, `test_derivatives.py` and `test_cg_weights.py`. | A fixed adjoint gives the image VJP only. Check learned parameters independently. A specialized field-map backward can stop at first order. |
| Nonlinear model | `F.linearize(x)` supplies J, J.H and J.N at a point. `_nlop.py` composes those products. Recorded evaluation can carry derivatives of model parameters. | A saved linearization freezes its point. J.N omits model curvature. A user JVP/VJP pair alone gives no rule for differentiating J. |
| Smooth voxel equations | [SignalModel.second_order(x, d)](signal-equations.md#mixed-second-products-on-cpu) compiles mixed products and their real adjoints. Combine with J.H and J to include residual curvature in a least-squares Hessian. | Fixed detached float32 CPU arguments and supported scalar operations. Custom derivatives require an explicit tangent equation. No derivative through construction. |
| Multi-echo acquisition and fit | [Echo curvature](echo-curvature.md) checks joint tissue, differentiable echo times, maps and shift through masked SENSE, two CG targets and a log-amplitude fit. | Direct unsmoothed CPU MultiEcho and InversionMultiEcho record differentiable maps even with fixed times (`test_echo_higher.py`). This does not cover field smoothing or the log fit at zero amplitude. |
| Local operators | Internal CPU `_stencil.py` handles field and weight products, adjoints, mixed reverse products and up to two nested JVPs. See `test_stencil.py`. | With two JVPs and a reverse transform, one reverse pass and an innermost JVP are required. Deeper forward nesting is diagnosed. Offsets and boundary flags are fixed. |
| Mechanics | `test_finite_strain.py` checks material and displacement curvature. `test_elastic_steps.py` checks finite steps and `test_elastic_equilibrium.py` checks equilibrium sensitivities. | Discretization, prescribed components and mask membership are fixed. A material singularity or a rigid null mode needs a separate domain or gauge argument. |
| Converged shifted CG | `_autograd.py` implements ShiftedSolution and WeightedSolution. For a positive scalar shift, fixed linear normals admit mixed RHS and shift products. Supported recorded complex products also include trainable Multiply, Diagonal, Coils, Matrices and Mix, sums and blocks. | A packed Hermitian diagonal must be real. Callable, unshifted and unsupported learned normals do not inherit this guarantee. Implicit sensitivities require primal and auxiliary convergence. Start and preconditioner have no solution derivative. |
| Transformed CG | `_func_cg.py` and `test_func_cg.py` cover CPU float32/complex64 grad, JVP, mapped RHS and shifts, and shared-weight curvature. Transformed solves check relative residuals against the larger of tolerance and 32 single-precision epsilons. | Default start and device, fixed linear preconditioner. Mapping unrelated operators or learning the preconditioner is outside this contract. |
| Finite CG and PCG | `cg_steps` records complex64 CPU recurrences, including starting state and eligible preconditioner weights. `test_cg_steps.py` checks mixed products and reverse checkpointing. | Exactly the requested count. Zero residual before a step, nonpositive curvature or nonfinite arithmetic can invalidate it. Checkpointing rejects forward AD. |
| Direct and iterative least squares | [Implicit data derivatives](least-squares.md#implicit-derivatives-in-the-acquisition-data-290-294) use the fixed damped encoding and its adjoint. Repeated reverse through a nonlinear loss is possible. | Positive damping, supported fixed encoding and convergence in both orientations. No derivative of the discrete solver choice. This path does not differentiate the iteration history or unrestricted encoding parameters. |
| FISTA, ADMM, fixed points and unrolling | `_solvers.py`, `_fixed_point.py` and `test_step_gradients.py` implement selected first-order solution or step products. Recorded unrolling differentiates the steps it actually records. `test_proximal_curvature.py` checks mixed products through three group L1 FISTA steps with and without checkpointing, including zero groups at positive thresholds. The recorded norm uses a masked copy to avoid singular curvature. Exact threshold ties are excluded. | A fixed-point sensitivity solves a linearized equation. A finite unroll has a different derivative. Native tape steps and proximal solution callbacks below bar general double reverse. |
| Gauss–Newton and variable projection | `_model.py` and `_varpro.py` provide first-order fit sensitivities. Variable projection eliminates a linear amplitude per voxel. | The Gauss–Newton approximation omits residual-weighted model curvature. Neither route supplies general exact root Hessians or derivatives of all finite damping decisions. |
| Signal dynamics | EPG, settled trains and sampled pulses differentiate the prescribed events, reported tissue variables and supported pulse controls. See [discrete dynamics](discrete-dynamics-reference.md) and `test_discrete_dynamics_reference.py`. | Event order, pulse splitting, dwell convention and checkpoint state belong to the target. Adaptive event roots and general nested derivatives of those kernels are open. |
| Uncertainty | `uncertainty.py` propagates a common noise source through all its uses. [Uncertainty](uncertainty.md) and `test_uncertainty.py` cover shared calibration and probes. | J C Jᵀ is exact for an affine real-coordinate map, otherwise a local approximation. Differentiating it requires dJ and, where applicable, dC. Replica statistics and pathwise derivatives are distinct. |

## CPU solver and fit choices

Native forward AD here means `torch.autograd.forward_ad` with dual tensors.
`torch.func` transforms use separate rules. A check for one mechanism
does not establish the other. The entries concern supported real or
complex floating inputs with fixed discrete choices.

| Entry | Differentiation target and evidence | Mode limits and remaining gaps |
|---|---|---|
| `cg` and `cg_steps` | On supported positive-shift systems `cg` differentiates a converged local linear solve. `cg_steps` differentiates the exact iteration count including the start. | Transformed CG supports selected `torch.func` products with shared operator weights. Finite-step checkpointing requires reverse mode. See the separate CG rows above. |
| [`solve(..., implicit=True)`](least-squares.md#planning-the-gradient) | Original damped least-squares minimizer. Data and supported full-precision encoding parameters include coil maps, sampling weights, dense Mix and eligible non-Cartesian points. Response solves carry mixed derivatives. | Native forward and reverse, no `torch.func`. Damping and discrete solver selection stay fixed. A selected factor precision or preconditioner can preclude an implicit solve. |
| [`gmres(..., implicit=True)`](square-mri-solvers.md#converged-right-hand-side-derivatives) | Converged square CPU solution in the data and [trainable gains and mixing](square-mri-solvers.md#trainable-gains-and-mixing). Joint forward, reverse and mixed Hessian products. | Fixed unitary FFTs, finite nonzero diagonals and full-rank square Mix blocks. All solves must converge. Excludes finite iteration traces, singular masks and trainable sampling. |
| [`adaptive_cg(..., implicit=True)`](adaptive-cg.md#implicit-differentiation) | Original damped Cartesian SENSE equation in maps and data. Recursive checked responses support mixed products. | Native forward and reverse, no `torch.func`. Fixed sampling and damping. No derivative of BF16 rounding, correction policy or stopping. The image bound does not certify derivatives. |
| [`gauss_newton_steps` for echo models](gauss-newton-steps.md) | Finite full updates and finite CG recurrences, including changes in the Jacobian and prior. | Native forward and reverse and selected `torch.func` mixed products without checkpointing. Use ordinary autograd reverse mode with checkpoints. |
| [`gauss_newton_steps` for SignalModel](gauss-newton-steps.md#finite-and-stationary-responses-with-non-cartesian-sense) | Finite full updates and finite CG with a smooth automatic equation, unencoded or with trainable non-Cartesian SENSE. Both mixed reverse orders and inner checkpoint replay. | CPU reverse mode only. No custom Jacobian rules, outer forward AD or `torch.func`. |
| [`SignalModel.stationary_jvp` and `stationary_vjp`](signal-equations.md#stationary-fit-sensitivity) | Local response to changes in data, prior and penalty with the full residual Hessian for smooth voxel equations. Supports fixed acquisitions and [joint changes to Cartesian coil maps and real weights](signal-equations.md#stationary-fits-with-trainable-sampling-weights), including [real and complex temporal bases](signal-equations.md#stationary-fits-with-a-trainable-temporal-basis). [Non-Cartesian SENSE](signal-equations.md#stationary-fits-with-a-trainable-trajectory) allows joint changes to trajectories, maps, [sample weights and temporal bases](signal-equations.md#stationary-fits-with-non-cartesian-weights-and-bases). | Explicit first products only. Requires detached CPU inputs, automatic tangent lowering and positive diagonal dominance. |
| [`implicit_echo_fit`](implicit-echo.md) | Checked stationary local branch with residual curvature. Includes mixed derivatives in data, prior, penalty and eligible acquisition parameters. | Native duals and reverse products, no `torch.func`. Requires a detached candidate. Encoded fits require full or fixed regular sampling with at most four aliases. |
| [`SignalModel.stationary_mixed`](signal-equations.md#mixed-second-responses-at-a-stationary-fit) | Mixed second response along two joint directions with the full residual Hessian and third derivative contraction. | Explicit detached CPU product. Requires a smooth equation with a supported third derivative and three checked solves. |
| [`plan_jacobian`](jacobian-precision.md) | Fixed-point snapshot for explicit JVP, real-adjoint VJP and Gauss–Newton products. | No AD through planning or replay. Rounding bounds exclude execution roundoff. No residual curvature in the normal product. |
| [`elastic_equilibrium`](grid-finite-strain.md#derivative-coverage) | Stable local root for two finite-strain laws. Public tests cover reactions, twice reverse and both mixed orders. | Reverse and one `torch.func.jvp` level. No native duals or `vmap`. A branch change is outside the derivative. |

The two echo fitting APIs accept unsmoothed MultiEcho and
InversionMultiEcho, plus LookLocker and LookLockerT1 **without
interpolation**. The latter accept a real float32 basis. Their nominal
flip correction and scale are constants. Neither API establishes
derivatives of interpolation-node selection. The older `gauss_newton`
approximation still omits residual curvature. For reproducible checks
see `test_adaptive_grad.py`, `test_precision_solve.py`,
`test_looklocker_fits.py`, `test_implicit_echo.py`,
`test_jacobian_precision.py` and `test_elastic_equilibrium_api.py`.

## Guarded first-order implementations

These are direct subclasses of `_autograd.Once` in the Python frontend.
The guard connects a refused second derivative to live inputs even when
the first backward used an opaque kernel. Internal transposition of a
first-order rule is permitted. A different recorded implementation of the
same public operation may have broader support. The source inventory test
checks this table against direct inheritance. It cannot certify arbitrary
custom autograd functions, callbacks, external kernels or mathematical
smoothness.

| Module | Guarded classes | Responsibility |
|---|---|---|
| _autograd | Solution, ProximalSolution, _ByField | General linear, proximal and field-map sensitivities |
| _nlop | _Evaluate | Fixed nonlinear linearization |
| _model | _GaussNewton | Fitted solution |
| _varpro | _Varpro | Reduced fit |
| _fixed_point | _Implicit, _Sole | Equilibrium differentiation |
| _tape | _Step | Native solver step |
| _parts | InParts | Partitioned execution |
| _adjoint | _Signal, _Settled | Sequence signal and steady state |
| _trains | _Linked | Train parameter links |
| _train_design | _HeldTE | Constrained echo train |
| _pulse | _Play | Sampled pulse |
| design | _Pns | Peripheral nerve stimulation |
| _priors | _BlockTransformStep, _LowRankStep | Block transform and low-rank prior |
| _smooth | _Proximal | Smooth prior step |
| _similar | Shrunk | Similar patch shrinkage |
| _wcrr | _Along | Learned regularizer |
| _networks | _Attend, _GroupNormSilu | Attention and fused normalization |
| _denoiser | _Patched | Patched inference |

## Decisions at nonsmooth points

* A fixed sample mask or atom label has no tangent. On a strict winning
  branch, differentiate its continuous projection with that label fixed.
  `Dictionary.match` is a no-grad lookup. Its zero-input convention
  returns label zero and scale zero. A tie-break does not select a
  classical derivative of a discontinuous label.
* Hold the active set fixed only inside a smooth region. Threshold
  crossings, zero norms, repeated singular values and changes of rank
  need separate analysis. A selected subgradient or one-sided convention
  must be named. It supplies no automatic Hessian at the boundary.
* For a smooth equation R(x,p) = 0, a locally unique branch with invertible
  Rₓ gives Rₓ dx = −Rₚ dp. A second product differentiates both sides,
  including Rₓ. For a least-squares residual r the Hessian contains
  JᵀJ **and** the sum of residual components times their Hessians in
  real coordinates. Small residual alone does not bound inverse error
  without conditioning information. At singularity require an explicit
  gauge or selection rule. A truncated solve cannot certify the root.
* For fixed random draws, use the same draw in primal, tangent, reverse
  and replay. Differentiating an expectation requires a valid exchange
  of differentiation and integration or another justified estimator.
  If a noise law changes, freezing a sample without differentiating its
  generating map can discard its parameter dependence.
* A smooth event time may vary within a fixed ordered schedule. A
  state-triggered event needs its own root-time sensitivity and reset
  Jacobian. Simultaneous events, grazing contacts, adaptive rejections,
  changing iteration counts and moving sample indices can change the
  program branch. Flag these boundaries or use an explicit fixed
  discretization. Never infer zero curvature from a missing rule.

## How to check the boundary

From a source checkout with the CPU libraries and compiler available,
run the following checks. The two compiler reference files evaluate
independent mathematical models. The runtime suites exercise actual
execution, including rejected paths.

```sh
python -m pytest compiler/test/test_derivative_inventory.py \
  compiler/test/test_implicit_second_order_reference.py \
  compiler/test/test_discrete_dynamics_reference.py
python -m pytest src/tests/test_{cg_steps,cg_weights,func_cg,stencil}.py \
  src/tests/test_{echo_curvature,echo_higher,least_squares_grad,fixed_point_reference}.py \
  src/tests/test_derivatives.py::test_a_second_derivative_that_does_not_exist_raises
```

Compare directional products against [implicit and finite references](implicit-second-order-contract.md)
with independent perturbations, and check JVP/VJP pairing separately.
A passing adjoint test can still miss a shared dependency on both sides.
Report the device, dtype, convergence checks, residual and perturbation
scale. Exact identities, finite-precision validation and implementation
coverage are three different claims.
