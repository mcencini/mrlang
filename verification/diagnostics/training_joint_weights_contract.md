# Joint-weight mask legality for quadratic training reuse (#283)

Independent finite reference, complementing the diagonal-weight reference
in checkpoint `b3987fc7`. No compiler pass, production algorithm, user
objective, weighting choice, mask generator, optimizer or precision change.
The training compiler work still follows the stabilized #151 architecture.
This is a pre-implementation restriction for #257/#283/#289, not evidence
of end-to-end training performance or package-level implementation.

For a fixed declared Hermitian weight W, split raw residual rows into
disjoint T and V. With r_T and r_V, the objective

    L(r) = Re(rᴴ W r)/2

equals the sum of the two objectives with W_TT and W_VV **plus**
Re(r_Tᴴ W_TV r_V). For the image gradient, the omitted contribution is
A_Tᴴ W_TV r_V + A_Vᴴ W_VT r_T. For arbitrary complex residuals the cross
term vanishes universally if and only if W_TV=0: select one pair of
coordinate basis vectors and choose the residual phase to make a nonzero
cross entry have a nonzero real contribution. A block-diagonal restriction
relative to the masks is sufficient; weights within either block need not
be diagonal. Other structure-specific conditions require their own guard.
This is an exact algebraic observation, not a floating-point bound.

A specified training objective on raw rows T may be evaluated with its
declared fixed W_T. Unchanged training rows and unchanged W_T suffice for
noninterference with held-out residuals. Selecting rows after dense
whitening is generally different, because the transformed training rows
may depend on held-out raw data. The solver must keep the actual mask
and weighting order and never introduce the second path as a transparent
substitution for the first.

If W denotes an inverse joint covariance, the principal block W_TT is
not in general the inverse of the marginal covariance on T. For positive
definite W, the latter is W_TT - W_TV W_VV⁻¹ W_VT. Conditional versus
marginal modeling and any allowed shared calibration are user/protocol
choices, not compiler policies. The noninterference test is conditional
on fixed weights and encoding restricted to T; it does not certify
preprocessing or a covariance model fitted to held-out data.

## Reproduction

```sh
python verification/diagnostics/check_training_joint_weights.py
```

Standalone NumPy, 128 fixed-seed complex128 random cases with Hermitian
positive-definite weights and permuted disjoint sample sets checked
against direct residuals. Covers the cross value and gradient terms,
block-separated normal statistics, training-only raw-row perturbation
and the inverse/marginal covariance identity; one deterministic two-row
witness shows why full whitening then masking can incorporate held-out
values. In that case the raw training loss remains 0.5 while the full
whitening then first-row loss changes from 0.75 to approximately 0.10048
when only the other row changes.
No tolerances changed in existing code; two unittest groups passed.
No current native solver, PyTorch AD, A40, actual dataset/SSDU protocol,
cost-model or hardware result is implied.
