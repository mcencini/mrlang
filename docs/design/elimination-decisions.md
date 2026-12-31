# When can the solver eliminate an amplitude?

For #259.04 the deciding quantity is the **conditional normal on the
feasible amplitude directions**. Local linearity of the forward signal
alone says nothing about spatial coupling. Keep the existing explicit
`mr.varpro` path for separable image series. For encoded systems use the
full solve unless a reduction preserves the entire objective and its
domain. A local Schur inverse can still accelerate that full solve.

## Image-domain variable projection

In each voxel `mr.varpro` fits real parameters p and a free complex
amplitude a. For nonzero image data y the objective, up to scale, is

    ‖a s(p) − y‖² + lam ‖y‖² ‖p − p₀‖².

For fixed p and nonzero s, orthogonality of the residual to s gives
`a = (sᴴ y)/(sᴴ s)`. The penalty involves only p. Amplitude bounds, a
real-only amplitude, amplitude regularization or a shared amplitude
would change the conditional problem. At zero s the amplitude is
unidentifiable. At zero data the relative penalty supplies no
identification of p. Exclude such cases from uniqueness and derivative
claims. The numerical floors in the fit cannot establish invertibility.

The API requires a voxelwise `SignalModel` or `SequenceModel`. It checks
the compiled shapes or the signal and Jacobian layouts returned by the
model before native use. An encoded composition cannot be passed as a
voxelwise model. Callers still own the voxel-independence contract of
custom Python code and must supply images in the stated residual metric.
A preliminary reconstruction can give a useful initializer without
making a fit to those reconstructed images equivalent to fitting samples.

The regularized two-echo test uses `s = (1, p)`. Dividing by ‖y‖² gives
the reduced data loss `1 − |y₁ + p y₂|² / ((1+p²) ‖y‖²)`. Its subtracted
term is a unit-direction quadratic in angle `atan(p)` with a positive
semidefinite real matrix of trace one. Its first and second angular
derivatives have magnitudes at most one and two. Both derivatives of
`atan` through order two have magnitude at most one, so the data loss
has curvature bounded in magnitude by three. With `lam = 3` the total
curvature is positive and the minimum lies within one of p₀ by comparing
to the cost there. Bisection therefore gives an independent solution.

For the derivative test the data and prior both fit exactly. The true
joint Hessian of half the objective then equals the Gauss-Newton normal
for columns `[a ∂s/∂p, s, i s]` with the prior on p. We check positive
definiteness and compare native forward and reverse derivatives of
**both** outputs to that joint real solve. Away from this regime the
API uses a stabilized Gauss-Newton derivative at the fitted point.
Residual curvature and differentiation of a finite iteration trace
are outside this contract.

## Coupled fields and constraints

Write the augmented residual as `E z + A x − b`, including every
regularizer row and target. On the feasible coordinates, if
`G = Eᴴ E` is positive definite, set

    z₀ = solve(G, Eᴴ b)      T = solve(G, Eᴴ A)
    z(x) = z₀ − T x         H = Aᴴ (A − E T)
    h = Aᴴ (b − E z₀).

The conditional residual is orthogonal to E, hence its squared norm is
`xᴴ H x − 2 Re(xᴴ h) + ‖b − E z₀‖²`. A unique retained solution also
requires H positive definite. Positive damping on **all** coordinates
suffices for both conditions. Only use damping supplied by the problem.
At fixed design the recovered amplitude differential is
`dz = solve(G, Eᴴ db) − T dx`. Dropping it loses sensitivities even
though the envelope identity simplifies the reduced value derivative.

* **Masked Fourier samples.** A synthetic two-field image loses a common
  frequency across all three contrasts. The four amplitude columns have
  rank three. With declared damping the conditional normal is invertible
  and spatially coupled. A local field inverse applied once has more than
  10% relative solution error. `mr.solve(..., method="cg", precond="schur")`
  recovers both fields against an independent augmented SVD and dense
  Schur elimination. The test also checks the reduced cost off optimum.
  Implicit Schur preconditioning is refused. Unscaled implicit CG agrees
  with the recovered-variable derivative above.
* **Affine coupling.** For a prescribed difference between amplitudes,
  write the full vector as `u = o(c) + N v`, using an orthonormal basis
  of the constraint null space and a perpendicular offset. Every feasible
  vector has exactly one such representation. Shift every target by its
  row applied to the offset, including a penalty coupling fields.
  Damping becomes `d² (‖o‖² + ‖v‖²)`. A direct `Mix` solve followed by
  reconstruction matches a full constrained KKT system, including
  gradients in the targets and the prescribed difference. A nonorthogonal
  basis or offset would require transforming the damping rows too.

The dense calculations in
[`test_elimination_decisions.py`](../../src/tests/test_elimination_decisions.py)
are CPU references. Existing production primitives suffice for these
cases. No general constrained optimizer, automatic rank truncation or
global dense Schur materialization is enabled. Rank changes, new gauges,
nonlinear constraints and trainable changes to a reduction each require
a separate derivative and stability argument. See also
[problem selection](opt-in-problem-selection.md) and
[field splitting](field-split.md).
