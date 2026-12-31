# Singular periodic gradient systems on CPU

For an image observed only through differences, each connected component
has an undetermined constant. `mr.PeriodicPoisson` requires the caller to
choose a representative. It accepts a periodic `mr.Gradient` and fixed
float32 or complex64 CPU data.

```python
import mrlang as mr
import torch

# Three independent complex images. Recover one prescribed mean per image.
G = mr.Gradient((3, 32, 48), axes=(1, 2), scales=(1.0, 0.75))
b = torch.zeros(G.ishape, dtype=torch.complex64)
b[:, 2, 1] = 1j
b[:, 5, 6] = -1j
means = torch.tensor([1, 2, -1j], dtype=b.dtype)
problem = mr.PeriodicPoisson(G, b, gauge="mean", mean=means)
decision = mr.solve(problem, accuracy=1e-5)
assert decision.result.nullity == 3
torch.testing.assert_close(decision.x.mean((1, 2)), means)
```

The default formulation solves **Gᴴ G x = b**. The data must have the
image shape. The solver rejects a nonzero constant component before the
FFT, even if a different component cancels it in the global sum. To
admit a known rounding defect explicitly, set `compatibility_rtol` on
the problem. Each component with n entries must satisfy

```text
sqrt(n) |mean(b)| ≤ compatibility_rtol ||b||
```

The default allowance is zero. When a double reduction could lose a
small incompatible component through cancellation, the check uses
`math.fsum` on the real and imaginary parts. An admitted constant defect
remains in the original residual. The final accuracy gate still applies.

For measured differences, request **minimize ||G x − y||²** instead.
Supply the stacked gradient shape. Gᴴ y belongs to the compatible range
in exact arithmetic, including for inconsistent observations. The data
residual can remain large at the minimizer.

```python
y = torch.randn(G.oshape, dtype=torch.complex64)
fit = mr.solve(mr.PeriodicPoisson(
    G, y, formulation="least_squares", gauge="minimum_norm"
))
print(fit.result.residual, fit.result.normal_residual)
```

## Masked components

Use a fixed Boolean observation mask M to include or exclude entire
slices. It must broadcast to the image shape and be constant along
every active difference axis. This gives Gᴴ M G for the system and
||M G x − y||² for the fit. Supply the original data. The fit reports
unobserved samples in the data residual even though they cannot affect
the fitted image.

```python
mask = torch.tensor([True, False, True])[:, None, None]
masked = mr.PeriodicPoisson(
    G, y, formulation="least_squares", gauge="minimum_norm", mask=mask
)
out = mr.solve(masked)
assert out.result.unobserved == 32 * 48
assert out.result.nullity == 2 + 32 * 48
assert torch.count_nonzero(out.x[1]) == 0
```

Every excluded pixel is its own null direction. A system must have a
zero source at **each** such pixel, even if a pair of sources sums to
zero. Minimum norm and zero mean select zero there. A prescribed mean
sets each excluded pixel to the target of its original slice. The
solver checks the mask again on each call and refuses partial slices.
Allowing holes within a slice would require a different connectivity
and range argument.

## Structural eligibility and checks

For each active axis j of length N, the periodic forward difference
contributes `4 s² sin²(π k / N)` to the Fourier eigenvalue at index k.
Repeated axes add contributions. Zero scales and singleton axes do
not connect voxels. All summands are nonnegative, so a zero eigenvalue
occurs exactly at simultaneous zero frequency on the active axes. Every
combination of remaining indices identifies one independent component.
If there are no active axes, each pixel is its own component.

`gauge="mean_zero"` and `gauge="minimum_norm"` both set these constant
modes to zero. This removes the orthogonal projection onto the whole
null space and gives the unique minimum Euclidean norm representative.
With `gauge="mean"`, supply a fixed scalar or a matching tensor with
the active axes removed. The target uses the input dtype. Changing
the mean preserves the exact fit, although rounding a large mean may
erase a small varying signal. For this reason the solver recomputes
differences in double precision on the **returned** image.

- For a system, `residual` and `normal_residual` both give ||Gᴴ G x − b||.
- For a fit, `residual` gives ||G x − y|| and `normal_residual` gives
  ||Gᴴ (G x − y)||.
- The normal residual must be at most `accuracy` times the initial
  normal residual on each component, including zero right-hand sides.
  The mean error must be at most `accuracy * max(1, abs(target))`.
- `compatibility_defect` reports the norm of the constant projection
  of the original normal right-hand side. `gauge_defect` gives the
  largest absolute mean error. `axes` and `nullity` describe the kernel along
  with the mask and `unobserved` pixel count.

Both automatic selection and `method="direct"` use the eligible
double-precision Fourier solve. Other methods, single precision,
preconditioning and differentiation are refused. No damping is added.
This path streams gradient channels and budgets twelve complex128
image equivalents for solver arrays, excluding inputs, library scratch
and allocator costs. An infeasible budget raises. This is a conservative
array model. Process memory measurement, general masks, other boundary
conditions, arbitrary null spaces and derivatives of a changing gauge
remain open.

## Reproduce the checks

Run `python -m pytest -q src/tests/test_periodic_poisson.py`. Independent
dense incidence matrices and double-precision pseudoinverses check
real and complex systems, rank-deficient gradient fits, missing and
repeated axes and prescribed means. For the masked 3 × 3 × 4 system
and fit, dense rank checks confirm the two retained constant modes
plus twelve independent excluded directions. A 96 × 128 manufactured complex
image with unequal axis scales gave 4.81e-8 relative image error and
4.63e-7 relative normal residual using the public gradient and adjoint.
The refusal tests cover incompatible components, cancellation, infeasible
pins and budgets, and loss of precision after adding a large mean.
