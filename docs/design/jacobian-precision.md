# Planning a voxelwise Jacobian at a fixed point

Use `mr.plan_jacobian` when a nonlinear fit needs many products at one
fixed iterate. For example, eight echoes at 64 × 64 give a complex matrix
per voxel with columns for R2, field and water amplitude.

```python
import mrlang as mr
import torch

model = mr.MultiEcho(torch.linspace(0.005, 0.04, 8), (64, 64))
x = model.initial(R2=25, field=4, water=1 + 0.3j)
plan = mr.plan_jacobian(model, x, max_error=0.01)
print(plan.matrix.weights, plan.error_bound, plan.normal_error_bound)

g = torch.Generator().manual_seed(840)
dx = torch.randn(x.shape, dtype=x.dtype, generator=g)
dy = torch.randn(model.oshape, dtype=x.dtype, generator=g)
tangent = plan.jvp(dx)
gradient = plan.vjp(dy)
gauss_newton = plan.normal(dx)
```

The plan snapshots the coefficients returned by `model.linearize(x)`.
A new point or changes to the acquisition require a new plan. The
nonlinear signal, objective and existing solver choices stay unchanged.
The products are first derivatives at this point. The normal applies
the planned derivative followed by its real adjoint, without the
residual-dependent curvature term of a nonlinear least-squares Hessian.
There is no differentiation through planning or replay.

## Which derivatives qualify

The derivative must be a direct axis-zero complex64 `Mix` after an
unscaled `RealPart` on leading channels. Examples include `LookLocker`
and `MultiEcho` without field smoothing. Extra encoding factors, trainable
models and tracked points or probes are rejected. Use nonempty complex64
CPU tensors throughout. A model's own approximation in its linearization
is outside the error estimate.

Write the matrix as A + iB, and let P drop the imaginary components
of the real parameters. The [operator precision planner](operator-precision.md)
selects storage for the real matrix formed by stacking A above B. Both
generated CPU matrix passes share this storage. The forward pass applies
the stack to P dx, then combines the two halves as a + ib. The reverse
pass applies its transpose to the stack of dy and −i dy, then projects
with P. This is the adjoint under Re ⟨x, y⟩. Projection and stacking use
PyTorch. `plan.matrix.mlir()` describes the inner matrix product only.

At each voxel, the squared Frobenius norm of the complex matrix equals
the sum of the squared Frobenius norms of its two parts. The same holds
for coefficient differences. Since P is a contraction, the planner's
maximum block perturbation d bounds the absolute induced error of both
products. `max_error` limits d per unit input norm. The default zero
requires exact coefficient conversion. With a the largest original
complex block Frobenius norm, the normal error is bounded separately by
d(2a + d). These numerical bounds exclude execution roundoff.

## Storage and workspace

`max_bytes` covers the one retained coefficient allocation and the largest
reported workspace across all three products. For x and y bytes in map
and signal space, forward execution uses x + 2y bytes plus generated
scratch. The projected input is released before combining the output.
During a normal product the adjoint keeps the intermediate signal and
its stacked copy, using 3y bytes plus generated scratch. External input
and output, setup including the original linearization, allocator costs
and library overhead are separate.

On the example CPU run, BF16 reduced retained coefficient bytes from
786,432 to 393,216. Both plans reported 786,432 bytes of workspace.
The first-order bound was 0.002656 rounded up, and the normal bound
was 0.009350 rounded up. Against the zero-budget plan, measured output
differences divided by input norm were 0.001525 for JVP, 0.000929 for
VJP and 0.000551 for the normal. The extra staging can dominate small
problems. This example measures storage and accuracy only.
