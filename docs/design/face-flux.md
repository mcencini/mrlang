# Masked face diffusion on CPU (#287)

The private helper `mrlang._face_flux.face_diffusion` composes the CPU stencil
forward difference and its adjoint with PyTorch pointwise operations. For
example, on a two-dimensional grid with a periodic second axis,

```python
out = face_diffusion(x, weights, axes=(1, 0), spacing=(dy, dx),
                     boundary=("closed", "periodic"), active=mask)
```

Channel zero owns the forward horizontal faces, channel one the vertical
faces. Spacing and boundary follow grid order. The real weights can have
shape `(2,)` or `(2, *x.shape)`. A missing endpoint or an inactive voxel
closes an incident face in both directions. Two points on a periodic axis
still have two distinct faces. The mask is fixed, so an enabled face with
zero weight still contributes a weight derivative.

With masked forward difference D the result is Dᴴ(w Dx), positive
semidefinite for nonnegative weights. Setting `cubic=True` adds
Dᴴ(|Dx|² Dx) with the magnitude taken per face. Each flux contributes
opposite signs at its endpoints, conserving the sum on each connected
component. For complex fields the cubic derivative is real-linear.

`src/tests/test_face_flux.py` compares a two-sided gather with the
composition and checks derivatives in the field, weights and spacing.
This path materializes masks and face fields and makes no fusion or
performance claim.

## Two forward derivatives

For the bilinear stencil B(x, w) and fixed directions (u, a) and (v, b),
the mixed directional derivative is B(u, b) + B(v, a). A second
`torch.func.jvp` previously returned zero for this product because
saving the inner primals in the custom JVP lost the outer tangent.
The CPU frontend now separates the inner primal and tangent before
calling the generated stencil at two active JVP levels. The same
product rule applies to the complex adjoint with real directions in
complex coordinates. Three nested JVPs raise explicitly. A single
JVP over reverse mode remains available for Hessian products.

This matters even for fixed face weights. Varying spacing changes
both the forward and adjoint difference coefficients. In
`test_face_flux.py` a pair of nested JVPs jointly perturbs the
complex field, weights and spacing of a masked cubic problem and
checks the result against a separate two-sided gather. The check
uses the prescribed discrete boundary rules and a fixed mask.

## Differentiating directional curvature

Two JVPs can be combined with one `torch.func.grad` if a JVP is the
innermost transform at the stencil. For a real loss L, let Dᵥ denote a
JVP in a fixed direction v. The two supported orders are ∇(Dᵥ Dᵤ L)
and Dᵥ ∇(Dᵤ L). Both compute a third derivative contracted against u
and v for smooth L. The test compares them with three reverse passes
through an independent gather for the squared norm of the masked cubic
flux, including the field, spatial weights and grid spacing.

Dᵥ Dᵤ (∇L) still raises. With the reverse transform innermost, the
custom function cannot read the inner dual, and an unguarded call can
return a spurious zero. Combining two JVPs with multiple active reverse
transforms also raises. These checks use the PyTorch transform stack.

## Masked linear equilibrium

The private `_face_flux.face_equilibrium` solves
`(D.H W D + shift I) u = where(active, load, 0)` by matrix-free CPU CG.
The mask stays fixed. Zeroing all incident face conductivities decouples
inactive sites. Keeping the positive shift there gives a unique zero
response. Disabled data may contain NaNs. Enabled face conductivities
must be finite and nonnegative. An enabled face at zero conductivity
can still have a nonzero derivative with respect to its conductivity.

This linear solve accepts a complex64 load, float32 conductivities
and a positive normal-range scalar float32 tensor shift. Spacing can
also be trainable. The same implicit rule as elastic equilibrium
checks convergence for the primal and derivative solves. Supply a
positive iteration cap and a relative tolerance in [32 float32 eps, 1).
One forward differentiation level is supported. The cubic action
above requires a separate nonlinear solver.

`test_face_equilibrium.py` compares the solution, gradients and joint
Hessian-vector product with a complex128 dense solve built by applying
an independent gather to basis vectors. It covers shared and spatial
weights, a mixed periodic and closed boundary, and inactive sites.

### Prescribed grid values

For Dirichlet data, pass `prescribed` (a boolean subset of `active`) and
`values` (a complex64 field matching the load). These are grid-site
constraints, with no extrapolation to ghost points. An inactive site
closes its incident faces. A prescribed site stays connected, so its
value can drive a flux into adjacent free sites. Only values on prescribed
sites and loads on free sites are used. Both masks are fixed.

Let K = Dᴴ W D, P project onto free sites, and d contain the prescribed
values with zeros elsewhere. The solver returns d + Pz where

    (P K P + shift I) z = P (load − K d).

Both projections preserve symmetry and the shift keeps the full system
positive definite. The right side needs no shift correction because
P d = 0. The relative residual check applies to this lifted system.
Derivatives include the dependence of K d on conductivity, spacing and
data, and the direct dependence on d in the returned field.

The CPU test independently assembles the free rows, eliminates prescribed
columns and compares a complex128 dense solve and joint first and second
derivatives. It also checks a fully prescribed domain and rejects
prescribed sites outside the active mask.

## Masked Poisson and harmonic background removal

The private CPU `dirichlet_poisson` solves the **unshifted** equation
`D.H W D u = load` on a real grid. Every axis participates in array order.
A fixed Boolean mask defines the domain. Fix active sites with a missing
axial neighbour to the given values, including sites next to a hole or
the edge of the array. Return zero outside. Thin components may consist
entirely of prescribed sites. Enabled conductivities and their scaled
values `w/h²` must be positive, finite and in the normal range.

Each free site has a path to prescribed data by following any one axis
until the first missing neighbour. Zero quadratic energy forces equality
along every edge of this path, hence a free correction with zero boundary
and zero energy vanishes. The implicit CG operator is therefore

    P K P + (I − P),   K = D.H W D.

Identity rows keep the eliminated coordinates nonsingular. No diagonal
penalty enters the free equations. The private CG rule accepts an absent
shift here. Public transformed CG still requires a positive shift.
The primal, tangent and adjoint each check their residual. As usual,
positive definiteness alone gives no accuracy guarantee at high contrast.

For the harmonic boundary model used in
[background field removal](https://doi.org/10.1002/nbm.3064), extend
the measured boundary field into the mask and subtract it.

```python
background = dirichlet_poisson(
    torch.zeros_like(field), field.new_ones(field.ndim),
    spacing=voxel_size, active=mask, values=field, iters=140, tol=1e-11,
)
local = torch.where(mask, field - background, 0)
```

This FP64 example assumes the local signal vanishes at the prescribed
sites. Any local field there is also extended and subtracted. This
demonstrates the discrete boundary problem on synthetic data. Clinical
accuracy and the performance of a full background removal pipeline
remain open.

`src/tests/test_dirichlet_poisson.py` separates three CPU checks.

* A two-sided dense FP64 gather on a perforated grid with spatially
  varying conductivities agreed within 2.3e−16 maximum absolute error
  for the solution and 1.5e−14 for gradients and Hessian products in
  load, boundary field, weights and spacing.
* An 11³ grid with unequal voxel sizes, spherical mask, harmonic
  quadratic background and compact local signal gave maximum absolute
  local-field error 4.9e−11.
* For the continuum harmonic polynomial x⁴ − 6x²y² + y⁴ on [−1, 1]²,
  maximum errors were 0.07278, 0.01836 and 0.004601 on 9², 17² and 33²
  grids. The near fourfold reduction per refinement checks second-order
  spatial discretization separately from solving the discrete system.
