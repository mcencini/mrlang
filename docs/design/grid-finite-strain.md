# Finite strain on a CPU grid (#287)

## Public CPU equilibrium

`mr.elastic_equilibrium` solves for displacement on a fixed grid. Use a
[prebuilt CPU stencil bundle](local-sparse-contract.md#prebuilt-cpu-stencil-bundles)
or a source build with the CPU libraries, a built `mrlang-opt`, LLVM 18
and `MRLANG_JIT=1`. The call does not turn on the
compiler or change the grid, material or requested accuracy. Disable CPU
autocast during the solve and differentiation.

This two-node bar fixes its first endpoint. Its second node carries the
applied load. Both the support force and the displacement contribute to
a scalar loss.

```python
import torch
import mrlang as mr

load = torch.tensor([[0.0, 0.1]], dtype=torch.float64, requires_grad=True)
options = dict(
    axes=(0,), spacing=(1.0,), boundary=("clamp",), scheme="forward",
    shift=load.new_tensor(3.0), iters=6, cg_iters=10, tol=1e-10,
    prescribed=torch.tensor([[True, False]]),
    values=torch.zeros_like(load), return_reaction=True,
)
u, reaction = mr.elastic_equilibrium(
    load, material="neo_hookean", lam=load.new_tensor(1.0),
    mu=load.new_tensor(0.5), **options,
)
loss = u.square().sum() + reaction.square().sum()
(g,) = torch.autograd.grad(loss, load, create_graph=True)
(hv,) = torch.autograd.grad(g, load, torch.ones_like(load))

# The same load and supports with a St Venant–Kirchhoff material
v, support = mr.elastic_equilibrium(
    load, material="stvk", stiffness=load.new_tensor([1.5]), **options,
)
```

- Use one real float32 or float64 CPU load of shape `(d, *grid)`.
  The d displacement components follow the order of `axes`, numbered
  within the grid. Give one positive spacing and one boundary choice
  (`"zero"`, `"periodic"` or `"clamp"`) per grid axis. Choose a forward,
  backward or central difference. Boundary extension controls the stencil.
  Prescribed values fix individual displacement components separately.
- For `"neo_hookean"` supply nonnegative scalar or grid-shaped tensors
  `lam` and `mu`. For `"stvk"` supply the upper triangle of the stiffness
  matrix in row order, with positive strictly dominant diagonal. For
  n = d(d+1)/2 strain channels the shape is `(n*(n+1)//2,)` or that
  shape followed by the grid. In 2D the strain channels are
  (E₁₁, E₂₂, √2 E₁₂) and stiffness order is (11, 12, 13, 22, 23, 33).
  Only StVK accepts stress-free `eigenstrain` of shape `(n, *grid)`.
- All real tensors match the load precision. Supply a positive scalar
  tensor `shift`. Each free equation includes `shift * u`. Optional
  `springs=(rate, anchor)` add `rate * (u - anchor)` to its left side.
  Both fields match the load shape. Rates are nonnegative.
- With a Boolean `prescribed` mask and `values` of the load shape,
  `return_reaction=True` returns the force of the support on the body,
  zero on free components. Otherwise the result is displacement alone.
- `iters` and `cg_iters` cap full Newton steps and inner CG iterations.
  The relative tolerance `tol` lies in [32 machine epsilons, 1).
  Failure of the stability or convergence checks raises, including for
  auxiliary solves in backward. A failed determinant test for the
  neo-Hookean material also raises. The checks below describe the
  local branch. Multiple equilibria can exist.

### Derivative coverage

| Argument or product | StVK | Neo-Hookean |
|---|---|---|
| Load, shift and tensor spacing | Implicit | Implicit |
| Material | Packed stiffness and eigenstrain | Both Lamé parameters |
| Prescribed values, spring rates and anchors | Implicit plus direct support terms | Same |
| Displacement and reaction | Reverse, `torch.func.jvp`, twice reverse and both mixed orders | Same |
| Initial displacement `x0` | Selects branch, no gradient | Same |
| Axes, extension, scheme, support mask, iteration controls | Fixed | Fixed |
| Raw forward duals, nested forward levels, `vmap` | Rejected | Rejected |

The derivative is that of the local root at fixed support membership.
The finite iteration path below has different semantics. Keep inputs
unchanged through backward. `test_elastic_equilibrium_api.py` compares
the public products with an independent scalar force and tangent for each
material. The spatial energy tests below cover larger coupled systems.

## Finite-strain building blocks

The private helper `stvk(grid, u, lam, mu, direction=v)` in
`mrlang._finite_strain` computes the St Venant–Kirchhoff energy, its
displacement gradient and the action of its Hessian on v. Omitting v
skips the Hessian action and returns None in the third slot.

For the row-wise displacement gradient G, deformation gradient F = I + Gu
and Green strain E = (FᵀF − I)/2, the second Piola stress is
S = C(E) = λ tr(E) I + 2μ E. Each Lamé parameter can be a scalar or a
field. Energy sums E:S/2 with unit weight per site, following
[the linear model](grid-elasticity.md). Displacements are real.

The positive-sign residual is Gᴴ(FS). Its tangent for H = Gv is
Gᴴ(HS + F C(sym(FᵀH))). The first term matters at nonzero stress.
The adjoint applies the same discrete extension rules as the forward
difference. No global stiffness matrix is assembled.

This polynomial model admits inverted elements and can lose stability
under compression. It supplies no determinant barrier. Boundary
extensions can break a rigid motion, so the rotation check only weights
sites with a full forward stencil. Further tests differentiate an
independent componentwise strain energy, including derivatives with
respect to material and spacing, and check the linear limit at u = 0.

## Compressible neo-Hookean material

`neo_hookean(grid, u, lam, mu, direction=v)` uses the same discrete
gradient, adjoint, material layouts and return convention. With d
displacement components and L = log det F, the site energy is
μ (F:F − d − 2L)/2 + λ L²/2. For B = F⁻ᵀ the first Piola stress is
P = μ F + (λ L − μ) B. Its tangent in direction H is
μ H + λ (B:H) B − (λ L − μ) B Hᵀ B.

The helper checks the determinant sign and finite log magnitude before
inversion at every site, including boundaries and zero-modulus sites.
A failed check raises ValueError. An admissible step remains the caller's
responsibility. Near-singular positive determinants can still give
ill-conditioned stresses. For μ > 0 and λ ≥ 0 this energy diverges as
the determinant tends to zero from above.

The two- and three-dimensional tests expand determinants by hand and
differentiate the resulting energy independently. A uniaxial compression
case checks rising energy and rejection of collapsed and inverted sites.

## Mixed products at distinct deformations

For either material, `torch.vmap` can pair each deformation with its own
grid spacing, material parameters and tangent direction. In the following
example `energy(u, lam, mu, h)` constructs the grid using h and returns the
scalar energy. Both tuples have the same four entries, each with a leading
sample axis.

```python
gradient = torch.func.grad(energy, argnums=(0, 1, 2, 3))

def product(inputs, direction):
    return torch.func.jvp(gradient, inputs, direction)[1]

products = torch.vmap(product)(inputs, directions)
```

Only the boolean domain checks reduce across samples. All spacings must
be positive and finite. For the neo-Hookean material, the determinant and
log checks must pass at every site in every sample before inversion. A
failure raises for the whole call, including with nested mapped axes.
The products are independent derivatives within the admissible domain.
See `test_finite_strain.py` for componentwise reference calculations.

For fixed displacement directions v and w, two successive JVPs of
the scalar energy evaluate the directional stiffness wᵀ Hᵤᵤ v.
An outer `torch.func.grad` can differentiate this scalar with respect
to displacement, material fields and spacing without assembling Hᵤᵤ.
Both finite-strain models are checked against three reverse passes
through componentwise energies in `test_finite_strain.py`. See the
[stencil transform limits](face-flux.md#differentiating-directional-curvature)
for the supported orders.

## Small extensions and stress-free Green strain

The St Venant–Kirchhoff helper evaluates the Green strain from the
displacement gradient A as (A + Aᵀ + AᵀA)/2. Forming I + A first can
round an extension away. For example, with a forward difference of 2⁻²⁶
in float32, unit shear modulus and zero λ, the two-site energy should
round to 2⁻⁵². The former evaluation gave zero.

Pass `eigenstrain=rest` to `stvk` for a prescribed stress-free Green
strain in the reference configuration. It has the same packed shape and
√2-scaled shear convention as [linear elasticity](grid-elasticity.md).
The elastic strain is E − rest. This changes both the stress and the
geometric part of the tangent. The energy gradient in rest is minus
the packed second Piola stress. The model uses an additive Green strain
offset and makes no assumption that a compatible deformation exists.
The neo-Hookean model remains unchanged.

## Anisotropic stiffness in the reference configuration

Use `anisotropic_stvk(grid, u, stiffness, direction=v, eigenstrain=rest)`
for a symmetric linear map from elastic Green strain to second Piola
stress. Both optional arguments have the same meaning as in `stvk`.
As in [small-strain elasticity](grid-elasticity.md), pack the strain
diagonal first, then the strict upper triangle in row order multiplied
by √2. The stiffness stores the upper triangle of the matrix acting on
these channels, including its diagonal. Six coefficients specify a 2D
material and 21 specify a 3D material. Supply one such vector or a
vector per site, with the coefficient axis first.

For example, `[7, 3, 0, 7, 0, 4]` gives the 2D isotropic law with λ = 3
and μ = 2. At zero displacement without eigenstrain the tangent reduces
to the small-strain operator. With prestress the geometric term HS
remains. The implementation contracts the packed coefficients directly.
No global stiffness matrix is assembled. This internal CPU helper does
not check material positivity, prevent inverted elements or solve for
a stable equilibrium.

## Finite Newton–CG corrections

The private helper `anisotropic_stvk_steps(grid, load, stiffness,
shift=shift, iters=3, cg_iters=8)` differentiates through three Newton
updates, each using eight CG steps from zero. Supply a real float32 or
float64 CPU load and a finite positive scalar tensor shift of matching
dtype. The shift adds a quadratic term to the energy, so it contributes
to both the residual and the tangent. At each point u, the correction
solves the following system approximately on free components.

    (H(u) + shift I) δ = load − force(u) − shift u
    u ← u + δ

Here H includes the geometric effect of the current stress. Optional
`eigenstrain` enters both force and tangent. Start from `x0` or zero.
With a boolean `prescribed` mask and matching `values`, overwrite the
prescribed components before evaluating any force and hold them fixed.
Their corrections are zero. The CG recurrence is shared with `cg_steps`.
Use `checkpoint_every=k` for reverse differentiation with recomputation
of inner segments of up to k steps. Keep inputs unchanged through backward.

The derivative includes the choice of starting displacement and all
finite updates. There is no implicit equilibrium derivative or line
search. Choose a regime with positive definite shifted free tangents.
A positive shift alone cannot ensure this under compression. Nonpositive
curvature encountered by CG, a zero residual before a requested step or
a nonfinite iterate raises an arithmetic error.

## Implicit anisotropic StVK equilibrium

The private CPU helper in `_stvk_equilibrium.py` differentiates a local
equilibrium. For example, with real FP64 loads and matching coefficients,

```python
u = anisotropic_stvk_equilibrium(
    grid, load, stiffness, shift=shift, iters=6, cg_iters=30, tol=1e-10,
    eigenstrain=rest, prescribed=fixed, values=values,
)
```

The two iteration counts are caps. The method takes full Newton steps
and re-evaluates the free residual at every point, including the returned
one. Its norm must be at most `tol` times the larger of the free load
norm and the free residual norm at the prescribed lift with zero free
displacement. The lift and eigenstrain can drive a zero-load problem.
If both norms vanish the residual must vanish. Supply real FP32 or FP64
CPU fields, a positive scalar shift in that precision, strictly diagonally
dominant positive material diagonals and a relative tolerance from 32
machine epsilons up to but excluding one. Use `anisotropic_stvk_steps`
to differentiate a chosen finite sequence instead.

### Stability guard

For a displacement variation with gradient H, the tangent energy contains
a nonnegative material term and a geometric term tr(H S Hᵀ), with S the
second Piola stress. The material test is applied to each packed stiffness
matrix. Let b bound the negative part of the smallest stress eigenvalue
over all sites. Compute the local stress eigenvalues in FP64 and include
a margin of 32 field epsilons times their largest absolute value.

For the supported first differences, absolute row and column sums are
at most 2/h along an axis of spacing h, including clamped boundaries.
Thus the squared gradient norm is bounded by the sum of 4/h² over active
axes times the squared displacement norm. Require the shift to exceed b
times that sum, including at a stationary starting point. This sufficient
test can reject stable states. It is a numerical guard for local positive
curvature. It does not ensure global uniqueness, prevent inversion or
provide a line search.

### Derivatives and checks

Keep the converged field and problem data. Differentiating the free
residual at fixed free coordinates accounts for prescribed motion through
the internal force. Solve with the same shifted free tangent for either
a directional derivative or an adjoint, then include direct prescribed
motion on fixed components. Every correction and sensitivity solve uses
the grid CG residual check. A nonzero FP64 right-hand side whose
peak times the tolerance is below the square root of the smallest normal
FP64 number is rejected. This guards against underflow in the norm check.
The initial guess selects the branch and
gets no gradient. One forward transform level is supported.

`src/tests/test_stvk_equilibrium.py` constructs loads from an independent
FP64 energy with explicit stencils. Two dense Newton corrections starting
at the manufactured root reproduce its first and second local derivatives
because each correction squares the local error. On the mixed-boundary
2D fixture the maximum displacement error was below 7e−14. Gradients
and Hessian products for load, material, shift, spacing, eigenstrain and
prescribed data differed by less than 2e−13. The JVP agreed with centered
differences of dense solves within 3e−11. Tests also cover a 3D lift,
insufficient Newton and CG budgets, and a stationary compressed state
with negative curvature. Production uses matrix-free stencil actions.

## Springs and support reactions

Both `anisotropic_stvk_steps` and `anisotropic_stvk_equilibrium` accept
`springs=(rate, anchor)`. The two finite real fields match the load in shape
and precision. Each nonnegative component rate adds the energy
`rate * (u - anchor)**2 / 2` and a diagonal term in the free tangent.
The implicit stability bound remains conservative and gives no credit
for springs. The fixed-step path still assumes positive definite tangents.

With a `prescribed` mask and `values`, request `return_reaction=True` to
obtain displacement and the support force on the body. This requires
finite loads everywhere. The reaction vanishes on free components. On
fixed components it equals the internal force plus `shift * u - load`
plus any `rate * (values - anchor)`. We exclude fixed rates from the
solve and form their extensions directly for the reaction. Using the same
tensor for motion and anchor gives identically zero extension on supports.
Separate tensors with equal values retain independent derivatives.
Fixed steps report this force at the final iterate, even when free
equations have yet to converge.

`src/tests/test_stvk_supports.py` compares both paths on a mixed-boundary
FP64 grid against a separately differentiated dense energy. For the
truncated path, a two-dimensional Krylov minimization checks each of two
Newton corrections. For equilibrium, two dense corrections from the
manufactured root check local derivatives. Displacements, reactions,
joint gradients and Hessian products agreed within 3e−13 maximum absolute
error on this case. The tests also check translation driven solely by
moving anchors, shared support motion at extreme rates and overflow.

## Implicit compressible neo-Hookean equilibrium

The internal CPU function `neo_hookean_equilibrium` in
`mrlang._stvk_equilibrium` uses the existing log-J energy, first Piola
stress and directional tangent. It shares the full Newton iteration,
residual checks, spring and reaction conventions and local implicit
derivative rule above. Supply scalar or spatial nonnegative finite Lamé
parameters in the same precision as the real displacement. For example,

```python
from mrlang._stvk_equilibrium import neo_hookean_equilibrium

u, reaction = neo_hookean_equilibrium(
    grid, load, lam, mu, shift=shift, iters=6, cg_iters=30, tol=1e-10,
    prescribed=fixed, values=values, springs=(rate, anchor),
    return_reaction=True,
)
```

This tolerance is for FP64. The prescribed lift with zero free motion
and every Newton iterate must have positive determinant at all sites.
There is no eigenstrain argument. An invalid full step stops the solve.

For deformation gradient F, determinant J and variation H, set
B = F⁻¹H. The local second variation is

    μ ‖H‖² + λ tr(B)² + (μ − λ log J) tr(B²).

The absolute value of tr(B²) is bounded by the squared Frobenius norm
of B, hence by ‖H‖² divided by the square of the smallest singular value
of F. This gives a sufficient stability test even for coupled directions.
Take the maximum over sites of

    b = max(0, |λ log J − μ| / σ_min(F)² − μ).

At every iterate require the shift to exceed b times the sum of 4/h²
over active axes. Compute the singular values in FP64, subtract 32 field
epsilons times the largest local singular value from the smallest and
reject a nonpositive result. Add the same relative margin times
μ + |λ log J| to the numerator. The check is conservative and numerical.
It ignores extra stiffness from springs and can reject a stable solution.

`src/tests/test_neo_equilibrium.py` compares displacements, support forces
and joint derivatives through second order against a dense energy with
explicit 2D differences and determinant. The test varies load, both
moduli, shift, spacing, prescribed motion and spring fields. It also checks
rejection of inverted states, insufficient stability at an exact root
and an adjoint solve that misses its residual target.
