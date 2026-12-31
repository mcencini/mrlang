# Grid elasticity (#287)

The private CPU helper `mrlang._elasticity.elasticity(grid, u, lam, mu)`
uses the symmetric gradient E of a `GridDifferences` instance. Displacement
channels follow the selected grid axes. Each real Lamé parameter can be
a scalar tensor or an independent field on the grid.

For strain ε = Eu, stress is σ = λ tr(ε) I + 2μ ε. The helper returns

* the summed energy ½ Re ⟨ε, σ⟩ with unit weight per grid point,
* the stiffness action Eᴴσ, the energy gradient under the real inner
  product, including for complex displacements.

The packed shear channels carry the Frobenius metric. Material coefficients
multiply strain before the adjoint so a spatial change in stiffness affects
neighboring sites. For d displacement channels, μ ≥ 0 and λ + 2μ/d ≥ 0
suffice for nonnegative energy. The caller chooses these parameters.

Spacing scales the derivatives. A physical volume integral would also
weight the sum by cell volume. Boundary modes specify discrete extension
rules and the adjoint accounts for repeated samples on clamped edges.
The helper makes no continuum traction assumption. Central differences
can admit extra null modes such as periodic alternating displacements.

`src/tests/test_elasticity.py` differentiates an independent full-matrix
energy to check stiffness and sensitivities to displacement, both material
parameters and spacing. It also checks translation and simple shear.

## Anisotropic material

`mrlang._elasticity.anisotropic(grid, u, stiffness)` returns the same
two outputs for a real symmetric stiffness matrix C in Mandel coordinates.
Both axes follow the symmetric gradient channels, with the diagonal
entries first and the upper shear entries multiplied by √2. This
normalization preserves the full tensor inner product. With q packed
strain channels, pass the q(q+1)/2 entries of C's upper triangle in row
order. Use one vector for the entire grid or append the grid shape for
spatially varying stiffness.

For example, in two dimensions the strain channels are ε₀₀, ε₁₁, √2 ε₀₁.
The six coefficients are C₀₀, C₀₁, C₀₂, C₁₁, C₁₂, C₂₂. For the isotropic
law these reduce to λ+2μ, λ, 0, λ+2μ, 0, 2μ. Three dimensions require
21 coefficients. Material stability remains the caller's responsibility.
Positive semidefinite C suffices for nonnegative energy.

Each off-diagonal entry contributes to two stress components. The
stiffness action Eᴴ C E u uses the same discrete gradient and adjoint
as the isotropic model. The implementation avoids expanding the full
spatial stiffness matrix. `test_anisotropic.py` compares the energy,
action and mixed Hessian products in complex displacement, real
stiffness and grid spacing against a full strain matrix and dense
channel contraction.

## Differentiating a finite mechanical response

The private `anisotropic_steps` helper applies `cg_steps` to the system
(Eᴴ C E + s I) u = b. Supply one complex64 CPU load b, its grid and
the real float32 material. For example, with a prescribed two-step
budget, a warm start and reverse-mode checkpointing,

```python
from mrlang._elasticity import anisotropic_steps

response = anisotropic_steps(
    grid, load, stiffness, shift=shift, x0=start, iters=2, checkpoint_every=1
)
```

Use `isotropic_steps(grid, load, lam, mu, ...)` for the same finite
recurrence with scalar or spatial Lamé parameters. Both helpers accept
`eigenstrain=rest`, a complex64 field with the packed strain shape.
They form b + Eᴴ C rest once as the right hand side. Each CG step
applies only the linear stiffness and shift. The effective load
participates in differentiation and is formed before checkpointing.

Both finite solvers accept `prescribed` and `values` in the same format
as the equilibrium helpers. With free projection P and prescribed
displacement d extended by zero, run exactly the requested number of
steps on the free components. The start is P x₀, the right hand side is
P (b − Eᴴ C (E d − rest)) and the matrix on that space is
P Eᴴ C E P + s I. The returned displacement restores d at fixed
components. Only free loads and free initial entries participate.
The fixed mask remains constant while prescribed data are trainable.
The shifted system must be positive definite on free components.
A fully prescribed system has no free residual and the first requested
step raises. Reaction output remains specific to equilibrium.

Optional `springs=(rate, anchor)` follow the same component convention
as the equilibrium helpers. With diagonal rate matrix D and anchor
motion a, add P D a to the free load and P D P to the stiffness.
The rate on prescribed components is removed before multiplying by
the anchor. This avoids overflow from fixed components even when
their rate times the absolute anchor position exceeds float32 range.
The free spring rates and anchors are differentiable through the
specified finite recurrence.

Derivatives follow the requested finite recurrence, including dependence
on the initial guess. No equilibrium or convergence claim is made. The
caller must supply a positive definite shifted system. A positive shift
and positive semidefinite material suffice even when rigid motions have
zero strain. The helper adds no automatic damping and inherits the CG
breakdown checks. Keep the grid and data unchanged during checkpointed
recomputation. Omit `checkpoint_every` for forward derivatives.

`test_elastic_steps.py` constructs an independent dense stiffness by
differentiating the full strain energy twice. A complex128 Galerkin
projection onto the initial residual and its image under the shifted
system checks the two-step iterate, gradients and mixed Hessian products
in load, material, spacing, start, shift, stress-free strain, prescribed
motion, spring rates and anchors. The constrained reference eliminates prescribed columns and
retains only the free rows before constructing its Krylov basis. With
stress-free strain the reference obtains the force offset from the energy
gradient at zero displacement. The reference residual remains nonzero
so a converged solve would change the target. A forward-mode check
under `no_grad` also verifies the scaling of the finite response to
stress-free strain alone.

## Differentiating a shifted equilibrium

For a converged response, call the separate private helper

```python
from mrlang._elasticity import anisotropic_equilibrium

u = anisotropic_equilibrium(
    grid, load, stiffness, shift=shift, iters=60, tol=5e-6
)
```

With K = Eᴴ C E + sI, the target is K u = b. Its tangent solves
K du = db − (dK)u, including changes in grid spacing, spatial
coefficients and shift. The implementation uses the existing implicit
CG rule, supplying the material and spacing as explicit differentiable
inputs. The primal and sensitivity solves use the same matrix-free
stencil action. The iteration cap is a budget. For derivatives of
a fixed number of steps use `anisotropic_steps`.

Supply one complex64 CPU load, float32 coefficients and a positive
normal-range float32 scalar shift tensor. At every site, each diagonal
of the real symmetric material must exceed the sum of absolute
off-diagonal entries in its row. The check allows for rounding in the
float64 sum. This sufficient condition can reject valid materials.
A positive shift removes grid null modes. Conditioning still affects
solution and derivative accuracy.

CG checks the residual every step and recomputes the original-system
residual after each primal, adjoint and tangent solve. Failure raises.
Supply a relative tolerance of at least 32 float32 epsilons and less
than one. The existing CG sensitivity tolerance context also applies.
Two simultaneous forward levels are unsupported. The tested mixed
products use reverse-over-reverse and forward-over-reverse.
`test_elastic_equilibrium.py` compares them to a direct complex128 solve
of the independently differentiated full strain energy.

## Equilibrium with isotropic moduli

Use `isotropic_equilibrium(grid, load, lam, mu, shift=s, iters=60,
tol=5e-6)` for the isotropic law. Each Lamé parameter is a scalar
or spatial float32 tensor. This path shares the implicit solver,
residual checks and shift requirements above. It evaluates stress
directly from the two parameters, without expanding an anisotropic
matrix.

In d dimensions the material acts by 2μ on trace-free strains and
by dλ + 2μ on multiples of the identity. Both values must be finite
and nonnegative at every site. Zero is admissible because the shift
is strictly positive. For example, λ = 3 and μ = 0.75 give stable
three-dimensional elasticity. Each normal-strain row has diagonal
4.5 and off-diagonal sum 6, outside the generic dominance check.

`test_isotropic_equilibrium.py` compares the solution and joint
derivatives in load, both moduli, spacing and shift with a dense
complex128 solve from the full strain energy.

## Prescribed displacement components

Both implicit equilibrium functions accept `prescribed` and `values`.
Use a fixed boolean mask with one entry per displacement component
and site, with channels in `grid.axes` order. For example, to constrain
only the first displacement component along the first row of a 2D grid,

```python
fixed = torch.zeros_like(load, dtype=torch.bool)
fixed[0, 0, :] = True
u = isotropic_equilibrium(grid, load, lam, mu, prescribed=fixed,
                          values=displacement, shift=s, iters=60, tol=5e-6)
```

The complex64 displacement data must match the load shape. Only data
on fixed components and loads on free components enter the solution.
A grid-only mask cannot silently constrain every channel. The stencil
boundary rules stay in force.

Write K for the stiffness, d for the prescribed field extended by zero,
and P for the free-component projection. The same lifting used for
[face diffusion](face-flux.md) solves

    (P K P + s I) z = P (load − K d),    u = d + P z.

The residual check applies to this projected system. It allows support
reactions on prescribed components. The shift must still be positive.
The data d are differentiable through the applied stiffness and through
the returned displacement. The mask is fixed.

`test_prescribed_displacement.py` obtains K from the Hessian of an
independent strain energy and imposes the component constraints with
Lagrange multipliers. It compares displacements, joint gradients and
Hessian-vector products against that complex128 saddle-point solve
for both constitutive laws.

### Support reactions

With a prescribed component mask, request `return_reaction=True` to get
`(u, reaction)`. The reaction is the force the support applies to the
body under the shifted model. Write R for the restriction to prescribed
components. The full-grid output equals

    reaction = Rᴴ R ((K + s I) u − load).

Free entries are exactly zero. The result includes the shift term,
which matters if the shift represents a numerical regularizer.
It takes one extra stiffness application. The displacement alone
ignores loads on prescribed components, while computing reactions
requires finite loads everywhere. Changing a prescribed load by δ
leaves u unchanged and changes the corresponding reaction by −δ.

The test imposes R u = R d with a Lagrange multiplier λ in the
independent system (K + s I) u + Rᴴ λ = load. It compares reactions
against −Rᴴ λ, then compares joint gradients and Hessian-vector
products of a reaction loss in loads, prescribed values, material
coefficients, spacing and shift. The mask remains fixed.

### Distributed springs with moving anchors

Use `springs=(rate, anchor)` with either implicit equilibrium function
to apply a local restoring force on individual displacement components.
Both tensors have the load shape. The spring rate is float32, finite
and nonnegative. The anchor displacement is complex64 and finite,
including at zero rate. Both can be trained.

Writing D for the diagonal of rates and a for the anchor field,
the springs exert D(a − u). The free equations become

    (K + s I + D) u = load + D a.

The solver adds the diagonal pointwise and keeps the separate positive
shift. This is a grid-site model with unit weights. There is no
implicit conversion from surface traction to nodal force. Zero rates
can isolate a subset of sites. At zero rate the anchor derivative
vanishes, but the derivative with respect to the rate can remain
nonzero.

Exact displacement constraints can coexist with springs. With
`return_reaction=True`, the reported force is the one the exact
constraint must supply after accounting for the spring. At prescribed
components it equals (K + s I) u − load − D(a − u). To obtain the
spring force itself, evaluate `rate * (anchor - u)` on all components.

The CPU tests compare both constitutive laws with independent dense
systems augmented by diagonal spring stiffness, including mixed
Hessian-vector products of support force losses. A separate check
sets the Lamé moduli to zero and recovers the uncoupled solution
`(load + rate * anchor) / (shift + rate)` without prescribed components.

For a spring on an exactly prescribed component, the diagonal term
cannot couple to free components. The solver excludes that rate from
both sides of the free system. It adds the force contribution to the
reaction as `rate * (values - anchor)` on prescribed components.
Subtracting the positions first matters. At zero extension, the
products of rate and absolute position can round away a smaller load
or overflow even though the spring force vanishes. The regression
checks a squared reaction loss and its load, shift and motion derivatives at
rates 2²⁸ and the float32 maximum. This does not extend the numeric
range of a nonzero force or its sensitivities.

When one variable supplies both prescribed displacement and anchor,
the spring extension on prescribed components is identically zero.
The reaction skips this term to avoid accumulating two opposite
cotangents that may each overflow. Free components still respond to
anchor motion. To express this dependence, pass the same tensor as
both arguments inside the differentiated function.

Equal values and shared storage alone do not establish this identity.
Two independent variables retain opposite spring contributions to
their partial derivatives, even at zero extension. The regression
checks separate leaves with shared storage and separate argument
positions passed to `torch.func.grad`.

## Spatial stress-free strain

Both energy helpers accept `eigenstrain=rest` with the displacement
dtype and device and the packed shape of E u. For example,

```python
energy, internal = elasticity(grid, u, lam, mu, eigenstrain=rest)
```

With elastic strain ε = E u − rest and stress σ = C ε, the returned
energy is ½ Re ⟨ε, σ⟩. Its displacement gradient is the internal force
Eᴴ σ, and its derivative in the stress-free strain is −σ. The force
is affine in displacement for fixed nonzero eigenstrain. Its linear
part remains Eᴴ C E. Energy evaluation excludes applied loads, shifts,
springs and prescribed constraints.

The energy tests use independent full-matrix strains and dense channel
contractions on 3D real and complex fields. They check forces and joint
Hessian-vector products in displacement, stress-free strain, material and
spacing. At the constrained equilibrium without springs, a separate
check compares the internal force plus shift force minus applied load to
the support reaction.

### Equilibrium with stress-free strain

For either implicit equilibrium model, pass `eigenstrain=rest` to
prescribe a trainable strain field at which stress vanishes. Use
finite complex64 CPU values in the packed symmetric-gradient shape
`(len(grid.pairs), *load.shape[1:])`. In two dimensions, a local
isotropic expansion t has packed components (t, t, 0). For shear,
multiply the tensor off-diagonal by √2 as for the measured strain.

With E the symmetric gradient and C the material law, the strain
energy is ½ ⟨E u − rest, C (E u − rest)⟩. The free equations gain
the source Eᴴ C rest. The CG action stays linear in u and its
positive shift, constraint projection and spring rates are unchanged.
Support forces use the stress C (E u − rest) directly. Stress-free
strain need not be the symmetric gradient of any displacement.
Incompatible strains can sustain stress even without applied loads.

`test_eigenstrain.py` obtains the internal force offset by
differentiating an independent strain energy at zero displacement.
It uses a complex128 constrained system to check displacement,
reactions, joint gradients and Hessian-vector products for both laws.
A compatible strain test sets the rest strain to E d and the spring
anchors to d. With the shift balanced by the applied load, it recovers
d and zero reactions.

### Large prescribed motion and compatible eigenstrain

Let d be the prescribed displacement extended by zero and z the free
correction. With prescribed components, form the initial elastic strain
E d − rest before applying C. The right side on free components is

    load + D a − Eᴴ C (E d − rest).

The diagonal spring and shift actions on d vanish on free components.
For reactions, evaluate the elastic strain as (E d − rest) + E z.
These groupings preserve a small load and free response when the
large prescribed motion is compatible with the stress-free strain.
The original separate force terms could round away the applied load
before the residual check, even when the resulting solve converged.

The two-site test prescribes 2²⁸ on the first site, balances its shift
with an external load and sets rest = E d. With unit spacing, modulus
c, shift s and free load f, the exact correction is f / (c + s) and the
support reaction is −c f / (c + s). The test checks both responses,
gradients and a Hessian-vector product in f and c.
