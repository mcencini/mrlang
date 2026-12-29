# Isotropic grid elasticity (#287)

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
