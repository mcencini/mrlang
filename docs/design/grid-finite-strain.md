# Finite strain on a CPU grid (#287)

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
