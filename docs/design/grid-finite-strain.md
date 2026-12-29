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
