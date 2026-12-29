# Vector and tensor differences on the CPU

`mrlang._vector_differences.GridDifferences` combines the internal
[scalar stencils](local-sparse-contract.md) in a development checkout
with the CPU runtime, LLVM 18, `mrlang-opt` and `MRLANG_JIT=1`.

```python
import torch
from mrlang._vector_differences import GridDifferences

grid = GridDifferences(
    (0, 1), spacing=(0.5, 1.25), boundary=("clamp", "periodic"), scheme="forward"
)
x = torch.randn(4, 5, dtype=torch.complex64)
v = grid.gradient(x)
strain = grid.symmetric_gradient(v)
normal = grid.flux(x, torch.eye(2))
```

The leading vector dimension follows the supplied axis order. The axes
refer to the scalar grid. Spacing and boundary include every grid dimension,
including unselected dimensions. All methods accept `adjoint=True` for the
Euclidean adjoint with the same extension and spacing.

For D selected axes the symmetric gradient packs the D diagonal derivatives,
then the strict upper triangle in row order. Entry (i, j) off the diagonal
is `(D_i v_j + D_j v_i) / sqrt(2)`. This scaling preserves the Frobenius
inner product. Use sorted axes and periodic forward differences to match
the ordering and convention of the existing TGV prior.

`hessian` packs direct pure and mixed second derivatives with the same
normalization. `laplacian` computes its trace. Both extend the original
field once. Composing first derivatives may select different samples at
boundaries or use a wider stencil in the central scheme.

`flux(x, W)` computes `G.H W G x` for the stacked gradient G. The matrix has
shape `(D, D)` or `(D, D, *grid_shape)`. Its adjoint uses the conjugate
transpose of W at each point. For identity W this is a positive semidefinite
normal. This helper implements the specified discrete product and makes no
assumption about how a continuum coefficient is interpolated onto faces.

Channel arithmetic runs in PyTorch around separate generated scalar stencil
calls. Run `pytest src/tests/test_vector_differences.py` for comparisons
against full derivative matrices, TGV, and the flux inner product.
