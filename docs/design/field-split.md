# Field splits for sampled Cartesian maps

For two to eight complex fields on a 2D or 3D grid, the encoding can
mix their local contributions into contrasts before a spatial Fourier
transform and sampling. Examples include a fixed linearization in two
species and a nuisance field. The first field forms one block and the
remaining fields form the other. The split changes the preconditioner
only. All fields and spatial couplings remain in the full solve.

```python
import mrlang as mr
import torch

# Three fields with a strong coupling between the first two.
rng = torch.Generator().manual_seed(923)
matrix = torch.randn(6, 3, 8, 8, dtype=torch.complex64, generator=rng)
matrix[:, 1] = 0.85j * matrix[:, 0] + 0.2 * matrix[:, 1]
mix = mr.Mix(matrix, (3, 8, 8), axis=0)
fourier = mr.FFT(mix.oshape, axes=(1, 2))
weight = mr.Sampling(0.5 + torch.rand(mix.oshape, generator=rng), mix.oshape)
E = weight @ fourier @ mix
data = torch.randn(E.oshape, dtype=torch.complex64, generator=rng)
task = mr.LeastSquares(E, data, damp=0.2)

# A fixed inverse operator for ordinary CG or a user loop.
inverse = mr.field_split(E, damp=task.damp, schur=True)
x = mr.cg(E.N, E.H(data), lam=task.damp**2, precond=inverse,
          iters=100, check=1, tol=1e-6)

# Bind the equivalent symmetric scaling in the native least-squares CG loop.
d = mr.solve(task, method="cg", precond="schur", check=1)
print(d.result.reason, d.result.iterations, d.tile, d.peak_planned_bytes)
```

With `schur=False` or `precond="field_split"` the two inverse blocks
act independently. With `schur=True` or `precond="schur"` they include
the cross terms of each voxel block. The returned inverse is a snapshot.
Rebuild it after changing damping or weights. `mr.solve` rebuilds on
each call and checks the original normal residual. Only fixed CPU
inputs and positive damping are supported here. End-to-end derivatives,
other constraints and changing preconditioners are outside this scope.

## Coupling and recovery

Let E = D F W. D is a diagonal or sampling operator, F is unitary
over every spatial axis, and W is a dense full-precision field Mix
along axis zero. Every Fourier entry has squared magnitude 1/N on
N spatial sites. Thus the voxel diagonal block of Eᴴ E + d² I at i
is exactly Hᵢ = Wᵢᴴ diag(q) Wᵢ + d² I in exact arithmetic, where q
contains the spatial average of each row's squared sampling magnitude.
Nonuniform weights can still couple different voxels. Deleting those
couplings in the objective would generally change the answer.

Write Hᵢ in blocks with scalar A, cross row B and remaining matrix C.
For the independent split set B = 0 in this local matrix only. Positive
damping gives A > 0 and a positive definite Schur complement S. Applied
to a residual (r₁, r₂), the block inverse solves

```text
S = C − Bᴴ B / A
z₂ = S⁻¹ (r₂ − Bᴴ r₁ / A)
z₁ = (r₁ − B z₂) / A
```

If S = L Lᴴ the implementation stores a triangular Mix P with diagonal
blocks A⁻¹ᐟ² and L⁻ᴴ, upper block −(B / A) L⁻ᴴ and zero lower block.
The public inverse applies P Pᴴ. The native solve uses x = P y and
the pair of rows [E P, d P] stacked vertically. It recovers x from y
before checking Eᴴ(E x − data) + d² x. Applying a scalar penalty to y
alone would change the regularization.

Setup forms complex128 blocks in tiles. It rejects nonpositive pivots,
failed Cholesky factorizations and rounded complex64 factors whose
Frobenius defect δ = ||Pᴴ Hᵢ P − I|| exceeds 0.001. Here Hᵢ denotes
the chosen local preconditioner block. The smallest singular value of
P is at least sqrt((1 − δ) / trace(Hᵢ)) in exact arithmetic. The solve
uses the smallest such estimate to tighten its scaled residual target.
The final check uses the original operators and requested tolerance.

## Selection and memory

`method="cg", precond="auto"` considers the Schur variant on eligible
encodings. It declines on memory priority, infeasible storage, unsafe
factors or a Gershgorin bound of at most two on the condition number
of the block diagonal approximation. That estimate says nothing about
the full system's conditioning. A required split needs a CG pin and
fails on ineligibility. `precond=None` retains plain iteration. Use
`mr.tune_solve` to compare both splits with plain CG including setup
cost and to export the chosen method for [replay](solve-policy.md).

For k fields, m contrast rows and N sites, the retained factors use
8 N k² bytes. Setup shares that memory with a row power sum and at most
4096 local blocks at once. The planner reduces the tile to fit its
budget. The solve reserves the factors and 8 N (10 k + 3 m) bytes for
vectors, the augmented data and residual checks. The budget compares
these two phases by their maximum. Library scratch, inputs and actual
process peaks require separate measurement.

## Development evidence

`python -m pytest -q src/tests/test_field_split.py` compares both
inverse actions with principal blocks of a dense complex128 DFT
reference and checks the recovered fields and residuals against the full
system. It checks complex sampling with missing frequencies, bad
couplings, small budgets, changed inputs, pins and replay.

One shared CPU run used the seeded example above at three grid sizes
with one PyTorch thread. Each row gives CG iterations and median
milliseconds over five shuffled rounds, including setup and the original
residual check. All recorded relative normal residuals were below 1e-5.

| Grid | Plain CG | Independent split | Schur split |
|---|---:|---:|---:|
| 4 × 4 | 59 / 15.93 | 57 / 22.16 | 12 / 34.97 |
| 24 × 24 | 123 / 32.83 | 104 / 52.46 | 12 / 34.43 |
| 64 × 64 | 148 / 123.22 | 137 / 182.51 | 13 / 78.68 |

Plain CG won the two smaller timings. On the largest grid the Schur
split used 17,465,824 planned bytes versus 589,824 for plain CG.
Machine load affects these timings. To reproduce from the repository
root with the CPU libraries available, include `src/tests` on PYTHONPATH.

```python
from test_field_split import problem
torch.set_num_threads(1)
for n in (4, 24, 64):
    plan = mr.tune_solve(problem(n), method="cg", rounds=5, iters=250, check=1)
    for trial in plan.trials:
        if not trial.rejection:
            print(n, trial.precond, trial.samples[0].iterations,
                  trial.median_ns / 1e6, trial.peak_planned_bytes)
```
