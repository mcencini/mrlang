# Weights by place, and weights from what does not fit

## Where to smooth

```python
where = mr.tools.smooth_where(magnitude, (0, 1, 2), mask=brain)   # false at its edges
prior = mr.priors.TotalVariation((0, 1, 2), 1e-3, where=where)
```

`where` holds factors of the weight from 0 to 1: one a voxel, or one a voxel and direction with
`isotropic=False`, as in morphology enabled dipole inversion (MEDI, Liu et al., MRM 2011).
`mr.priors.L1` takes it too.

It is part of the threshold, not of the transform.  ADMM's linear system stays `N + rho G^H G`,
which kernels exist for, and nothing is solved with weights that range from 0 to 1.  The
factors go into the pass that shrinks the differences, which reads one number more a voxel
(`Layout::where` in `runtime/common/ops.h`).  So real images still go two voxels at a time, the split
variables stay one array, in half precision where they were, and the implicit gradient of a
solve has the same factors.

Factors are kept as they are given, in 32 or 16 bits (`bfloat16`); true and false are kept in 16.  They
are read for the last axes of the image along which they vary, so one map for all contrasts
is held once.  The weight is their upper bound: ADMM's `rho` follows the weight times their mean.

A solver does not go through the image a few planes at a time with such a prior yet, nor move
its axes (`_places.py`, `_layout.py`).

## Samples that do not fit

```python
def solve(A, y, x):
    return mr.fista(A.N, A.H(y), prior, x0=x, iters=30)

fit = mr.tools.reweighted(solve, A, y, joint_axes=(0, 2))      # a weight a phase encoding
```

Spikes, shots during which the patient moved, voxels whose phase was unwrapped wrongly: least
squares spreads such an error over the image.  `reweighted` solves, looks at what is left over, and
solves again with less weight for the samples or groups of them whose misfit is more than
`limit` times the median.  These are iteratively reweighted least squares, for Huber's loss.  A `weight`
of one's own may leave samples out.

It takes any solve, linear or not: the operator and the data come with the roots of the weights.  Each
turn has a normal operator of its own, so a Toeplitz function is made anew.

In `src/tests/test_robust.py` one shot of eight is moved by 4 and 3 pixels: the image error is 0.116,
with weights 0.067, and 0.056 if the disturbed lines are known and left out.

## Times

ADMM with total variation on undersampled Cartesian data, 160 x 192 x 192; processor, Xeon 2.1 GHz,
4 threads; ms an iteration with 4 steps of CG / MiB at the peak (`src/tests/bench_edges.py`).
Times vary by some 15 % from run to run.

| | complex image | real image |
| --- | --- | --- |
| one weight | 182 / 248 | 293 / 338 |
| yes or no a voxel | 161 / 248 | 283 / 338 |
| a factor a voxel | 156 / 248 | 292 / 338 |
| one weight, directions apart | 209 / 315 | 307 / 405 |
| yes or no a direction | 236 / 315 | 319 / 405 |

The factors themselves come on top: 2 or 4 bytes each.  On an A40, 256^3:

| | complex image | real image |
| --- | --- | --- |
| one weight | 27.8 / 768 | 23.1 / 736 |
| yes or no a voxel | 28.0 / 768 | |
| a factor a voxel | 28.0 / 768 | |
| one weight, directions apart | 29.1 / 960 | 24.3 / 928 |
| yes or no a direction | 29.7 / 960 | |

Real images go two voxels at a time there; with weights by place they are not timed yet.
