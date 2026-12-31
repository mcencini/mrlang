# Choosing a CPU radial solve with a data derivative

For a fixed direct NUFFT, including coil expansion and a temporal basis,
`mr.tune_solve(..., try_toeplitz=True)` adds a convolution CG candidate.
The default keeps the previous candidates. Construct the input encoding
with `toeplitz=False`. The measurement uses the existing
[Toeplitz solve](least-squares.md#toeplitz-acceleration-for-non-cartesian-encodings)
and its direct original-equation checks for both the image and the
derivative. It includes construction of the accelerated normal on each
solve. The trial leaves the caller's normal and adjoint intact. Look at
`plan.selected.toeplitz` and the rejection field on each trial.

```python
a = mr.Sense(maps, traj=k, weights=w, basis=basis, toeplitz=False,
             tolerance=1e-6, upsampling=2, psf_tolerance=1e-6, psf_upsampling=2)
plan = mr.tune_solve(mr.LeastSquares(a, data, 1.0), try_toeplitz=True,
                     samples=[second], cotangent=q, accuracy=2e-5,
                     rounds=4, iters=150, memory="128MiB")
b = next_data.detach().requires_grad_()
fit = plan.solve(b)
gradient, = torch.autograd.grad(fit.x, b, q)
```

Keep the trajectory, sampling weights, basis and maps fixed through
calibration, replay and differentiation. Retune after any edits.
The convolution trial requires uncompressed full precision. It keeps
the original tensor version counters, including the source before
normalizing sampling weights. [Tests](../../src/tests/test_tune_toeplitz.py)
exercise mutations, failed samples, dense mixed products and solver-state
limits. The planner excludes operator storage and transform scratch from
those limits. Allow space for the convolution kernel before opting in.

## Matched comparisons

Run in separate processes with the native CPU libraries. These
[records](data/noncartesian-integration.jsonl) used one thread pinned to
logical CPU 1 on a shared machine.

```sh
taskset -c 1 python -m bench.noncartesian_integration
taskset -c 1 python -m bench.noncartesian_integration --temporal
python -m pytest -q bench/test_noncartesian_integration.py src/tests/test_tune_toeplitz.py
```

The [driver](../../bench/noncartesian_integration.py) simulates four
smooth coils, 35 golden-angle spokes and 64 samples per spoke on a
32² grid with complex sampling weights. Reconstruct a static image or
two coefficients with a constant and a rotating complex basis function.
Both policies solve the same damped problem with damping 1, up to 150
iterations, tolerance 2e−5 and a 128 MiB modeled solver-array allowance.

Generate measurements using an independent complex128 Fourier matrix
and round once to complex64. For the adjoint of the reconstruction
choose a test image z and set q = (AᴴA + I)z. The exact data pullback
at that cotangent is Az. Round q to complex64 at the API boundary.
For each output check the relative original normal residual against
1e−4 and relative pullback error against 3e−4. The latter includes
cotangent rounding. The small reference test checks adjoint pairing.

Time the first encoding construction after simulation and then a
structural solve plus pullback. Calibrate on vertical shifts 0 and 2.
Alternate replay order on horizontal shifts 1 through 6. Warm times
include the solve and the data pullback. The recorded iterations concern
the primal. Simulation and independent numerical checks are untimed.

| Image | Construction | Cold pair | Calibration | Structural LSMR | Selected Toeplitz CG | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Static | 434 ms | 50.77 ms | 1049 ms | 44.63 ms | 35.25 ms | 4/6 |
| Two coefficients | 454 ms | 97.05 ms | 2012 ms | 76.74 ms | 39.94 ms | 6/6 |

All warm medians used 15 primal iterations. Dividing calibration by the
mean paired saving gives about 183 and 49 replays respectively. The
static result varied across pairs. Remeasure on the target machine.

| Image and policy | Peak solver bytes | Worst relative residual | Worst relative pullback error |
|---|---:|---:|---:|
| Static structural | 374784 | 5.87e−7 | 3.78e−6 |
| Static selected | 104448 | 8.23e−7 | 4.57e−6 |
| Temporal structural | 391168 | 3.57e−6 | 2.22e−5 |
| Temporal selected | 137216 | 4.38e−6 | 1.35e−6 |

Linux peak RSS was 359.2 and 359.4 MiB respectively, including imports,
both policies, calibration, validation and the 35 MiB reference matrix.
The smaller modeled solver state alone cannot establish a process
memory saving.
