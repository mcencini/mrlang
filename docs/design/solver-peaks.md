# CPU solver memory and work under matched caps

This comparison extends the [recycled solves](mix-acquisitions.md) to four
synthetic imaging problems. Each method solves the same equation at both
budgets. The cap is common across methods within a problem. The
[benchmark](../../src/tests/bench_solver_peaks.py) runs each row in a fresh
Linux process. [Raw measurements](data/solver-peaks.jsonl) include the
separate process high-water marks and CPU times.

## Measurement boundary

- After imports, time the input synthesis and construction of the problem,
  including calibration in the square case. Call this setup. Time the
  first complete solve separately. For a single acquisition add setup
  and first-call time. The warm time is the median of the next five
  complete solves using the same inputs. Each call includes its own
  planning, factorization or preconditioner construction and production
  residual checks. Release the previous answer before the next call.
- Read Linux `ru_maxrss` after imports, after setup, after the first
  solve and after the last solve with the answer still live. The process
  peak includes resident operator scratch, results, interpreter, native
  libraries, inputs and allocator caches. A flat high-water mark can hide
  a change in transient workspace. Subtraction of two peaks cannot
  isolate the memory allocated by a solver.
- Compare that peak with the planner's bytes. These count solver arrays
  and modeled setup storage. Operator planning shares the enclosing
  budget. The cap does not limit all resident memory. Numbers from
  different fresh processes can vary even before setup.
- After the last peak reading, independently recompute the original
  residual in complex128. Keep dense reference matrices out of both
  time and peak measurements. Require convergence, the requested
  method, the budget and stable work counts across cold and warm calls.
  Products include production residual checks. They exclude common
  input construction and independent verification. Method-specific
  factorizations, smoothing and vector work also affect time.

One PyTorch thread was pinned to logical CPU 4 on a shared Xeon Platinum
8573C host with JIT disabled. The local native solver wrapper was built
without optimization. This is a development measurement. The host had
concurrent work. The cgroup recorded 1,432 throttled periods during
the twenty rectangular, coupled and diffusion rows. Both warm wall and
process CPU time are reported. No production speed or device ranking
follows.

## Results

The RSS columns give the high-water mark in MiB after setup and after
the last solve. Times are milliseconds. Work gives iterations and products.
For least squares and field splits a product means one forward or one
adjoint application. For screened diffusion count fine operator products,
including those in the cycle. Planned storage is in bytes.

The square algorithm change cuts planned storage by 36,352 bytes and
increases GMRES work from 45 to 70 products. Total RSS moved by only
20 KiB, slightly upward. GMRES had the lowest warm time on this
square equation and used about 2.6 MiB more RSS than LSQR and LSMR.
Rectangular LSQR had the lowest warm time in
both runs. The direct alias solve gave the lowest residual, even after
the cap reduced its tile. The independent field split saved 20 products
over plain CG but took more time. Reducing the tile lowered its measured
process peak by 5.82 MiB at unchanged work and residual.

Schur scaling cut products from 297 to 29 compared with plain CG.
Its tighter tile lowered measured peak by 5.01 MiB at a warm wall
cost of about 10 ms. The modeled drop was much larger at 14.88 MiB.
A planner should retain separate estimates for the largest tensor
workspace and total process memory.

The two-level cycle used 73 fine products versus 291 for plain CG,
reducing warm time under both settings at an additional process peak of
about 6.7 MiB. The two budgets yielded the same work and residual but
different wall times even for the same cycle. The measurements cannot
attribute such timing variation to the memory cap.

### Square coil consistency

| Method | Cap | Planned | Work | Relative residual | Setup | First | Warm wall / CPU | Setup / peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GMRES(8) | default | 169,024 | 40 / 45 | 7.84e-06 | 1242.5 | 31.71 | 9.21 / 9.22 | 287.44 / 292.98 |
| GMRES(4) | tight | 132,672 | 56 / 70 | 7.45e-06 | 1328.1 | 44.07 | 12.80 / 12.81 | 287.46 / 293.00 |
| LSQR | default | 24,576 | 145 / 303 | 6.79e-06 | 1648.9 | 62.31 | 21.15 / 21.16 | 287.59 / 290.38 |
| LSQR | tight | 24,576 | 145 / 303 | 6.79e-06 | 1319.4 | 91.28 | 28.99 / 28.99 | 287.66 / 290.27 |
| LSMR | default | 28,672 | 142 / 297 | 8.80e-06 | 1247.5 | 52.96 | 21.10 / 21.11 | 287.73 / 290.40 |
| LSMR | tight | 28,672 | 142 / 297 | 8.80e-06 | 1055.2 | 59.24 | 30.51 / 30.52 | 287.69 / 290.42 |

### Rectangular SENSE

| Method | Cap | Planned | Work | Relative residual | Setup | First | Warm wall / CPU | Setup / peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | default | 94,208 | 0 / 3 | 4.03e-08 | 2929.0 | 1322.63 | 6.78 / 4.29 | 278.42 / 290.95 |
| Direct | tight | 32,192 | 0 / 3 | 4.03e-08 | 1405.6 | 571.09 | 3.51 / 3.51 | 278.31 / 290.93 |
| CG | default | 14,336 | 4 / 11 | 8.82e-08 | 1070.4 | 637.55 | 2.26 / 2.27 | 278.38 / 290.49 |
| CG | tight | 14,336 | 4 / 11 | 8.82e-08 | 866.9 | 487.06 | 2.13 / 2.13 | 278.47 / 290.46 |
| LSQR | default | 20,480 | 3 / 9 | 5.10e-07 | 988.9 | 496.46 | 0.87 / 0.87 | 278.46 / 290.49 |
| LSQR | tight | 20,480 | 3 / 9 | 5.10e-07 | 2344.8 | 599.27 | 0.87 / 0.87 | 278.46 / 290.47 |
| LSMR | default | 22,528 | 3 / 9 | 5.07e-07 | 717.5 | 579.07 | 3.45 / 3.46 | 278.47 / 290.47 |
| LSMR | tight | 22,528 | 3 / 9 | 5.07e-07 | 1251.0 | 537.37 | 2.14 / 2.14 | 278.54 / 290.55 |

### Coupled fields

| Method | Cap | Planned | Work | Relative residual | Setup | First | Warm wall / CPU | Setup / peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CG | default | 589,824 | 147 / 297 | 4.94e-06 | 1397.4 | 941.64 | 269.75 / 224.83 | 274.66 / 286.71 |
| CG | tight | 589,824 | 147 / 297 | 4.94e-06 | 1323.9 | 934.05 | 252.53 / 205.32 | 274.68 / 286.75 |
| Split | default | 17,465,824 | 137 / 277 | 2.04e-06 | 1062.9 | 1075.00 | 361.99 / 280.81 | 274.59 / 299.84 |
| Split | tight | 1,867,776 | 137 / 277 | 2.04e-06 | 1295.9 | 1023.98 | 393.40 / 313.66 | 274.64 / 294.02 |
| Schur | default | 17,465,824 | 13 / 29 | 7.88e-07 | 813.4 | 706.47 | 73.25 / 73.26 | 274.59 / 299.11 |
| Schur | tight | 1,867,776 | 13 / 29 | 7.88e-07 | 1010.5 | 485.87 | 83.04 / 82.68 | 274.64 / 294.11 |

### Masked diffusion

| Method | Cap | Planned | Work | Relative residual | Setup | First | Warm wall / CPU | Setup / peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CG | default | 1,310,720 | 290 / 291 | 9.83e-09 | 4.6 | 125.89 | 108.47 / 108.11 | 245.13 / 249.69 |
| CG | tight | 1,310,720 | 290 / 291 | 9.83e-09 | 3.3 | 129.52 | 128.50 / 128.10 | 245.14 / 249.82 |
| Jacobi | default | 1,441,792 | 286 / 287 | 9.56e-09 | 4.1 | 196.35 | 153.52 / 153.34 | 245.16 / 249.97 |
| Jacobi | tight | 1,441,792 | 286 / 287 | 9.56e-09 | 2.8 | 215.78 | 144.86 / 144.53 | 245.14 / 249.95 |
| Two levels | default | 3,359,232 | 24 / 73 | 8.61e-09 | 2.8 | 60.09 | 38.58 / 38.58 | 245.16 / 256.39 |
| Two levels | tight | 3,359,232 | 24 / 73 | 8.61e-09 | 2.5 | 83.12 | 58.41 / 58.39 | 245.11 / 256.46 |

## Equations and budgets

**Square coil consistency.** Use the [16 × 16 calibration](square-mri-solvers.md#nonsymmetric-coil-consistency)
with ridge 0.01 and require relative residual at most 1e−5 against the
physical-shift equation on the 160 missing samples. Verify zeros on the
other sites. All solvers start at zero. Explicitly request GMRES restart
8 by default and 4 under 132,672 bytes. This is a stated algorithm change.
The solver never shortens a pinned restart to meet a budget. LSQR and LSMR have
different stopping criteria from GMRES. In a pilot LSMR stopped at a
2e−6 normal tolerance with equation residual 1.058e−5. Requiring 1.5e−6
instead made LSQR miss convergence. Use 2e−6 for LSQR and 1.9e−6 for
LSMR and check the same original equation for all three.

**Rectangular SENSE.** Use the [ill-conditioned 16 × 16 acquisition](solver-decisions.md#structural-checks-and-reconstruction-error)
with three nearly parallel maps, alternate lines and damping 0.01.
Require relative damped normal residual at most 1e−6 against an
independent Fourier matrix. The 32,768-byte cap reduces the direct
alias panel from 128 to 26 sites. The iterative methods fit without
retuning. Equal residual targets do not guarantee equal image errors.

**Coupled fields.** Use [three fields and six contrasts](field-split.md)
on a 64 × 64 grid with damping 0.2. Compare plain CG, an independent
field split and Schur scaling. Require relative normal residual at most
1e−5 with a separate PyTorch FFT and full complex mixing. The cap of
1,867,776 bytes retains the solution vectors and factors while reducing
the setup tile from 4,096 to 375 sites.

**Masked diffusion.** Use [64 × 64 closed edges](screened-poisson.md)
with a hole and shift 0.001. Check the fine equation at relative
tolerance 1e−8 with explicit pairs of active neighbors, and verify zero
inactive entries. The tight cap of 3,359,232 bytes exactly fits the
cycle including coarse assembly. An explicit two-level request below
that threshold must fail. The [budget tests](../../src/tests/test_screened_poisson.py)
also exercise automatic fallback to plain CG.

## Reproduce

Use the [native CPU environment](solver-acceptance.md#reproduction-and-delivery-gates)
with the GMRES entry point and choose an available core. Run in Bash
from the repository root.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_JIT=0 MRLANG_WISDOM=0
python -m pytest -q src/tests/test_{square_mri,rectangular_mri,field_split,screened_poisson}.py
taskset -c 4 python src/tests/bench_solver_peaks.py > /tmp/solver-peaks.jsonl
```
