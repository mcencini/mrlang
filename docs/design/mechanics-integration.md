# Spatial regularization and finite-strain equilibrium on CPU

For a sequence of noisy load measurements, when is it worth retaining the
last displacement? [This benchmark](../../bench/mechanics_integration.py)
compares zero initial displacement with passing the previous solution as
`x0`. Both paths recompute the regularized load, displacement and reaction
on every frame. They run forward only in double precision, without tuning,
under the same `mr.memory("128MiB")` allowance.

## Reproduce

From the repository root with the CPU library and compiler built, run on
one available Linux core (here core 2).

```bash
export MRLANG_JIT=1 MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src" MRLANG_OPT="$PWD/build/compiler/mrlang-opt"
taskset -c 2 python -m bench.mechanics_integration
taskset -c 2 python -m pytest -q bench/test_mechanics_integration.py
```

The two load components share a complex array on a 32 × 32 grid.
`mr.cg` starts at zero and solves `(I + GᴴG)z = data` with periodic
`mr.Gradient` scales 0.7 and 0.4. The real and imaginary parts drive
a [neo-Hookean equilibrium](grid-finite-strain.md) with spatially varying
shear modulus and shift 3. Forward differences clamp the last row and
wrap columns, with spacings 0.9 and 1.1. Both components on the first
row are fixed at zero. All solves target relative residual 1e-9.

A shared first frame seeds both paths. The order alternates on the next
eight frames. Frames 1–4 move a smooth load and refresh the additive
noise. Frames 5–8 keep the noise and drift by 0.0002 per frame across
a domain of width 2. These two examples vary motion and noise together.

## Measurement

Wall time excludes imports, synthetic input generation, independent checks
and instrumented replay. The first call uses a fresh JIT directory.
The compiler subtotal measures library builds inside that call. Warm
calls include both solvers and their built-in checks. Each replay checks
bitwise agreement and counts Newton corrections and tangent applications,
subtracting the explicit residual check for each correction.

Live storage sums distinct tensor allocations visible at PyTorch operation
boundaries during replay, including the input, material, constraints,
any retained displacement and outputs. This can miss native scratch,
allocator overhead and allocations internal to a single operation. The
library allowance only constrains budget-aware code. Process peak RSS
includes both paths, imports, replay and validation.

## Results

[Raw run](data/mechanics-integration.jsonl) on a shared Xeon Platinum
8573C, PyTorch 2.16.0+cpu, one thread, code based on `0afbda39`.
Setup took 1.87 ms and the first call 1626 ms, including 898 ms across
four builds. No warm builds occurred. All frames used 16 smoothing
iterations. The table gives medians over four frames per row and
the inner CG count for each Newton correction.

| Load | Start | Smooth ms | Equilibrium ms | Total ms | Inner CG |
| --- | --- | ---: | ---: | ---: | --- |
| Moving | Zero | 12.1 | 1010 | 1022 | 25, 27 |
| Moving | Previous | 10.7 | 1216 | 1227 | 28, 27 |
| Slow drift | Zero | 7.7 | 1156 | 1164 | 25, 27 |
| Slow drift | Previous | 7.5 | 367 | 375 | 23 |

Reuse saved one Newton correction on slow drift. On the moving sequence
both starts took two corrections and reuse cost three more inner iterations.
Contention on the shared machine, including other CPU tests, limits timing
comparisons. These are small synthetic examples, with no general speed
or branch uniqueness guarantee.

Both paths reached 594,040 live bytes. The reuse path holds a 16,384-byte
displacement across frames while the zero path allocates a starting field
inside the call. Whole-process peak RSS was 343,683,072 bytes.

Independent periodic differences gave a maximum relative smoothing
residual of 8.94e-10. Differentiating a separate scalar neo-Hookean
energy with explicit differences gave a maximum relative free force
residual of 1.05e-11 and absolute reaction error below 2.47e-16.
Fixed displacements were exactly zero and the minimum deformation
determinant exceeded 0.998. The two starts agreed to within 8.13e-12
in relative displacement norm. The 8 × 8 test also checks the periodic
Fourier inverse and detects a reversed reaction or scaled displacement.
