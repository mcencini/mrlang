# Sharing factors across independent CPU acquisitions

```python
import mrlang as mr
import torch

w = torch.randn(10, 6, 16, 16, dtype=torch.complex64)
a = mr.Mix(w, (6, 16, 16))
data = torch.randn(12, *a.oshape, dtype=w.dtype)
fits = mr.solve_many(mr.LeastSquares(a, data, damp=3), memory="4MiB")
for fit in fits:
    print(fit.x.shape, fit.result.reason, fit.result.normal_residual)
```

Supply one leading acquisition axis. Automatic and direct solves require
a fixed dense Mix, its adjoint or [local packed blocks](packed-solve.md).
A single global triangle stays matrix-free even with several right sides.
Explicit CG, LSQR and LSMR also accept
other paired CPU encodings, including Cartesian SENSE.
Each acquisition minimizes its own squared residual plus the common
squared damping times image power. No operator acts along the new axis.
Use ordinary single solves for implicit derivatives. This interface
rejects tracked data and weights, including forward tangents.

For multiple acquisitions under latency selection, an eligible direct
solve uses the leading axis as independent right sides of the same
[local factors](mix-budget.md). There is no factor cache across calls.
The result is a tuple of decisions, with disjoint views of shared output
storage. Every item must pass the normal residual test against its own
initial adjoint norm. This extra grouped check takes one encoding and
two adjoint applications. Failure raises even when the aggregate passed.
Shared decisions repeat the group application counts and space estimate.

Iterative pins keep distinct recurrences and stopping tests. Memory
optimization uses independent solves. A shared direct attempt that cannot
fit retries independently while keeping the requested method and precision.
A numerical refusal during factorization allows independent solver
selection only without pins. Refusals record that attempt. In a retry,
counts and space describe the independent solves, including space for
the other returned images. The budget excludes operator scratch, library
workspace and caller inputs. No intermediate batch sizes are searched.

## CPU experiment

Run with the CPU libraries configured from the repository root.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MRLANG_JIT=0 \
MRLANG_WISDOM=0 taskset -c 0 python src/tests/bench_many_solve.py
```

One shared Xeon Platinum 8573C worker, torch 2.16.0+cpu. The benchmark
uses the shape above, two warmup pairs and eight alternating pairs per
count. Median milliseconds include setup and all residual checks.

| Acquisitions | Separate solves | solve_many | Faster pairs for solve_many | Planned KiB for solve_many |
|---:|---:|---:|---:|---:|
| 1 | 3.90 | 4.11 | 3/8 | 1056 |
| 4 | 15.35 | 11.50 | 5/8 | 2488 |
| 12 | 47.19 | 27.76 | 8/8 | 3192 |

Each separate solve modeled 1056 KiB before retaining previous answers.
The grouped solves factor 256 matrices once per sequence instead of
once per acquisition. Independent complex128 products on the final
pair of each size found relative normal residuals below 1.23e-7.
These shared-host timings vary with system load. The four-acquisition
advantage was less consistent than the twelve-acquisition result.

## Explicit recycled CG

For related acquisitions with a common paired CPU encoding and positive
damping, request a projected start explicitly.

```python
fits = mr.solve_many(mr.LeastSquares(a, data, damp=3),
                     method="recycled_cg", recycle=2, check=1, iters=300)
for fit in fits:
    print(fit.recycling, fit.result.iterations, fit.result.normal_residual)
```

This is initial-guess recycling. Each correction still runs ordinary
native CG on the original damped normal. With damping d and encoding A,
keep pairs (v, Av) orthonormal in the inner product of [Av, d v]. Project
[b, 0] onto that space, giving the image start Σ v (Av)ᴴ b. Recompute
g = Aᴴ(b − Ax) − d²x in the original problem and correct by solving
(AᴴA + d²I) δ = g. Use the original tolerance times ‖Aᴴb‖ throughout.
Recheck the returned image even when no correction was needed. A miss
raises with the acquisition index. This cannot silently accept the
residual of the projected problem.

The [implementation](../../src/mrlang/_recycled_cg.py) keeps complex128
pairs, orthogonalizes twice and skips directions whose remaining norm is
at most 32 float32 epsilons times their original norm. It evicts the
oldest pair at capacity and releases the space after the last acquisition.
The requested capacity k is between one and the smallest of 32, the
number of image elements and the acquisition count minus one. For image
and sample sizes I and S in complex64 bytes and m acquisitions, the
solver reserves m I + (2 k + 10)(I + S) bytes. This includes outputs,
k pairs and a conservative work allowance. Operator scratch, library
allocations and inputs are outside this reservation. No persistent cache,
trainable tensors, separate precision choices or varying operators are
supported. A change to versioned weights invalidates the call.

Inspect each decision's `recycling` fields for the limit, rank used,
basis action and projected normal residual before correction. Work counts
include projection checks. For single solves `preconditioner` reports
the active scaling when selected. Both fields are appended to the
decision tuple. Use named access if previously unpacking seven entries.
[Other methods](solver-decisions.md#admission-and-failure) retain their
own gauge, restart and breakdown contracts. Automatic selection never
enables recycling.

### Reuse measurements

The [independent check](../../src/tests/test_recycled_cg.py) compares
six acquisitions with a complex128 Fourier matrix, including zero and
tiny loads. On a 16 × 16 three-coil problem the number of forward plus
adjoint applications went from 48 to 32 on related inputs, but **54 to
64** on unrelated ones. A two-direction start is a poor default there.

On a masked 64 × 64 six-coil problem we deliberately formed six loads
from two signals. Plain CG took 60 iterations each. Recycling took
60, 60, 0, 0, 0, 0. Products fell from 738 to 260. The largest relative
original normal residual in the comparison was below 4.67e-6 at a
common tolerance of 1e-5. This favorable case depends on the span.

The [process benchmark](../../src/tests/bench_recycled_cg.py) used one
Linux process per row with JIT disabled. Setup includes signal synthesis
after imports, then the first solve and the median of nine warm solves.
RSS is the process high-water mark including imports. The two columns
show it after setup and at the end. Exact caps use the planned solver
bytes below. The CPU solver library in this development build used
unoptimized solver wrappers. Timings are local observations.

| Method | Cap | Planned bytes | Setup ms | First ms | Warm ms | Setup KiB | Peak KiB |
|---|---|---:|---:|---:|---:|---:|---:|
| CG | default | 491520 | 710.92 | 165.10 | 136.92 | 295520 | 297376 |
| CG | exact | 491520 | 705.99 | 154.16 | 130.42 | 295556 | 297412 |
| Recycled | default | 3407872 | 698.85 | 74.70 | 60.79 | 295516 | 299364 |
| Recycled | exact | 3407872 | 682.84 | 95.63 | 62.44 | 295516 | 299420 |

With the [CPU environment](solver-acceptance.md#reproduction-and-delivery-gates)
and a free CPU core, run from the repository root in Bash.

```bash
python -m pytest -q src/tests/test_{many_solve,recycled_cg}.py
taskset -c 2 python src/tests/test_recycled_cg.py
export MRLANG_JIT=0 MRLANG_OPT=/missing/opt
for args in 'cg' 'cg --memory 491520' 'recycled_cg' 'recycled_cg --memory 3407872'
do
    taskset -c 2 python src/tests/bench_recycled_cg.py $args
done
```
