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

Supply one leading acquisition axis and a fixed dense Mix or its adjoint.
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
