# mrlang Python frontend (work in progress)

```python
import mrlang as mr

C = mr.Multiply(maps, ishape=maps.shape[1:])       # image -> coil images
F = mr.FFT(maps.shape, axes=(-2, -1), centered=True)
M = mr.Multiply(mask, ishape=maps.shape)
A = M @ F @ C

y = A(x); g = A.H(y); z = A.N(x)    # differentiable PyTorch calls
print(A.N.plan("cuda"))             # what runs, fused or not
```

Kernels are compiled **ahead of time**, by `tools/build_kernels.py`, per
operator *form* (which operators, of which ranks, composed how) and for any
sizes. The package loads `mrlang/_kernels/{runtime,kernels}_{cpu,cuda}.so`
and contains no compiler.

- A composition in the catalog runs as one fused kernel.
- Any other composition runs as a sequence of the kernels of its factors;
  `plan()` says so. Nothing is compiled on the user's machine.
- `MRLANG_JIT=1` is the explicit opt-in to compile a missing form locally
  (needs LLVM 18), into a cache bounded by `MRLANG_CACHE_KERNELS` files.
- Centered FFTs over even sizes have centering and scaling folded into the
  neighbouring passes. Odd sizes use a slower general kernel on CPU and do
  not run on CUDA yet.

Run the tests with `PYTHONPATH=src python -m pytest src/tests`.
The `_kernels` libraries in the repository are for Linux x86-64 (glibc 2.17+).
