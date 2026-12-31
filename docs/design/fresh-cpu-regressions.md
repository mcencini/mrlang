# CPU development regressions across the public APIs

The [development cases](../../src/tests/test_fresh_cpu.py) use local generators
with seeds 98301–98350 and explicit dense references. All inputs are synthetic.
The 17 cases passed on Linux x86-64-v4 with Python 3.12.14, PyTorch 2.16.0+cpu
and the native CPU runtime built against revision `6a439810` using LLVM 18.1.8.
Run from the checkout with the native CPU libraries installed or point
`MRLANG_KERNELS` at their directory.

```sh
PYTHONPATH=src MRLANG_JIT=0 MRLANG_WISDOM=0 MRLANG_HALVES=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q src/tests/test_fresh_cpu.py
```

| Cases | What the check exercises | Independent reference and acceptance |
|---|---|---|
| 6 | CG on one to three randomly weighted periodic shifts, real and complex, 1×3 through 5×7, transposed slices | Explicit permutation matrices and a double precision shifted solve. Absolute tolerance 4e-6 and relative tolerance 2e-5. |
| 3 | Strided data and transposed rectangular mixing matrices with 3, 5 or 7 unknowns | Augmented complex128 QR. Automatic, direct, CG, LSQR and LSMR must all converge within 2e-5 absolute and 6e-5 relative tolerance, honor explicit methods and reject a one-byte budget. |
| 3 | Two checkpointed CG steps through trainable real gains, complex mixing and complex data | Project the shifted normal equation onto the first two Krylov directions. Compare image, gradients and joint Hessian product at 6e-5 absolute and 3e-4 relative tolerance. Check that mutating the gain before backward raises. |
| 2 | BF16 coils and gains on strided 2D and 3D images | Complex128 pointwise products. The measured norm error must satisfy the reported bound with 1e-6 slack per unit input norm. Both weights must fit half the original payload. A zero error allowance must reject that budget. |
| 3 | Periodic gradient normal on odd grids including a singleton axis | Explicit complex128 incidence matrices. Absolute tolerance 2e-6 and relative tolerance 2e-5. |

These are numerical API checks with JIT disabled. They allow the package's
ordinary CPU fallbacks. They do not measure throughput or prove which kernel
ran. The [complete phase and relaxation runs](phase-response.md) report
end-to-end derivative timing and host memory, and the
[stencil reconstruction comparison](stencil-mri.md) covers generated code.
