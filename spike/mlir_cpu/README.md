# MLIR spike: one operator from MLIR to CPU, called from torch

The smallest end-to-end test of the planned architecture. The operator is
`Diagonal(a) @ Diagonal(b)` on complex64 data, with its adjoint.

```
gen_mlir.py        Python stand-in for the frontend: one linalg.generic per diagonal
   |  mlir-opt --linalg-fuse-elementwise-ops        (4 generics -> 2: one loop per function)
   |  mlir-opt bufferize + lower to the LLVM dialect (writes into the caller's buffer)
   |  mlir-translate, clang -O3
build/libmrlang_spike.so   exports mrlang_diag_chain_apply / _adjoint, depends on libc only
   |
mrlang_spike.py    ctypes call on torch data pointers + torch.autograd.Function
```

Run:

```sh
./build.sh                      # needs mlir-opt, mlir-translate, clang (LLVM 18 used)
python -m pytest spike/mlir_cpu  # needs torch
python spike/mlir_cpu/bench.py
```

## What it shows

- **Fusion comes from the compiler.** The two diagonals are written as two
  operations; MLIR's linalg fusion turns them into one loop with no
  intermediate array. This is bartorch's "fused element-wise kernel"
  strategy, generated instead of hand-written.
- **No compiler on the user's machine.** MLIR runs at build time. The
  shared library has no LLVM, MLIR, OpenMP or C++ runtime dependency.
- **Torch interop without libtorch.** Contiguous complex64 tensors cross by
  pointer with no copy. Gradients, including second order, match PyTorch's
  for a complex-valued loss (`test_spike.py`).

Timings on the 4-core x86-64 cloud machine used for the spike (best of 7,
8.2 million complex64 elements; indicative only):

| | time |
| --- | --- |
| PyTorch `a * (b * x)`, 1 thread | 58 to 63 ms |
| MLIR fused kernel, 1 thread | 34 to 37 ms |
| PyTorch, 4 threads | 20 to 25 ms |
| MLIR fused kernel on 4 slabs (thread pool) | 5.6 to 8 ms |

## What it does not show

- No custom `mri` dialect and no C++ compiler driver: the MLIR is emitted as
  text by a Python script and lowered with the stock `mlir-opt` tool.
- CPU on Linux x86-64 only. No GPU target, no Windows or macOS build.
- No runtime (JIT) compilation. Everything is ahead of time.

## Findings for the design

1. `complex.mul` in LLVM 18 lowers to C99 NaN-recovery code that needs the
   `math` dialect and is slow. The frontend spells complex products out on
   real and imaginary parts instead.
2. A dynamic `memref` with the default layout ignores the descriptor's
   offset field, so a slab is passed by shifting the pointer.
3. Parallelism is done outside the generated code (slabs on a thread pool).
   MLIR's own OpenMP lowering was not used: it targets the LLVM OpenMP
   runtime, while bartorch's notes say PyTorch ships GNU libgomp on Linux,
   and a second OpenMP runtime in the process is what bartorch works to
   avoid. This was not tested here.
4. `eliminate-empty-tensors` before bufferisation is what removes the
   output temporary; without it the fused loop writes to a fresh buffer
   and copies.
