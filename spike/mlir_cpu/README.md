# MLIR spike: one operator from MLIR to CPU and CUDA, called from torch

The smallest end-to-end test of the planned architecture. The operator is
`Diagonal(a) @ Diagonal(b)` on complex64 data, with its adjoint.

```
compiler/test/diag_chain.mlir   the operator in the mri dialect (diagonal, compose, adjoint, apply)
   |  mrlang-opt --canonicalize            adjoint pushed to the leaves
   |  mrlang-opt --mri-lower-to-linalg     one linalg.generic per diagonal (4 in total)
   |  mrlang-opt --linalg-fuse-elementwise-ops   one loop per function (2 in total)
   |  bufferize + lower to the LLVM dialect       writes into the caller's buffer
   |  mlir-translate, clang -O3
build/libmrlang_spike.so   exports mrlang_diag_chain_apply / _adjoint, depends on libc only
   |
mrlang_spike.py    ctypes call on torch data pointers + torch.autograd.Function
```

The adjoint kernel is not written anywhere: the test file says
`mri.adjoint` of the composition and the compiler derives it.

Run:

```sh
cmake -G Ninja -S compiler -B build/compiler -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
cmake --build build/compiler    # builds mrlang-opt (LLVM/MLIR 18 used)
spike/mlir_cpu/build.sh         # needs mlir-translate and clang as well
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

## NVIDIA

The same `diag_chain.mlir` is also compiled for NVIDIA cards
(`build/libmrlang_spike_cuda.so`): the fused loop is tiled into blocks of 256
threads, outlined as a GPU kernel and written as PTX by LLVM's own NVPTX
backend. No CUDA toolkit is used to build it. The library embeds the PTX and
MLIR-generated host code that launches it through `runtime/cuda/driver.c`, about
150 lines over the CUDA driver API (`libcuda.so.1`, loaded with `dlopen`).
Its entry points have the same names and signatures as the CPU library, so
the Python side only passes device pointers instead of host pointers.

**Status: verified on an RTX 4060 Laptop** (WSL2, openSUSE Leap 15.4,
glibc 2.31, driver 610.74, torch 2.14.1+cu130, commit `81189ad`):
`python check_device.py` passes all ten checks and pytest passes 12 of 12 on
CPU and CUDA. On the card the checks are values (9.9e-08), adjoint, gradient,
a launch counter (so a silent CPU fallback cannot pass), ordering against
interleaved PyTorch work, and timing: 1.66 ms against 2.16 ms for PyTorch on
8.2 million samples, one run, indicative only.

Design choices to revisit: kernels run on the default stream (PyTorch's
default too, so no synchronisation is needed, but not bartorch's two-stream
scheme); the driver compiles the PTX at first use and the module is cached
per process, assuming one context; Linux only (`dlopen`).

## What it does not show

- The `mri` dialect (`compiler/`) has four ops and an untyped `!mri.linop`:
  no shapes, no domain and codomain, no encoding form yet.
- No Python frontend emits the dialect; the input is a hand-written `.mlir`
  file.
- No lit/FileCheck tests for the compiler; it is exercised through this
  spike's build and tests only.
- Linux x86-64 only (CPU and NVIDIA). No Metal, AMD or Intel GPU target, no
  Windows or macOS build.
- No runtime (JIT) compilation. Everything is ahead of time.

## Findings for the design

1. `complex.mul` in LLVM 18 lowers to C99 NaN-recovery code that needs the
   `math` dialect and is slow. The lowering pass spells complex products out on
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
5. Reading output sizes from an intermediate result (`tensor.dim` of the
   previous generic) gives it a second use and silently blocks fusion. The
   lowering reads sizes from the input of the whole `mri.apply` instead.
   This is the "silent fallback" risk bartorch documents, met on day one:
   the result was correct with four loops instead of two.
