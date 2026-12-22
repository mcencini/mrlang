# Spike 2: Cartesian SENSE through the compiler

`A = M F C` (coil maps, centered unitary FFT, sampling mask) is written once
in the `mri` dialect ([`sense.mlir.in`](sense.mlir.in)). The forward, adjoint
and normal operators are all derived from that one description, compiled to a
shared library, and called from PyTorch with gradients.

```
./build.sh                       # needs build/compiler/mrlang-opt, LLVM 18
python -m pytest -q .            # 21 tests against plain PyTorch
python bench.py
```

A prebuilt library for Linux x86-64 (glibc 2.17 or newer, AVX2) is in
`prebuilt/`, so the tests run without LLVM.

## What the compiler does

Operators now carry a type, `!mri.linop<domain -> codomain>`, and
compositions are checked when they are written
(`compiler/test/test_verifier.py`).

| step | what happens |
| --- | --- |
| algebra | `adjoint(compose(M, F, C))` becomes `compose(C^H, F^H, M^H)`; products are flattened |
| lowering | every multiply is one `linalg.generic`; the adjoint of the coil multiply is a reduction over coils; the FFT is an `mri.fft_kernel` |
| centering | with static even sizes, the centered FFT is a plain FFT between two sign modulations, and the 1/sqrt(N) scale goes into the first |
| fusion | modulations, coil maps and mask merge with their neighbours |
| buffers | passes overwrite intermediates nobody else reads; the FFT runs in place |

Result for the normal operator `A^H A` at 8 x 256 x 256: **three passes over
the data and two plain FFTs, with one coil-stack temporary**. Written by hand
in PyTorch it is about ten passes, four of them `fftshift` copies. The
forward operator needs no temporary at all: it works in the caller's output.

When sizes are not known to the compiler (the second variant in the library)
centering and scaling cannot be folded, and the FFT kernel does them. The
runtime counts those calls and a test asserts the count, so a missed folding
is visible, not silent.

## Results

All on the 4-core cloud machine, one run, best of 15. mrlang runs on **one
thread**; threading is the next step.

| size | mrlang, 1 thread | PyTorch, 1 thread | PyTorch, 4 threads |
| --- | --- | --- | --- |
| 8 x 256 x 256 (sizes known, folded) | 5.5 ms | 15.6 ms | 6.9 ms |
| 8 x 250 x 250 (sizes unknown) | 13.8 ms | 13.5 ms | 6.7 ms |
| 32 x 320 x 320 (sizes unknown) | 98.7 ms | 135.2 ms | 42.0 ms |

The middle row shows what the folding is worth: without it the runtime's
generic centering loop eats the whole gain. That argues for compiling per
shape (as bartorch plans per shape), or for emitting the folded passes with
sizes read at run time.

## Limits

- On CUDA only the size-specialised variant runs (the runtime FFT there does no centering).
- Single-threaded.
- The model is written by hand in MLIR; the Python frontend comes next.
- FFT is pocketfft (BSD-3-Clause), vendored in `third_party/pocketfft`.
