# Wheels

A wheel is the Python package in `src/mrlang` plus libraries built ahead of
time, one wheel per platform. Installing it needs PyTorch and no compiler.

| Target | CPU levels | NVIDIA | Where its libraries are built |
| --- | --- | --- | --- |
| `linux-x86_64` | x86-64, v3, v4 | yes | kernels on Ubuntu, NUFFT in manylinux_2_28 |
| `linux-aarch64` | armv8-a | not yet | kernels on x86-64, NUFFT in manylinux_2_28 |
| `macos-arm64` | apple-m1 | none | x86-64 Linux (cross) |
| `windows-x86_64` | x86-64, v3, v4 | not yet | kernels on Linux, NUFFT with MSYS2 clang |

The `wheels` workflow builds them from source (the libraries committed in
`src/mrlang/_kernels` are not used) and runs the tests of the installed wheel
on each platform. Pull requests build Linux x86-64 only, unless they carry the
`all-platforms` label. Nothing is published.

## By hand

```sh
python tools/build_kernels.py --target macos-arm64 build/libs
python tools/build_nufft.py --target macos-arm64 build/libs
python tools/build_wheel.py --target macos-arm64 build/libs     # into dist/
python tools/check_wheel.py                                     # where installed
```

## Adding a compiled library

A C++ module with OpenMP gets a `tools/build_<name>.py` like
`build_low_rank.py`, which takes `--target` and its compilers from
`tools/toolchain.py`; add the script to the module steps of the workflow and
the file stem to the list `build_wheel.py` requires.

## How cross-building works

`mrlang-opt` produces LLVM IR that does not depend on the platform; `clang-18`
emits objects for each target and zig, which carries every platform's C
library stubs, links them. Differences between platforms:

- **Windows** DLLs cannot leave symbols undefined, so kernel libraries are
  linked against the import library of the runtime of the same level.
- **OpenMP**: compiled code owns no threads and uses PyTorch's pool. On Linux
  it enters through `GOMP_parallel`; PyTorch's runtime on macOS (libomp) and
  Windows (libiomp5md) is entered through `__kmpc_fork_call`.
- **FINUFFT** on Windows and macOS is compiled with clang against `omp.h` and
  linked against a stub of PyTorch's runtime
  (`runtime/compat/libiomp5md.def`).

## Taken from the other packages

- From bartorch: the Windows toolchain (MSYS2 CLANG64), the OpenMP stubs and
  their symbol list, the manylinux_2_28 image.
- From bartorch and blochsim: the CUDA 12.6 toolkit recipe.
- mlx-nufft is pure Python on MLX, so it has no native build to reuse.

- License notices in the wheel follow bartorch's list
  (`pyproject.toml` `license-files` and the end of `cmake/finufft.cmake`):
  FINUFFT's LICENSE and NOTICE, DUCC0's BSD-3-Clause notice, the licenses of
  the other fetched dependencies, and pocketfft's.

The kernels are not built by cibuildwheel, unlike those packages' libraries:
they need MLIR 18, which the manylinux images do not have.
