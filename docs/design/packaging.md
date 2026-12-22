# Wheels

A wheel is the Python package in `src/mrlang` plus libraries built ahead of
time, one wheel per platform. Installing it needs PyTorch and no compiler.

| Target | CPU levels | NVIDIA | Where its libraries are built |
| --- | --- | --- | --- |
| `linux-x86_64` | x86-64, v3, v4 | yes | x86-64 Linux |
| `linux-aarch64` | armv8-a | not yet | kernels on x86-64, NUFFT on ARM64 |
| `macos-arm64` | apple-m1 | none | x86-64 Linux (cross) |
| `windows-x86_64` | x86-64, v3, v4 | not yet | x86-64 Linux (cross) |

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

## How cross-building works

`mrlang-opt` produces LLVM IR that does not depend on the platform; `clang-18`
emits objects for each target and zig, which carries every platform's C
library stubs, links them. Differences between platforms:

- **Windows** DLLs cannot leave symbols undefined, so kernel libraries are
  linked against the import library of the runtime of the same level.
- **OpenMP**: compiled code owns no threads and uses PyTorch's pool. On Linux
  it enters through `GOMP_parallel`; PyTorch's runtime on macOS (libomp) and
  Windows (libiomp5md) is entered through `__kmpc_fork_call`.
- **FINUFFT** is compiled with zig and an `omp.h` from `libomp-18-dev`, and
  linked without an OpenMP runtime.
