# Wheels

A wheel is the Python package in `src/mrlang` plus libraries built ahead of
time, one wheel per platform. Installing it needs PyTorch and no compiler.

| Target | CPU levels | NVIDIA | Where its libraries are built |
| --- | --- | --- | --- |
| `linux-x86_64` | x86-64, v3, v4 | yes | kernels on Ubuntu, NUFFT in manylinux_2_28 |
| `linux-aarch64` | armv8-a | not yet | kernels on x86-64, NUFFT in manylinux_2_28 |
| `macos-arm64` | apple-m1 | none | x86-64 Linux (cross) |
| `windows-x86_64` | x86-64, v3, v4 | not yet | kernels on Linux, NUFFT with MSYS2 clang |

The repository holds no compiled library: `tools/fetch_libraries.py` brings
main's into a checkout, and the `tests` workflow builds the processor's from the commit
it tests. Which kernels are built follows from the sources alone, never from the
libraries that lie in the package (`every_form_is_there` in tools/build_kernels.py).

The `wheels` workflow builds them from source and runs the tests of the installed wheel
on each platform. It runs for every push to `main`, and for a pull request only with
the label `wheels` (Linux x86-64) or `all-platforms`. Nothing is published.

macOS is outside the main matrix, as it is kept from blocking elsewhere in the
pulserver projects: `macos-wheel` and `macos-test` are jobs of their own that
nothing waits for, and their failure does not fail the run. Look at them
separately before relying on the macOS wheel.

## Nothing but pip

Installing needs no system package manager, no compiler and no admin rights.
`tools/check_deps.py` fails the workflow if a library in a wheel names a
dependency outside this table.

| Library | Linux | macOS | Windows |
| --- | --- | --- | --- |
| C library | glibc 2.28 or newer (the OS) | libSystem (the OS) | Universal C Runtime (part of Windows 10+) |
| C++ library | inside each module | the OS's | inside each module |
| Exception unwinder | system libgcc_s.so.1, shared across modules | the OS's | system runtime |
| OpenMP | torch's libgomp | torch's libomp | torch's libiomp5md |
| FFT, NUFFT | inside the wheel; torch's oneMKL on Intel | inside the wheel | inside the wheel; the `mkl` extra on Intel |

With an NVIDIA card (Linux x86-64), opened at run time:

- the CUDA runtime is linked into the modules;
- cuFFT is the one torch's CUDA build installs through pip (`nvidia-cufft-*`);
- `libcuda.so.1` comes with the NVIDIA driver. This is the one thing pip cannot
  install, as for torch itself.

Two things are not in the wheel and are not needed to use it: `MRLANG_JIT=1`
needs LLVM 18, and building mrlang from source needs MLIR 18. There is no
source distribution.

## By hand

```sh
python tools/build_kernels.py --target macos-arm64 build/libs
python tools/build_nufft.py --target macos-arm64 build/libs
python tools/build_wheel.py --target macos-arm64 build/libs     # into dist/
python tools/check_wheel.py                                     # where installed
```

## Three wheels on Linux x86-64

The libraries for NVIDIA cards (`*_cuda.so`) are a wheel of their own,
`mrlang-cuda` (src/cuda/, some 87 MB), which `pip install mrlang[cuda]` installs, and
which brings the generated kernels and callbacks as a third,
`mrlang-cuda-lines` (src/cuda_lines/, some 80 MB): together they pass PyPI's 100 MB a
file.  It is
bartorch's arrangement (src/cuda/ there), with one package where bartorch has
one per CUDA major: none of the libraries names a CUDA library to the linker,
the CUDA runtime is linked in statically and cuFFT is opened at run time,
whichever of 10, 11 or 12 torch brought.  `_runtime.kernel_path` finds a
library beside mrlang's own or in those packages, which have to be of the same
version.  `tools/build_wheel.py` builds all three and refuses a wheel over the limit.

## Adding a compiled library

A hand-written C++ module with OpenMP (`runtime/cpu/<name>.cpp`, and
`runtime/cuda/<name>.cu`) is added to `MODULES` in `tools/build_modules.py`
and to the file stems `build_wheel.py` requires; every platform then builds it.

`lines_cuda.so` (tools/build_lines.py) is built in two stages: the job that
has LLVM 18 writes the kernels' CUDA C++ (`--emit`), and in the manylinux
image `lines-linux-shares` compiles it on six machines (`--units`, `--share`),
some two hours on one, and `lines-linux` links what they made.  With each kernel in two kinds (64 and
96 registers a thread) it has 159 MB (2026-12-25), and a wheel with it 109 MB, more than
PyPI takes. So the wheel holds `lines_cuda.so.xz` (tools/pack_library.py, 7 MB); it is
unpacked at first use, once, in 0.7 s, beside itself or in the user's cache folder.  `lines_cuda.so.from` beside it says which
packed file it came with, by hash: a library left from an earlier commit is replaced,
whatever its time (`src/mrlang/_packed.py`).  Times decided this before, and a folder
copied with `cp -r` on 2026-12-25 kept its old kernels beside the new packed ones.
`build_lines.py` and `pack_library.py` write that file for a library built here; one
copied in by hand is moved to `lines_cuda.so.unknown`, with a warning.

Its CPU form, `lines_cpu_<level>` (`--host`), is built for every platform from
the zero-filled forms alone: on Linux by `lines-host` in the manylinux images,
on Windows by `modules-windows`, and for
macOS by the cross build. The Linux and Windows jobs compile the sources the
`kernels` job wrote.

`rewrite_cpu.so` (tools/build_rewriter.py) holds the compiler's rules for
products: MLIR's rewriter without code generation, one library for all
instruction levels, 3.1 MB. It is linked from conda-forge's static MLIR 18 with
conda-forge's compiler and sysroot, needs glibc 2.17 and nothing else, and
exports one function. `rewriter-linux` builds it, `rewriter-macos` with Apple's compiler and
`rewriter-windows` with Visual Studio's, each from the same packages.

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
  the other fetched dependencies, and that of the DUCC0 in `third_party`.

The kernels are not built by cibuildwheel, unlike those packages' libraries:
they need MLIR 18, which the manylinux images do not have.
