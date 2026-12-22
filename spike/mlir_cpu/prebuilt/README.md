Prebuilt spike libraries, committed only so the kernels can be checked on a
machine without the MLIR toolchain (for example a laptop with an NVIDIA
card). `mrlang_spike.py` uses `build/` when it exists and falls back to this
folder. Rebuild with `../build.sh` and copy here after changing the kernels.
Built on Ubuntu 24.04 with LLVM 18; needs glibc 2.17 or newer (x86-64).
