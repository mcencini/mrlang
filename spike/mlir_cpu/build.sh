#!/usr/bin/env bash
# Build the spike kernel: mri dialect -> linalg -> LLVM IR -> shared library.
# Needs mrlang-opt (build ../../compiler first), mlir-translate and clang
# (LLVM 18 was used).  Everything here runs at *build* time; the resulting
# library has no LLVM or MLIR dependency.
set -euo pipefail
cd "$(dirname "$0")"
LLVM_BIN="${LLVM_BIN:-/usr/lib/llvm-18/bin}"
OUT="${OUT:-build}"
mkdir -p "$OUT"

MRLANG_OPT="${MRLANG_OPT:-../../build/compiler/mrlang-opt}"
SRC=../../compiler/test/diag_chain.mlir

# 1. Operator level: push adjoints to the leaves, lower mri.apply to one
#    linalg.generic per diagonal, then fuse the element-wise operations.
"$MRLANG_OPT" "$SRC" --canonicalize --mri-lower-to-linalg -o "$OUT/linalg.mlir"
"$MRLANG_OPT" "$OUT/linalg.mlir" --linalg-fuse-elementwise-ops -o "$OUT/fused.mlir"

# 2. Lower to the LLVM dialect.  eliminate-empty-tensors makes the fused loop
#    write straight into the caller's output buffer (no temporary).
"$MRLANG_OPT" "$OUT/fused.mlir" \
    --eliminate-empty-tensors --one-shot-bufferize --canonicalize \
    --convert-linalg-to-loops --convert-complex-to-llvm --convert-scf-to-cf \
    --expand-strided-metadata --finalize-memref-to-llvm \
    --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
    --reconcile-unrealized-casts -o "$OUT/lowered.mlir"

# 3. LLVM IR, then an ordinary shared library.
"$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$OUT/lowered.mlir" -o "$OUT/diag_chain.ll"
"$LLVM_BIN/clang" -O3 -march=x86-64-v3 -shared -fPIC -Wno-override-module \
    "$OUT/diag_chain.ll" -o "$OUT/libmrlang_spike.so"

# 4. Same operator for NVIDIA cards.  The fused loop is tiled into blocks of
#    256 threads and outlined as a GPU kernel; LLVM's NVPTX backend writes PTX
#    (no CUDA toolkit involved), which is embedded in the library together
#    with MLIR-generated host code that launches it.  The entry points keep
#    the CPU library's names and signatures.
"$MRLANG_OPT" "$OUT/fused.mlir" \
    --eliminate-empty-tensors --one-shot-bufferize --canonicalize \
    --convert-linalg-to-parallel-loops \
    --scf-parallel-loop-tiling="parallel-loop-tile-sizes=256 no-min-max-bounds=true" \
    --gpu-map-parallel-loops --convert-parallel-loops-to-gpu \
    --gpu-kernel-outlining -o "$OUT/gpu.mlir"
"$MRLANG_OPT" "$OUT/gpu.mlir" \
    --nvvm-attach-target="chip=sm_60 O=3" \
    --convert-complex-to-llvm --expand-strided-metadata --lower-affine \
    --convert-scf-to-cf --convert-gpu-to-nvvm --finalize-memref-to-llvm \
    --convert-arith-to-llvm --convert-index-to-llvm --convert-func-to-llvm \
    --convert-cf-to-llvm --gpu-to-llvm --reconcile-unrealized-casts \
    --gpu-module-to-binary="format=assembly" -o "$OUT/cuda.mlir"
"$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$OUT/cuda.mlir" -o "$OUT/diag_chain_cuda.ll"
"$LLVM_BIN/clang" -O2 -shared -fPIC -Wno-override-module \
    "$OUT/diag_chain_cuda.ll" -I../../runtime ../../runtime/cuda/driver.c -l:libdl.so.2 \
    -o "$OUT/libmrlang_spike_cuda.so"

echo "mri ops as written: $(grep -c ' = mri\.' "$SRC")"
echo "generics after lowering: $(grep -c '= linalg.generic' "$OUT/linalg.mlir")"
echo "generics after fusion: $(grep -c '= linalg.generic' "$OUT/fused.mlir")"
for lib in libmrlang_spike.so libmrlang_spike_cuda.so; do
    echo "$lib newest glibc symbol: $(objdump -T "$OUT/$lib" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
done
echo "PTX kernels: $(grep -c 'visible .entry' "$OUT/diag_chain_cuda.ll")"
for lib in libmrlang_spike.so libmrlang_spike_cuda.so; do
    echo "$lib non-libc undefined symbols: $(nm -D --undefined-only "$OUT/$lib" | grep -v -E 'GLIBC|__cxa|_ITM|__gmon' | wc -l)"
done
