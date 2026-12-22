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
"$LLVM_BIN/clang" -O3 -march=x86-64-v3 -shared -fPIC \
    "$OUT/diag_chain.ll" -o "$OUT/libmrlang_spike.so"

echo "mri ops as written: $(grep -c ' = mri\.' "$SRC")"
echo "generics after lowering: $(grep -c '= linalg.generic' "$OUT/linalg.mlir")"
echo "generics after fusion: $(grep -c '= linalg.generic' "$OUT/fused.mlir")"
echo "undefined symbols: $(nm -D --undefined-only "$OUT/libmrlang_spike.so" | grep -v -E 'GLIBC|__cxa|_ITM|__gmon' | wc -l)"
