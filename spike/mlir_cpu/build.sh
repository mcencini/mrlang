#!/usr/bin/env bash
# Build the spike kernel: Python frontend -> MLIR -> LLVM IR -> shared library.
# Needs mlir-opt, mlir-translate and clang (LLVM 18 was used).  Everything here
# runs at *build* time; the resulting library has no LLVM or MLIR dependency.
set -euo pipefail
cd "$(dirname "$0")"
LLVM_BIN="${LLVM_BIN:-/usr/lib/llvm-18/bin}"
OUT="${OUT:-build}"
mkdir -p "$OUT"

python3 gen_mlir.py > "$OUT/diag_chain.mlir"

# 1. Domain-level rewrite: fuse the two element-wise operators into one.
"$LLVM_BIN/mlir-opt" "$OUT/diag_chain.mlir" \
    --linalg-fuse-elementwise-ops -o "$OUT/fused.mlir"

# 2. Lower to the LLVM dialect.  eliminate-empty-tensors makes the fused loop
#    write straight into the caller's output buffer (no temporary).
"$LLVM_BIN/mlir-opt" "$OUT/fused.mlir" \
    --eliminate-empty-tensors --one-shot-bufferize --canonicalize \
    --convert-linalg-to-loops --convert-complex-to-llvm --convert-scf-to-cf \
    --expand-strided-metadata --finalize-memref-to-llvm \
    --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
    --reconcile-unrealized-casts -o "$OUT/lowered.mlir"

# 3. LLVM IR, then an ordinary shared library.
"$LLVM_BIN/mlir-translate" --mlir-to-llvmir "$OUT/lowered.mlir" -o "$OUT/diag_chain.ll"
"$LLVM_BIN/clang" -O3 -march=x86-64-v3 -shared -fPIC \
    "$OUT/diag_chain.ll" -o "$OUT/libmrlang_spike.so"

echo "generics as written: $(grep -c '= linalg.generic' "$OUT/diag_chain.mlir")"
echo "generics after fusion: $(grep -c '= linalg.generic' "$OUT/fused.mlir")"
echo "undefined symbols: $(nm -D --undefined-only "$OUT/libmrlang_spike.so" | grep -v -E 'GLIBC|__cxa|_ITM|__gmon' | wc -l)"
