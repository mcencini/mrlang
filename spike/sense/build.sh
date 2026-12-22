#!/usr/bin/env bash
# Build the Cartesian SENSE spike: mri dialect -> linalg -> fused passes and
# FFT kernels -> LLVM IR -> one shared library with the CPU runtime inside.
#
# Needs the mrlang-opt driver (see compiler/CMakeLists.txt), mlir-translate
# and clang from LLVM 18.
set -euo pipefail
cd "$(dirname "$0")"

ROOT=../..
MRLANG_OPT=${MRLANG_OPT:-$ROOT/build/compiler/mrlang-opt}
TRANSLATE=${MLIR_TRANSLATE:-mlir-translate-18}
CLANG=${CLANG:-clang-18}
OUT=build
mkdir -p "$OUT"

generate() {  # image type, k-space type, mask type, name suffix
    sed -e "s/@IMG@/$1/g; s/@KSP@/$2/g; s/@MASK@/$3/g; s/@SUFFIX@/$4/g" sense.mlir.in
}
# One variant with sizes known to the compiler, one for any sizes.
generate "256x256xcomplex<f32>" "8x256x256xcomplex<f32>" "256x256xf32" "_8x256x256" > "$OUT/static.mlir"
generate "?x?xcomplex<f32>" "?x?x?xcomplex<f32>" "?x?xf32" "" > "$OUT/dynamic.mlir"

for v in static dynamic; do
    # 1. Operator algebra, then the data path: linalg passes and FFT kernels.
    "$MRLANG_OPT" "$OUT/$v.mlir" --canonicalize --mri-lower-to-linalg -o "$OUT/$v.lowered.mlir"
    # 2. Merge neighbouring element-wise passes; let the rest work in place.
    "$MRLANG_OPT" "$OUT/$v.lowered.mlir" --linalg-fuse-elementwise-ops --mri-reuse-buffers \
        -o "$OUT/$v.fused.mlir"
    # 3. Buffers, runtime calls, loops, LLVM dialect.
    "$MRLANG_OPT" "$OUT/$v.fused.mlir" \
        --eliminate-empty-tensors --one-shot-bufferize --canonicalize \
        -o "$OUT/$v.buffers.mlir"
    "$MRLANG_OPT" "$OUT/$v.buffers.mlir" \
        --buffer-deallocation-pipeline --mri-lower-to-runtime \
        --convert-linalg-to-loops --lower-affine --convert-complex-to-llvm --convert-scf-to-cf \
        --expand-strided-metadata --lower-affine --finalize-memref-to-llvm \
        --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
        --reconcile-unrealized-casts -o "$OUT/$v.llvm.mlir"
    "$TRANSLATE" --mlir-to-llvmir "$OUT/$v.llvm.mlir" -o "$OUT/$v.ll"
    echo "$v: passes $(grep -c linalg.generic "$OUT/$v.lowered.mlir") -> $(grep -c linalg.generic "$OUT/$v.fused.mlir")," \
         "FFT kernels $(grep -c 'mri.fft_kernel ' "$OUT/$v.fused.mlir")," \
         "of which the runtime must center or scale $(grep -c 'mri.fft_kernel .*normalized' "$OUT/$v.fused.mlir" || true)," \
         "temporaries $(grep -c memref.alloc "$OUT/$v.buffers.mlir" || true)"
done

# 4. Native code.  x86-64-v3 = AVX2 + FMA.  The C++ runtime is compiled and
#    linked with zig's clang when it is installed (pip install ziglang): it
#    targets an old glibc and links its C++ library statically, so the result
#    loads on any Linux from glibc 2.17 on.  Without zig the system clang++ is
#    used and the library only suits systems as new as the build machine.
FLAGS="-O3 -fPIC -std=c++17 -I$ROOT/runtime -I$ROOT/third_party/pocketfft"
"$CLANG" -O3 -march=x86-64-v3 -fPIC -Wno-override-module -c "$OUT/static.ll" -o "$OUT/static.o"
"$CLANG" -O3 -march=x86-64-v3 -fPIC -Wno-override-module -c "$OUT/dynamic.ll" -o "$OUT/dynamic.o"
if ${PYTHON:-python3} -m ziglang version >/dev/null 2>&1; then
    CXX="${PYTHON:-python3} -m ziglang c++ -target x86_64-linux-gnu.2.17"
    $CXX $FLAGS -march=x86_64_v3 -c "$ROOT/runtime/cpu/fft.cpp" -o "$OUT/fft.o"
    $CXX -shared -s "$OUT/static.o" "$OUT/dynamic.o" "$OUT/fft.o" -o "$OUT/libmrlang_sense.so"
else
    CXX=${CLANG/clang/clang++}
    "$CXX" $FLAGS -march=x86-64-v3 -c "$ROOT/runtime/cpu/fft.cpp" -o "$OUT/fft.o"
    "$CXX" -shared -static-libstdc++ -static-libgcc \
        "$OUT/static.o" "$OUT/dynamic.o" "$OUT/fft.o" -lm -o "$OUT/libmrlang_sense.so"
fi

echo "built $OUT/libmrlang_sense.so"
echo "libraries needed: $(objdump -p "$OUT/libmrlang_sense.so" | awk '/NEEDED/{printf "%s ", $2}')"
echo "newest glibc symbol: $(objdump -T "$OUT/libmrlang_sense.so" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
