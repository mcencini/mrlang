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
# And one for any even sizes: sizes are read at run time, but the caller
# promises they are even, which is all the centering fold needs.
generate "?x?xcomplex<f32>" "?x?x?xcomplex<f32>" "?x?xf32" "_even" > "$OUT/even.mlir"

for v in static even dynamic; do
    LOWER=--mri-lower-to-linalg
    [ $v = even ] && LOWER="--mri-lower-to-linalg=assume-even-fft-sizes"
    # 1. Operator algebra, then the data path: linalg passes and FFT kernels.
    "$MRLANG_OPT" "$OUT/$v.mlir" --canonicalize $LOWER -o "$OUT/$v.lowered.mlir"
    # 2. Merge neighbouring element-wise passes; let the rest work in place.
    "$MRLANG_OPT" "$OUT/$v.lowered.mlir" --linalg-fuse-elementwise-ops --mri-reuse-buffers \
        -o "$OUT/$v.fused.mlir"
    # 3. Buffers, runtime calls, loops, LLVM dialect.
    "$MRLANG_OPT" "$OUT/$v.fused.mlir" \
        --eliminate-empty-tensors --one-shot-bufferize --canonicalize \
        -o "$OUT/$v.buffers.mlir"
    "$MRLANG_OPT" "$OUT/$v.buffers.mlir" \
        --buffer-deallocation-pipeline --mri-lower-to-runtime=backend=cpu \
        --convert-linalg-to-loops --lower-affine --convert-complex-to-llvm --convert-scf-to-cf \
        --convert-math-to-llvm \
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
FLAGS="-O3 -fPIC -std=c++17 -I$ROOT/runtime -I$ROOT/third_party/ducc0/src"
"$CLANG" -O3 -march=x86-64-v3 -fPIC -Wno-override-module -c "$OUT/static.ll" -o "$OUT/static.o"
"$CLANG" -O3 -march=x86-64-v3 -fPIC -Wno-override-module -c "$OUT/dynamic.ll" -o "$OUT/dynamic.o"
"$CLANG" -O3 -march=x86-64-v3 -fPIC -Wno-override-module -c "$OUT/even.ll" -o "$OUT/even.o"
if ${PYTHON:-python3} -m ziglang version >/dev/null 2>&1; then
    CXX="${PYTHON:-python3} -m ziglang c++ -target x86_64-linux-gnu.2.17"
    $CXX $FLAGS -march=x86_64_v3 -c "$ROOT/runtime/cpu/fft.cpp" -o "$OUT/fft.o"
    $CXX $FLAGS -march=x86_64_v3 -c "$ROOT/runtime/cpu/threads.cpp" -o "$OUT/threads.o"
    $CXX -shared -s "$OUT/static.o" "$OUT/even.o" "$OUT/dynamic.o" "$OUT/fft.o" "$OUT/threads.o" -o "$OUT/libmrlang_sense.so"
else
    CXX=${CLANG/clang/clang++}
    "$CXX" $FLAGS -march=x86-64-v3 -c "$ROOT/runtime/cpu/fft.cpp" -o "$OUT/fft.o"
    "$CXX" $FLAGS -march=x86-64-v3 -c "$ROOT/runtime/cpu/threads.cpp" -o "$OUT/threads.o"
    "$CXX" -shared -static-libstdc++ -static-libgcc \
        "$OUT/static.o" "$OUT/even.o" "$OUT/dynamic.o" "$OUT/fft.o" "$OUT/threads.o" -lm -o "$OUT/libmrlang_sense.so"
fi

echo "built $OUT/libmrlang_sense.so"
echo "libraries needed: $(objdump -p "$OUT/libmrlang_sense.so" | awk '/NEEDED/{printf "%s ", $2}')"
echo "newest glibc symbol: $(objdump -T "$OUT/libmrlang_sense.so" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"

# 5. The same fused, bufferized IR for NVIDIA cards.  Reductions move
#    innermost so each pass is one kernel, loops become one-dimensional and
#    are tiled into blocks of 256 threads, temporaries come from the device,
#    and the FFT kernel calls go to the CUDA runtime (cuFFT).  LLVM's NVPTX
#    backend writes the PTX; no CUDA toolkit is involved.
for v in static even dynamic; do
    "$MRLANG_OPT" "$OUT/$v.buffers.mlir" \
        --buffer-deallocation-pipeline --mri-copies-to-linalg --mri-reductions-innermost \
        --convert-linalg-to-parallel-loops --mri-collapse-parallel-loops \
        --mri-alloc-on-device --mri-lower-to-runtime=backend=cuda \
        --scf-parallel-loop-tiling="parallel-loop-tile-sizes=256 no-min-max-bounds=true" \
        --gpu-map-parallel-loops --convert-parallel-loops-to-gpu \
        --gpu-kernel-outlining -o "$OUT/$v.gpu.mlir"
    "$MRLANG_OPT" "$OUT/$v.gpu.mlir" \
        --nvvm-attach-target="chip=sm_60 O=3" \
        --convert-complex-to-llvm --expand-strided-metadata --lower-affine \
        --convert-scf-to-cf --convert-gpu-to-nvvm --convert-math-to-llvm --finalize-memref-to-llvm \
        --convert-arith-to-llvm --convert-index-to-llvm --convert-func-to-llvm \
        --convert-cf-to-llvm --gpu-to-llvm --reconcile-unrealized-casts \
        --gpu-module-to-binary="format=assembly" -o "$OUT/$v.cuda.mlir"
    "$TRANSLATE" --mlir-to-llvmir "$OUT/$v.cuda.mlir" -o "$OUT/$v.cuda.ll"
    echo "$v on CUDA: $(grep -c 'gpu.launch_func' "$OUT/$v.gpu.mlir") kernel launches," \
         "$(grep -c 'call @mrlang_cuda_fft' "$OUT/$v.gpu.mlir") FFT calls," \
         "$(grep -c 'gpu.alloc' "$OUT/$v.gpu.mlir" || true) device temporaries in three operators"
done
"$CLANG" -O2 -shared -fPIC -Wno-override-module -I"$ROOT/runtime" \
    "$OUT/static.cuda.ll" "$OUT/even.cuda.ll" "$OUT/dynamic.cuda.ll" \
    "$ROOT/runtime/cuda/driver.c" "$ROOT/runtime/cuda/fft.c" -l:libdl.so.2 \
    -o "$OUT/libmrlang_sense_cuda.so"
echo "built $OUT/libmrlang_sense_cuda.so"
echo "libraries needed: $(objdump -p "$OUT/libmrlang_sense_cuda.so" | awk '/NEEDED/{printf "%s ", $2}')"
echo "newest glibc symbol: $(objdump -T "$OUT/libmrlang_sense_cuda.so" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
