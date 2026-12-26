#!/bin/sh
# Both libraries into $1 (default build/rewriter).  Needs MLIR 18's static
# libraries (libmlir-18-dev); links them in, so what comes out needs only the
# C library.
set -e
here=$(cd "$(dirname "$0")" && pwd); root=$here/../..; llvm=${LLVM:-/usr/lib/llvm-18}
out=${1:-$root/build/rewriter}; mkdir -p "$out"; cd "$out"
gen() { "$llvm/bin/mlir-tblgen" "$@" -I "$root/compiler/include" -I "$llvm/include" "$here/NormalOps.td"; }
# Operators only: signal models and kernels are for code generation.
only='--op-exclude-regex=mri\.(epg|fft_kernel).*'
gen -gen-dialect-decls > NormalDialect.h.inc
gen -gen-dialect-defs > NormalDialect.cpp.inc
gen -gen-typedef-decls > NormalTypes.h.inc
gen -gen-typedef-defs > NormalTypes.cpp.inc
gen -gen-op-decls "$only" > NormalOps.h.inc
gen -gen-op-defs "$only" > NormalOps.cpp.inc
python3 - "$root/compiler/lib/Dialect/MRI/MRIDialect.cpp" <<'P' > MRIDialect.cut.cpp
import re, sys
s = open(sys.argv[1]).read()
s = s[s.index("using namespace mlir;"):]
rule = "//===-+===//\n// "
parts = re.split(r"(?=//===-+===//\n// mri\.)", s)
s = "".join(p for p in parts if not re.match(r"//===-+===//\n// mri\.(epg|fft_kernel)", p))
s = s.replace("mrlang/Dialect/MRI/MRIOpsDialect.cpp.inc", "NormalDialect.cpp.inc")
s = s.replace("mrlang/Dialect/MRI/MRIOpsTypes.cpp.inc", "NormalTypes.cpp.inc")
print(s.replace("mrlang/Dialect/MRI/MRIOps.cpp.inc", "NormalOps.cpp.inc"))
P
flags="-O2 -std=c++17 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections -DNDEBUG"
rtti=$("$llvm/bin/llvm-config" --has-rtti); [ "$rtti" = YES ] || flags="$flags -fno-rtti"
link="-shared -Wl,-z,defs -static-libstdc++ -static-libgcc -fuse-ld=lld-18 -Wl,--gc-sections,--icf=all,--exclude-libs,ALL,-s"
L=$llvm/lib
mlir="-Wl,--start-group $L/libMLIRPass.a $L/libMLIRTransformUtils.a $L/libMLIRRewrite.a $L/libMLIRRewritePDL.a $L/libMLIRPDLToPDLInterp.a $L/libMLIRPDLInterpDialect.a $L/libMLIRPDLDialect.a $L/libMLIRInferTypeOpInterface.a $L/libMLIRSideEffectInterfaces.a $L/libMLIRControlFlowInterfaces.a $L/libMLIRCallInterfaces.a $L/libMLIRFunctionInterfaces.a $L/libMLIRLoopLikeInterface.a $L/libMLIRAnalysis.a $L/libMLIRIR.a $L/libMLIRSupport.a $L/libMLIRAsmParser.a $L/libMLIRBytecodeReader.a $L/libMLIRBytecodeOpInterface.a $L/libMLIRParser.a $L/libLLVMSupport.a $L/libLLVMDemangle.a -Wl,--end-group"
# What the distribution's LLVM was built with; --as-needed drops what is not used.
sys="-Wl,--as-needed -l:libz.so.1 -l:libzstd.so.1 -l:libtinfo.so.6 -ldl -lm -Wl,--no-as-needed"
cc="${CXX:-clang++-18} $flags -I. -I$here -I$llvm/include"
( [ words.o -nt "$here/rewrite_mlir.cpp" ] || $cc -c "$here/rewrite_mlir.cpp" -o words.o; ${CXX:-clang++-18} words.o $link $mlir $sys -lpthread -o rewrite_mlir.so ) &
a=$!
( [ text.o -nt "$here/rewrite_mlir.cpp" ] || $cc -DMRLANG_TEXT -c "$here/rewrite_mlir.cpp" -o text.o; ${CXX:-clang++-18} text.o $link $mlir $sys -lpthread -o rewrite_mlir_text.so ) &
b=$!
${CXX:-clang++-18} $flags -I"$here" "$here/rewrite_plain.cpp" $link -o rewrite_plain.so
wait $a; wait $b
for f in rewrite_*.so; do echo "$f $(stat -c %s "$f") bytes, $(gzip -9c "$f" | wc -c) compressed"; done
