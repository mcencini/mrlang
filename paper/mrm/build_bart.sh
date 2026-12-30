#!/bin/bash
# BART with CUDA where there are neither its libraries nor admin rights:
#     build_bart.sh SOURCE ENV CUDA
# SOURCE is pulserver/bart at 6d1a605 (BART 1.0.00 and portability fixes), ENV a
# conda-forge environment with gcc_linux-64=14 gxx_linux-64=14 fftw openblas libpng zlib
# make binutils, CUDA a toolkit with nvcc, cuBLAS and cuFFT.  Card code for ARCH (sm_86).
set -eu
cd "$1"
env=$2 cuda=$3
# A format that GCC refuses when CUDA is on: a pointer printed with %x.
sed -i 's/Tried to access CUDA pointer at %x/Tried to access CUDA pointer at %p/' src/num/vptr.c
cc=$env/bin/x86_64-conda-linux-gnu-gcc
lib=$(dirname "$(find -L "$cuda" -name 'libcublas.so' | grep -v stubs | head -1)")
export PATH=$env/bin:$PATH
# The compilers of both languages look into ENV first, and the program finds it again.
export CPATH=$env/include LIBRARY_PATH=$env/lib
mkdir -p link  # LAPACKE is within that OpenBLAS
echo 'INPUT(-lopenblas)' > link/liblapacke.so
make -j"${JOBS:-8}" CC="$cc" CUDA=1 CUDA_BASE="$cuda" CUDA_LIB="${lib#"$cuda"/}" \
    OPENBLAS=1 FFTW_BASE="$env" BLAS_BASE="$env" PNG_BASE="$env" \
    GPUARCH_FLAGS="-arch=${ARCH:-sm_86}" \
    LDFLAGS="-Wl,-rpath,$env/lib -Wl,-rpath,$lib -L$env/lib -L$PWD/link" bart
./bart version
