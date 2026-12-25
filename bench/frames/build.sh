# Trials of how a block reads and writes (thread "Move compiler rules into MLIR"); this folder goes when they are read.
# In a copy of ce387d8 with the patch beside this file applied.  Three kernels: one coefficient whole and in four
# units, four coefficients whole.
set -e
C=$HOME/mrlang-a40/cuda-12.4; export NVCC=$C/bin/nvcc PATH=$C/bin:$PATH
export NVCC_PREPEND_FLAGS="-I$C/include"
H=$(cd "$(dirname "$0")" && pwd); R=${R:-$PWD}; O=${O:-$R/variants}
build() { mkdir -p $O/$1; NVCC_APPEND_FLAGS="$2" python $R/tools/build_lines.py --units $H/units $O/$1; }
Q="-DMRLANG_AHEAD=4 -DMRLANG_ROWS=4"
build rows4 "$Q"
for g in 1 2 4 8; do build group$g "$Q -DMRLANG_GROUP=$g"; done
build buffer "$Q -DMRLANG_BUFFER"
