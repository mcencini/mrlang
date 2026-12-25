# Trials of how a block reads and writes (thread "Move compiler rules into MLIR"); this folder goes when they are read.
# In a copy of ce387d8 with the patch beside this file applied.  Three kernels: one coefficient whole and in four
# units, four coefficients whole.
set -e
C=$HOME/mrlang-a40/cuda-12.4; export NVCC=$C/bin/nvcc PATH=$C/bin:$PATH
export NVCC_PREPEND_FLAGS="-I$C/include"
H=$(cd "$(dirname "$0")" && pwd); R=${R:-$PWD}; O=${O:-$R/variants}
build() { mkdir -p $O/$1; NVCC_APPEND_FLAGS="$2" python $R/tools/build_lines.py --units $H/units $O/$1; }
build ahead1 "-DMRLANG_AHEAD=1"
build ahead2 "-DMRLANG_AHEAD=2"
build ahead4 "-DMRLANG_AHEAD=4"
build ahead8 "-DMRLANG_AHEAD=8"
build nolast "-DMRLANG_AHEAD=4 -DMRLANG_NO_LAST"
(cd $R && patch -R -p1 < $H/frames.patch) && build before "" ; (cd $R && patch -p1 < $H/frames.patch)
