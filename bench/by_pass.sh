# Where octet and pairs gain on the generated kernels, pass by pass.  Thread "Move compiler rules into MLIR".
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; R=$HOME/mrlang-a40/rules; export PYTHONPATH=$R/src; cd $R/src
O=$HOME/mrlang-a40/runs/by-pass; mkdir -p $O
run() { flock ~/a40.lock timeout 900 python -u ${B:-$O/by_pass.py} "$@" >> $O/out.txt 2>&1; }
for n in 128 192 256; do for h in octet lines pairs pairs~ lines/4; do run $n $h; done; run $n lines --tune bare=1; done
for n in 128 192 256; do run $n lines --tune slabs=1; run $n lines --tune slabs=1,bare=1; run $n lines --tune slabs=2; done
for n in 128 192 256; do run $n lines --sweep; done
# the kernels with 64 registers (thread "Tune GPU kernels to each card")
L=$HOME/mrlang-a40/tuning-gap/variants/split/lines_cuda.so
[ -f $L ] && { export MRLANG_LINES_LIBRARY=$L; for n in 128 192 256; do run $n lines; run $n lines --tune bare=1; done; run 256 lines --sweep; }
echo done > $O/done.txt
