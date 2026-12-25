# Three layouts of the innermost pass's tile on the A40.  Thread "Tune GPU kernels to each card".
#   now  lines_cuda.so of 5460692d     xor  of ae75479d     skip  of the compiler-rules thread's commit
# Libraries: artifacts lines-{now,xor,skip} of the card-variants workflow (xz -d).
# Usage: swizzle.sh CHECKOUT LIBS, where LIBS/{now,xor,skip}/lines_cuda.so; a missing one is left out.
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; R=$1; L=$2; export PYTHONPATH=$R/src; cd $R/src
O=$HOME/mrlang-a40/runs/swizzle; mkdir -p $O
B=$R/bench/by_pass.py
ways=; for w in now xor skip; do [ -f $L/$w/lines_cuda.so ] && ways="$ways $w"; done
run() { w=$1; shift; echo "=== $w $*" >> $O/out.txt; MRLANG_LINES_LIBRARY=$L/$w/lines_cuda.so flock ~/a40.lock timeout 600 "$@" >> $O/out.txt 2>&1; }
# 1. pass by pass, rows 2 and 4 (one coefficient) and the pass with a matrix (rank 4), twice, in turns
export MRLANG_WISDOM=0
for again in 1 2; do for n in 128 192 256 384; do
  c=4; [ $n = 384 ] && c=1
  for rows in 2 4; do for w in $ways; do run $w python -u $B $n lines --coils $c --tune inner=$rows; done; done
  # the outer passes, whose tiles change too: images of 128, 192 and 256 are lines of 256, 384 and 512
  for lines in 8 16; do [ $n-$lines = 256-16 ] || [ $n = 384 ] || for w in $ways; do run $w python -u $B $n lines --coils $c --tune strided=$lines; done; done
  [ $n = 384 ] || for w in $ways; do run $w python -u $B $n lines/4 --rank 4 --coils $c; done
done
  # where code by hand was still ahead: octet 256^3 33.7 ms / 1566 MiB, pairs~ 192^3 28.15 / 450
  for w in $ways; do run $w python -u $B 256 lines --half; run $w python -u $B 192 lines/4 --half; done
done
# 2. the whole normal, by the rule, then with blocks found: time and peak, one variant a process
for found in 0 1; do for n in 128 192 256; do for r in 0 4; do for w in $ways; do
  if [ $found = 0 ]; then export MRLANG_WISDOM=0; else export MRLANG_WISDOM=$O/wisdom-$w.json; fi
  run $w python -u tests/bench_lines.py --only $n $n $n --rank $r --coils 4 --variants lines
done; done; done; done
echo done > $O/done.txt
