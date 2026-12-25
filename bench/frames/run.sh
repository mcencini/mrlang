# Every pass of the six variants (build.sh), one lock at a time.
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; R=${R:-$HOME/mrlang-a40/frames}; export PYTHONPATH=$R/src; cd $R/src
O=$HOME/mrlang-a40/runs/frames; mkdir -p $O; H=$(cd "$(dirname "$0")" && pwd)
run() { flock ~/a40.lock timeout 900 python -u $H/../by_pass.py "$@" >> $O/out.txt 2>&1; }
for V in before ahead1 ahead2 ahead4 ahead8 nolast; do export MRLANG_LINES_LIBRARY=$R/variants/$V/lines_cuda.so
  for n in 192 256 128; do run $n lines; run $n lines --tune bare=1; run $n lines --tune slabs=1; done
  run 192 lines/4; run 256 lines/4
  MRLANG_LINES_FAST=0 run 192 lines --rank 4
  MRLANG_LINES_FAST=0 run 256 lines --rank 4 --coils 2
done
for V in before ahead4; do export MRLANG_LINES_LIBRARY=$R/variants/$V/lines_cuda.so; run 256 lines --sweep; run 192 lines --sweep; done
echo done > $O/done.txt
