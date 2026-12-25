# How the pass along x meets the function: neighbours in the function 32, 8, 4, 2 or 1 at a time to a warp, or the
# weights through a padded buffer.
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 MRLANG_LINES_FAST=0
. ~/mrlang-a40/env.sh; R=${R:-$HOME/mrlang-a40/frames}; export PYTHONPATH=$R/src; cd $R/src
O=$HOME/mrlang-a40/runs/frames2; mkdir -p $O; H=$(cd "$(dirname "$0")" && pwd)
run() { flock ~/a40.lock timeout 900 python -u $H/../by_pass.py "$@" >> $O/out.txt 2>&1; }
for V in rows4 group8 group4 group2 group1 buffer; do export MRLANG_LINES_LIBRARY=$R/variants/$V/lines_cuda.so
  for n in 256 192 128; do run $n lines --sweep --threads 128,192,256,320 --shapes 8x2,16x4; done
  run 256 lines/4
  run 256 lines --rank 4 --coils 2 --sweep --threads 128,192,256,320 --shapes 16x4
  run 192 lines --rank 4 --sweep --threads 128,192,256,320 --shapes 16x4
done
echo done > $O/done.txt
