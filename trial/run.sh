#!/bin/bash
# bash run.sh CODE : everything of this trial, one command a lock
CODE=$1; T=$CODE/trial; L=$HOME/mrlang-a40/runs/solvers/basis; mkdir -p $L; cd $CODE/src
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; export PYTHONPATH=$CODE/src
go() { flock ~/a40.lock timeout 1800 "$@" 2>&1 | grep -v Warning | tail -${KEEP:-6}; }
for n in columns bf f16; do mkdir -p $T/$n; [ -f $T/$n/lines_cuda.so ] || python -c "import lzma,sys;open(sys.argv[2],'wb').write(lzma.open(sys.argv[1]).read())" $T/$n.so.xz $T/$n/lines_cuda.so; done
echo "== product, five passes then three"
while read shape c r m; do
  o=$L/x_${shape}_${c}_${r}_${m}.pt; rm -f $o
  MRLANG_COLUMNS=0 go python -u $T/columns.py $CODE $shape $c $r $m $o
  MRLANG_LINES_LIBRARY=$T/columns/lines_cuda.so go python -u $T/columns.py $CODE $shape $c $r $m $o
  rm -f $o
done <<X
192,192,192 8 4 24
192,192,192 8 4 0
256,256,256 8 4 24
192,192,192 8 2 24
192,192,192 8 6 24
32,432,496 12 4 0
X
echo "== low-rank FISTA"
MRLANG_COLUMNS=0 KEEP=30 go python -u $T/trace.py $CODE fista-llr-lines
MRLANG_LINES_LIBRARY=$T/columns/lines_cuda.so KEEP=30 go python -u $T/trace.py $CODE fista-llr-lines
echo "== stored function: float32, bfloat16, float16 with a unit"
for kind in radial points; do for how in full half unit; do
  lib=bf; [ $how = unit ] && lib=f16
  MRLANG_LINES_LIBRARY=$T/$lib/lines_cuda.so go python -u $T/halves.py $CODE $kind 192 4 $how
done; done
echo "== ADMM TV with the eighth round"
KEEP=30 go python -u $T/trace.py $CODE admm-tv-lines
echo DONE
