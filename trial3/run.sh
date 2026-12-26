#!/bin/bash
CODE=$1; T=$CODE/trial3; L=$HOME/mrlang-a40/runs/solvers/basis; cd $CODE/src
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; export PYTHONPATH=$CODE/src
go() { flock ~/a40.lock timeout 900 "$@" 2>&1 | grep -v "Warning\|USDT" | tail -${KEEP:-6}; }
for n in columns bf f16; do mkdir -p $T/$n; python -c "import lzma,sys;open(sys.argv[2],'wb').write(lzma.open(sys.argv[1]).read())" $T/$n.so.xz $T/$n/lines_cuda.so; done
echo "== product in three passes, a coefficient at a time outside"
while read shape c r m; do
  o=$L/y.pt; rm -f $o
  MRLANG_LINES_LIBRARY=$T/columns/lines_cuda.so go python -u $T/columns.py $CODE $shape $c $r $m $o
  rm -f $o
done <<X
192,192,192 8 4 24
192,192,192 8 4 0
256,256,256 8 4 24
192,192,192 8 2 24
192,192,192 8 6 24
192,192,192 8 8 24
32,432,496 12 4 0
X
MRLANG_COLUMNS=0 go python -u $T/columns.py $CODE 192,192,192 8 8 24 $L/y.pt; rm -f $L/y.pt
echo "== low-rank FISTA"
MRLANG_LINES_LIBRARY=$T/columns/lines_cuda.so KEEP=12 go python -u $T/trace.py $CODE fista-llr-lines-192x192x192-c8-r4-k24
echo "== radial, stored function"
go python -u $T/halves.py $CODE radial 192 4 full
MRLANG_LINES_LIBRARY=$T/bf/lines_cuda.so go python -u $T/halves.py $CODE radial 192 4 half
MRLANG_LINES_LIBRARY=$T/f16/lines_cuda.so go python -u $T/halves.py $CODE radial 192 4 unit
echo DONE
