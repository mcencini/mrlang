#!/bin/bash
CODE=$1; T=$CODE/trial4; L=$HOME/mrlang-a40/runs/solvers/basis; mkdir -p $L; cd $CODE/src
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; export PYTHONPATH=$CODE/src
go() { flock ~/a40.lock timeout 900 "$@" 2>&1 | grep -v "Warning\|USDT" | tail -4; }
mkdir -p $T/columns; python -c "import lzma,sys;open(sys.argv[2],'wb').write(lzma.open(sys.argv[1]).read())" $T/columns.so.xz $T/columns/lines_cuda.so
o=$L/y4.pt
while read shape c r m cx half; do
  export COMPLEX=${cx#-} PAIRS=${half#-}; rm -f $o
  MRLANG_COLUMNS=0 go python -u $T/columns.py $CODE $shape $c $r $m $o
  MRLANG_LINES_LIBRARY=$T/columns/lines_cuda.so go python -u $T/columns.py $CODE $shape $c $r $m $o
done <<X
192,192,192 8 4 24 - -
192,192,192 8 4 0 - 1
192,192,192 8 4 0 1 -
192,192,192 8 4 0 1 1
192,192,192 8 2 24 - -
192,192,192 8 6 24 - -
192,192,192 8 8 24 - -
256,256,256 8 4 24 - -
32,432,496 12 4 0 - -
X
rm -f $o
echo DONE
