#!/bin/bash
CODE=$1; T=$CODE/trial2; cd $CODE/src
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
. ~/mrlang-a40/env.sh; export PYTHONPATH=$CODE/src MRLANG_LINES_LIBRARY=$T/tiles/lines_cuda.so
mkdir -p $T/tiles; python -c "import lzma,sys;open(sys.argv[2],'wb').write(lzma.open(sys.argv[1]).read())" $T/tiles.so.xz $T/tiles/lines_cuda.so
while read shape c r m; do flock ~/a40.lock timeout 600 python -u $T/tiles.py $CODE $shape $c $r $m - 2>&1 | grep -v Warning | tail -16; done <<X
192,192,192 8 4 24
192,192,192 8 2 24
192,192,192 8 6 24
256,256,256 4 4 24
32,432,496 12 4 0
X
echo DONE
