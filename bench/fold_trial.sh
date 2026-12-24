#!/bin/bash
# On Aleatico2: which form of the fold kernel is fastest (MRLANG_FOLD, runtime/cuda/lines/fold.cu).
prlimit --core=1:1 --pid $$; export PYTHONFAULTHANDLER=1
. ~/mrlang-a40/env.sh; E=$HOME/mrlang-a40/epi; export PYTHONPATH=$E/src; cd $E/src
R=$HOME/mrlang-a40/runs/epi3; mkdir -p $R; O=$R/bench.jsonl; : > $O; : > $R/err.txt; : > $R/tests.txt
G="flock $HOME/a40.lock timeout 300"
xz -dc $E/bench/fold_trial.so.xz > $R/fold_trial.so
cp $R/fold_trial.so mrlang/_kernels/lines_cuda.so.new && mv mrlang/_kernels/lines_cuda.so.new mrlang/_kernels/lines_cuda.so
export MRLANG_WISDOM=0 MRLANG_LINES=1 MRLANG_SHORT=1
one() { echo "# way $MRLANG_FOLD $*" >> $O; $G python -u tests/bench_epi.py --device cuda --repeats 20 --way sense "$@" >> $O 2>> $R/err.txt || echo '{"failed": 1}' >> $O; }
for w in 1 2 3; do
  export MRLANG_FOLD=$w
  echo "# way $w" >> $R/tests.txt; $G python -u -m pytest -q -rf -p no:cacheprovider tests/test_lattice.py 2>&1 | tail -15 >> $R/tests.txt
  for c in col32 lam3d caipi2mm hcp; do one --case $c; done
  one --case col32 --bare
  for t in 4 8; do one --case col32 --tile $t; one --case lam3d --tile $t; done
  one --case col32 --free 8
done
MRLANG_FOLD=1 one --case caipi2mm --bare
for t in 4 8; do MRLANG_FOLD=1 one --case caipi2mm --tile $t; done
for w in 1 2 3; do MRLANG_FOLD=$w one --case col32; done
echo done >> $O
