#!/bin/bash
# queue job: wave with slices and a basis, two ways, one process and one lock each
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
D=$HOME/mrlang-a40/denoisers
export PYTHONPATH=$D/src
cd $D/src
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
R=$HOME/mrlang-a40/runs/runs84
for cases in wave sets; do
for way in today new today new; do
  unset MRLANG_LINES_LIBRARY
  [ $cases = wave ] && L=$HOME/mrlang-a40/runs/runs83/W.so || L=$R/M.so
  [ $way = today ] || export MRLANG_LINES_LIBRARY=$L
  echo "== $cases $way"
  TRIAL_CASES=$cases TRIAL=$way flock ~/a40.lock timeout 285 python -u $R/waves.py
done
done
