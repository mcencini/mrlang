#!/bin/bash
# queue job: slices excited together, three ways, one process and one lock each
. ~/mrlang-a40/env.sh
prlimit --core=1:1 --pid $$
export PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
D=$HOME/mrlang-a40/denoisers
export PYTHONPATH=$D/src
cd $D/src
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
for way in today new passes new; do
  unset MRLANG_LINES_LIBRARY
  [ $way = today ] || export MRLANG_LINES_LIBRARY=$HOME/mrlang-a40/runs/runs82/S.so
  TRIAL=$way flock ~/a40.lock timeout 285 python -u $HOME/mrlang-a40/runs/runs82/slices2.py
done
