#!/bin/bash
# any.sh: ramps with lines at random (bench/ramps.py --any), and where conjugate
# gradients spend their time a few places at a time.  Lies in NEW/bench/trial, whose
# folder ran regular.sh before; removed again after the run.
NEW=$(cd "$(dirname "$0")/../.." && pwd)
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cd "$NEW"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$NEW/src:$NEW/src/tests:$NEW/bench
cp bench/trial/_lattice.py bench/trial/_stream.py src/mrlang/
cp bench/trial/ramps.py bench/ramps.py
cat CODE
card() { flock ~/a40.lock timeout 150 "$@" 2>&1 | tail -n 12; }
for case in col32 lam3d caipi2mm hcp mb1mm; do
  card python -u bench/ramps.py --device cuda --any --cases $case --ways lists kernel
done
for case in col32 caipi2mm hcp mb1mm; do for places in 0 1; do
  card python -u bench/trial/where.py $case $places random
done; done
card python -u bench/trial/where.py caipi2mm 1 regular
card python -u bench/trial/where.py hcp 0 regular
echo "# done"
