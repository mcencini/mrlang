#!/bin/bash
# regular.sh: ten steps of conjugate gradients on regular patterns (bench/ramps.py, on
# the grid), a few places at a time and whole.  Lies in NEW/bench/trial, whose folder
# ran ramps.sh before; removed again after the run.
NEW=$(cd "$(dirname "$0")/../.." && pwd)
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cd "$NEW"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$NEW/src:$NEW/src/tests
cp bench/trial/_places.py bench/trial/_layout.py src/mrlang/
cp bench/trial/ramps.py bench/ramps.py
cat CODE
card() { flock ~/a40.lock timeout 150 "$@" 2>&1 | tail -n 12; }
for round in 1 2; do for case in col32 lam3d caipi2mm hcp mb1mm; do
  echo "# places"; MRLANG_PLACES=1 card python -u bench/ramps.py --device cuda --cases $case --ways grid
  echo "# whole"; card python -u bench/ramps.py --device cuda --cases $case --ways grid
done; done
echo "# done"
