#!/bin/bash
# ramps.sh: samples on ramps inside a solve (bench/ramps.py), three ways.  Lies in
# NEW/bench/trial; CODE is the round whose libraries are used, only read.
# _lattice.py: 08b94aad with the patterns of several sets of folds; removed again after the run.
NEW=$(cd "$(dirname "$0")/../.." && pwd) CODE=$(cat "$NEW/CODE")
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
for f in "$CODE"/src/mrlang/_kernels/*; do
  n=$(basename "$f"); mkdir -p "$NEW/src/mrlang/_kernels"
  [ -e "$NEW/src/mrlang/_kernels/$n" ] || ln -s "$f" "$NEW/src/mrlang/_kernels/$n"
done
for f in "$CODE"/src/mrlang/*; do
  n=$(basename "$f")
  [ -e "$NEW/src/mrlang/$n" ] || [ "$n" = __pycache__ ] || [ "${n%.py}" != "$n" ] || ln -s "$f" "$NEW/src/mrlang/$n"
done
ln -sfn "$NEW/bench/trial/call_cpu_x86-64-v4.so" "$NEW/src/mrlang/_kernels/call_cpu_x86-64-v4.so"
cd "$NEW"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$NEW/src:$NEW/src/tests
cp bench/trial/_lattice.py src/mrlang/_lattice.py
cat COMMIT CODE
xz -dkf bench/trial/lines_cuda.so.xz
card() { flock ~/a40.lock timeout 150 "$@" 2>&1 | tail -n 12; }
for round in 1 2; do for case in caipi2mm hcp; do
  card python -u bench/ramps.py --device cuda --cases $case --ways grid lists
  # Holds the forms of the third way and of the first alone.
  MRLANG_LINES_LIBRARY=$NEW/bench/trial/lines_cuda.so card python -u bench/ramps.py --device cuda --cases $case --ways grid kernel
done; done
echo "# done"
