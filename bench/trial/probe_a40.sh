#!/bin/bash
# Ramps by tiles: p0 as they are, p1 blocks of all sums of some lines side by side, p2
# the next tile read while one is multiplied, p3 both, p5 as p1 with a tile read at once.
# About a minute of the card. CODE: folder of a run. NEW: bench of the branch.
CODE=$1 NEW=$2 HERE=$3
mkdir -p "$HERE/src" "$HERE/out" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp -r "$NEW/bench" "$HERE/bench"
ln -s "$CODE/src/mrlang" "$HERE/src/mrlang"; ln -s "$CODE/src/tests" "$HERE/src/tests"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/src:$HERE/src/tests
OUT=$HERE/out/probe.jsonl
for p in p0 p1 p2 p3 p5 p0; do
  echo "{\"probe\": \"$p\"}" >> "$OUT"
  python -u "$HERE/bench/card_matrices.py" --kernels "$NEW/bench/trial/probe/$p" --lock ~/a40.lock --ways tiles --cases mirror-156,mirror-310,mirror-400,mirror-496,ramp-310,ramp-496 >> "$OUT" 2>> "$HERE/out/err.txt"
done
echo "# done" >> "$OUT"
