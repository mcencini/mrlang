#!/bin/bash
# Where the time of ramps by tiles goes: p0 as it is, p1 nearly without the products, p2
# without filling the tiles (wrong numbers, only times count), p3 all elements read at
# once. Half a minute of the card. CODE: folder of a run. NEW: bench of the branch.
CODE=$1 NEW=$2 HERE=$3
mkdir -p "$HERE/src" "$HERE/out" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp -r "$NEW/bench" "$HERE/bench"
ln -s "$CODE/src/mrlang" "$HERE/src/mrlang"; ln -s "$CODE/src/tests" "$HERE/src/tests"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/src:$HERE/src/tests
OUT=$HERE/out/probe.jsonl
for p in p0 p1 p2 p3; do
  echo "{\"probe\": \"$p\"}" >> "$OUT"
  python -u "$HERE/bench/card_matrices.py" --kernels "$NEW/bench/trial/probe/$p" --lock ~/a40.lock --ways tiles --cases mirror-156,mirror-310,mirror-496,ramp-496 >> "$OUT" 2>> "$HERE/out/err.txt"
done
echo "# done" >> "$OUT"
