#!/bin/bash
# Ramps by tiles, blocks of all sums of some lines side by side. About a minute of the
# card. CODE: a copy of a round, only read. NEW: bench of the branch. OLD: the folder of
# libraries before (ways). HERE: a new folder.
CODE=$1 NEW=$2 OLD=$3 HERE=$4
mkdir -p "$HERE/src" "$HERE/out" "$HERE/before" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp -r "$NEW/bench" "$HERE/bench"
ln -s "$CODE/src/mrlang" "$HERE/src/mrlang"; ln -s "$CODE/src/tests" "$HERE/src/tests"
ln -s "$OLD/tiles" "$HERE/before/tiles"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$HERE/src:$HERE/src/tests
OUT=$HERE/out/order.jsonl
C=mirror-156,mirror-310,mirror-400,mirror-496,ramp-310,ramp-496
run() {
  echo "{\"libraries\": \"$1\"}" >> "$OUT"
  python -u "$HERE/bench/card_matrices.py" --kernels "$1" --lock ~/a40.lock --ways "$2" --cases $C >> "$OUT" 2>> "$HERE/out/err.txt"
}
run "$HERE/before" tiles
run "$NEW/bench/trial/order" tiles,held64,pairs8
run "$HERE/before" tiles
echo "# done" >> "$OUT"
