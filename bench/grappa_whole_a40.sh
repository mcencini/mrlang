#!/bin/bash
# Whole GRAPPA reconstructions on the A40, step by step. About 3 minutes of the card.
# CODE: a copy of a round, only read. NEW: Python files and bench of the branch.
# LIB: kernels_cuda.so of the branch. HERE: a new folder.
CODE=$1 NEW=$2 LIB=$3 HERE=$4
mkdir -p "$HERE/src/mrlang" "$HERE/out" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
cp -r "$NEW"/src/mrlang/*.py "$HERE/src/mrlang/" || exit 1
for f in "$CODE"/src/mrlang/*; do
  n=$(basename "$f"); [ -e "$HERE/src/mrlang/$n" ] || [ "$n" = __pycache__ ] || ln -s "$f" "$HERE/src/mrlang/$n"
done
cp -r "$NEW/bench" "$HERE/bench"; ln -s "$CODE/src/tests" "$HERE/src/tests"
mkdir -p "$HERE/old/src"; cp -r "$NEW/bench" "$HERE/old/bench"
ln -s "$CODE/src/mrlang" "$HERE/old/src/mrlang"; ln -s "$CODE/src/tests" "$HERE/old/src/tests"
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
OUT=$HERE/out/whole.jsonl
run() {
  R=$1; shift
  echo "{\"code\": \"$R\", \"asked\": \"$*\"}" >> "$OUT"
  PYTHONPATH=$R/src:$R/src/tests flock ~/a40.lock timeout 90 python -u "$R/bench/grappa_whole.py" "$@" >> "$OUT" 2>> "$HERE/out/err.txt"
  E=$?; [ $E = 0 ] || echo "{\"failed\": \"$*\", \"exit\": $E}" >> "$OUT"
}
for c in mb1mm col32 lam3d; do
  run "$HERE/old" --case $c
  run "$HERE" --case $c --beside "$LIB"
  run "$HERE" --case $c --beside "$LIB" --lines
done
# Ramps onto the grid: PyTorch's product before, a compiled one now.
export PYTHONPATH=$HERE/src:$HERE/src/tests
ramps() {
  echo "{\"code\": \"$1\", \"asked\": \"ramps $2 ${*:3}\"}" >> "$OUT"
  PYTHONPATH=$1/src:$1/src/tests flock ~/a40.lock timeout 90 python -u "$1/bench/epi_whole.py" --step ramps --case "$2" "${@:3}" >> "$OUT" 2>> "$HERE/out/err.txt"
}
for c in col32 lam3d; do
  ramps "$HERE/old" $c
  ramps "$HERE" $c --echoes new "$NEW/bench/trial"
done
python -u "$HERE/bench/card_matrices.py" --kernels "$NEW/bench/trial/ways" --lock ~/a40.lock --ways library,tiles,pairs2 --cases mirror-156,mirror-310,mirror-400,mirror-496 >> "$OUT" 2>> "$HERE/out/err.txt"
echo "# done" >> "$OUT"
