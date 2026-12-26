#!/bin/bash
# bash run.sh CODE NEW HERE: small matrices along the readout, then frames of slices excited together.
CODE=$1 NEW=$2 HERE=$3
mkdir "$HERE" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
for f in "$CODE"/src/mrlang/*; do
  n=$(basename "$f"); [ -e "$NEW/src/mrlang/$n" ] || [ "$n" = __pycache__ ] || [ "${n%.py}" != "$n" ] || ln -s "$f" "$NEW/src/mrlang/$n"
done
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0 PYTHONPATH=$NEW/src:$NEW/src/tests
OUT=$HERE/out.jsonl
for c in mb1mm hcp; do
  flock ~/a40.lock timeout 100 python -u "$NEW/bench/small_frames.py" --case $c >> "$OUT" 2>> "$HERE/err.txt" || echo "failed $c" >> "$OUT"
done
python -u "$NEW/bench/card_matrices.py" --kernels "$NEW/bench/trial" --lock ~/a40.lock --ways library,tiles,tiles-all \
  --cases ramp-64,ramp-96,ramp-128,mirror-64,mirror-96,mirror-128,few-128,few-310,gram-96,gram-128,gram-240,gram-496 >> "$OUT" 2>> "$HERE/err.txt"
echo "# done" >> "$OUT"
