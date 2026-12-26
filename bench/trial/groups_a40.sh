#!/bin/bash
# Slice GRAPPA over a series: 0 to 8 MiB of frames to the card together, in turns. Under
# a minute of the card. CODE: the folder of a run of series_a40.sh, only read.
CODE=$1 NEW=$2 LIB=$3 OUT=$4
mkdir "$OUT" || exit 1
prlimit --core=1:1 --pid $$; . ~/mrlang-a40/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 MRLANG_WISDOM=0
mkdir "$OUT/src"; ln -s "$CODE/src/mrlang" "$OUT/src/mrlang"; ln -s "$CODE/src/tests" "$OUT/src/tests"
cp -r "$NEW/bench" "$OUT/bench"
export PYTHONPATH=$OUT/src:$OUT/src/tests
for lines in "" --lines; do
  flock ~/a40.lock timeout 120 python -u "$OUT/bench/grappa_whole.py" --beside "$LIB" --case mb1mm --frames 200 --groups 0,2,4,8 $lines >> "$OUT/groups.jsonl" 2>> "$OUT/err.txt" || echo "{\"failed\": \"$lines\"}" >> "$OUT/groups.jsonl"
done
echo "# done" >> "$OUT/groups.jsonl"
